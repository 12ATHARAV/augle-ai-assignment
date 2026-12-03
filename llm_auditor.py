"""Phase 3: Agentic RAG Data & Training Auditor.

Ingests COCO JSON annotations (instances.json, train.json, val.json) and
Phase 2 training metrics (outputs/metrics_log.json), builds semantically
meaningful chunks (dataset overview, per-category stats, per-image records,
per-epoch metrics), embeds them locally with `all-MiniLM-L6-v2`, and stores
them idempotently in persistent ChromaDB (`./chroma_db`).

Supports single-shot queries (`--query`), interactive CLI loop, and `--demo`
mode using native tool/function calling via Groq (free tier) or Google Gemini
(free tier), guaranteeing exact Python arithmetic instead of LLM guesswork.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import chromadb
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer

from config import PipelineConfig

load_dotenv()


# ---------------------------------------------------------------------------
# 1. Exact Python Analytical Tools (no LLM arithmetic)
# ---------------------------------------------------------------------------


class DatasetAuditTools:
    """Exact JSON-backed analytical tools callable by the LLM agent."""

    def __init__(self, cfg: PipelineConfig) -> None:
        self.cfg = cfg
        self._instances = self._load_json(cfg.instances_json_path)
        self._train = self._load_json(cfg.train_json_path)
        self._val = self._load_json(cfg.val_json_path)
        self._metrics = (
            self._load_json(cfg.metrics_log_path) if cfg.metrics_log_path.exists() else None
        )

        self.image_by_id: Dict[int, Dict[str, Any]] = {
            img["id"]: img for img in self._instances["images"]
        }
        self.cat_by_id: Dict[int, str] = {
            cat["id"]: cat["name"] for cat in self._instances["categories"]
        }
        self.name_to_cat_id: Dict[str, int] = {
            cat["name"].lower(): cat["id"] for cat in self._instances["categories"]
        }

    @staticmethod
    def _load_json(path: Path) -> Dict[str, Any]:
        if not path.exists():
            raise FileNotFoundError(f"Required JSON file not found: {path}")
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)

    def find_small_boxes(
        self,
        max_area_ratio: float = 0.01,
        min_pixels: float = 0.0,
    ) -> str:
        """Identify suspiciously small bounding boxes by area ratio or pixel side."""
        matches: List[Dict[str, Any]] = []
        for ann in self._instances["annotations"]:
            img = self.image_by_id[ann["image_id"]]
            img_area = float(img["width"] * img["height"])
            area = float(ann["area"])
            ratio = area / img_area if img_area > 0 else 0.0
            _, _, bw, bh = ann["bbox"]

            is_small_ratio = ratio <= float(max_area_ratio)
            is_small_px = float(min_pixels) > 0 and (
                bw < float(min_pixels) or bh < float(min_pixels)
            )
            if is_small_ratio or is_small_px:
                matches.append(
                    {
                        "annotation_id": ann["id"],
                        "image_id": ann["image_id"],
                        "file_name": img["file_name"],
                        "category": self.cat_by_id[ann["category_id"]],
                        "bbox": ann["bbox"],
                        "area_px": round(area, 2),
                        "area_ratio": round(ratio, 6),
                    }
                )

        matches.sort(key=lambda m: m["area_ratio"])
        payload = {
            "criteria": {
                "max_area_ratio": float(max_area_ratio),
                "min_pixels": float(min_pixels),
            },
            "total_annotations": len(self._instances["annotations"]),
            "matching_small_boxes_count": len(matches),
            "smallest_examples": matches[:15],
        }
        return json.dumps(payload, indent=2)

    def class_distribution(self) -> str:
        """Compute exact per-class counts, percentages, and imbalance ratio."""
        counts: Dict[str, int] = {name: 0 for name in self.cat_by_id.values()}
        for ann in self._instances["annotations"]:
            cname = self.cat_by_id[ann["category_id"]]
            counts[cname] = counts.get(cname, 0) + 1

        total = sum(counts.values())
        percentages = {
            k: round((v / total) * 100.0, 2) if total > 0 else 0.0 for k, v in counts.items()
        }
        nonzero = [v for v in counts.values() if v > 0]
        imbalance_ratio = round(max(nonzero) / min(nonzero), 2) if len(nonzero) >= 2 else 1.0

        train_counts: Dict[str, int] = {name: 0 for name in self.cat_by_id.values()}
        for ann in self._train["annotations"]:
            train_counts[self.cat_by_id[ann["category_id"]]] += 1

        val_counts: Dict[str, int] = {name: 0 for name in self.cat_by_id.values()}
        for ann in self._val["annotations"]:
            val_counts[self.cat_by_id[ann["category_id"]]] += 1

        images_with_anns = {ann["image_id"] for ann in self._instances["annotations"]}
        zero_box_images = len(self._instances["images"]) - len(images_with_anns)

        payload = {
            "total_images": len(self._instances["images"]),
            "images_with_zero_annotations": zero_box_images,
            "total_annotations": total,
            "counts": counts,
            "percentages": percentages,
            "imbalance_ratio_max_to_min": imbalance_ratio,
            "train_counts": train_counts,
            "val_counts": val_counts,
        }
        return json.dumps(payload, indent=2)

    def bbox_area_stats(self, category: Optional[str] = None) -> str:
        """Compute min/mean/median/max of bbox pixel areas and area ratios."""
        target_cid: Optional[int] = None
        if category is not None and category.strip():
            key = category.strip().lower()
            if key not in self.name_to_cat_id:
                valid = list(self.cat_by_id.values())
                return json.dumps(
                    {"error": f"Unknown category '{category}'. Valid categories: {valid}"}
                )
            target_cid = self.name_to_cat_id[key]

        areas: List[float] = []
        ratios: List[float] = []
        for ann in self._instances["annotations"]:
            if target_cid is not None and ann["category_id"] != target_cid:
                continue
            img = self.image_by_id[ann["image_id"]]
            img_area = float(img["width"] * img["height"])
            area = float(ann["area"])
            areas.append(area)
            ratios.append(area / img_area if img_area > 0 else 0.0)

        if not areas:
            return json.dumps(
                {"category": category or "all", "count": 0, "message": "No matching boxes."}
            )

        payload = {
            "category": category or "all",
            "count": len(areas),
            "area_px": {
                "min": round(min(areas), 2),
                "mean": round(statistics.mean(areas), 2),
                "median": round(statistics.median(areas), 2),
                "max": round(max(areas), 2),
            },
            "area_ratio_of_image": {
                "min": round(min(ratios), 6),
                "mean": round(statistics.mean(ratios), 6),
                "median": round(statistics.median(ratios), 6),
                "max": round(max(ratios), 6),
            },
        }
        return json.dumps(payload, indent=2)

    def get_training_summary(self) -> str:
        """Read outputs/metrics_log.json and summarize training, mAP, and overfitting."""
        if self._metrics is None:
            return json.dumps(
                {
                    "error": (
                        f"Training metrics file not found at {self.cfg.metrics_log_path}. "
                        "Run train.py first."
                    )
                }
            )

        history = self._metrics.get("history", [])
        if not history:
            return json.dumps({"error": "No epoch history recorded in metrics_log.json."})

        final_ep = history[-1]
        best_loss_ep = min(history, key=lambda r: r["val_loss"])
        best_map_ep = max(history, key=lambda r: r["val_map50"])

        payload = {
            "model": self._metrics.get("model"),
            "device": self._metrics.get("device"),
            "trainable_params": self._metrics.get("trainable_params"),
            "epochs_completed": self._metrics.get("epochs_completed"),
            "early_stopped": self._metrics.get("early_stopped"),
            "best_val_loss_epoch": best_loss_ep["epoch"],
            "best_val_loss": best_loss_ep["val_loss"],
            "best_val_loss_train_loss": best_loss_ep["train_loss"],
            "best_epoch_overfitting_gap": round(
                best_loss_ep["val_loss"] - best_loss_ep["train_loss"], 4
            ),
            "best_val_map50_epoch": best_map_ep["epoch"],
            "best_val_map50": best_map_ep["val_map50"],
            "final_epoch": final_ep["epoch"],
            "final_train_loss": final_ep["train_loss"],
            "final_val_loss": final_ep["val_loss"],
            "final_val_map50": final_ep["val_map50"],
            "final_overfitting_gap": round(final_ep["val_loss"] - final_ep["train_loss"], 4),
            "training_seconds": self._metrics.get("training_seconds"),
            "overfit_sanity_check": self._metrics.get("overfit_sanity_check"),
        }
        return json.dumps(payload, indent=2)

    def dispatch(self, name: str, arguments: Dict[str, Any]) -> str:
        """Execute a named tool safely and return JSON output or error payload."""
        registry: Dict[str, Callable[..., str]] = {
            "find_small_boxes": self.find_small_boxes,
            "class_distribution": self.class_distribution,
            "bbox_area_stats": self.bbox_area_stats,
            "get_training_summary": self.get_training_summary,
        }
        if name not in registry:
            return json.dumps({"error": f"Unknown tool '{name}'"})
        try:
            return registry[name](**arguments)
        except Exception as exc:
            return json.dumps({"error": f"Tool '{name}' failed: {exc}"})


TOOL_SCHEMAS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "find_small_boxes",
            "description": (
                "Find suspiciously small bounding boxes in the COCO dataset whose "
                "image area ratio is <= max_area_ratio or whose width/height is below min_pixels."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "max_area_ratio": {
                        "type": "number",
                        "description": (
                            "Maximum box_area / image_area ratio threshold (default 0.01)."
                        ),
                    },
                    "min_pixels": {
                        "type": "number",
                        "description": "Minimum pixel width or height threshold (default 0).",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "class_distribution",
            "description": (
                "Return exact category counts, percentages, train/val split counts, "
                "and max-to-min class imbalance ratio."
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "bbox_area_stats",
            "description": (
                "Return exact min, mean, median, and max bounding-box pixel areas "
                "and image area ratios, optionally filtered by category name."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {
                        "type": "string",
                        "description": (
                            "Optional category name ('robotic_arm', 'gripper', or "
                            "'base_pedestal'). Omit for all classes."
                        ),
                    }
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_training_summary",
            "description": (
                "Read outputs/metrics_log.json and return exact best epoch, final "
                "train/val losses, mAP@0.5, overfitting gap, and early-stopping info."
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
]


# ---------------------------------------------------------------------------
# 2. Semantic Chunking & Idempotent ChromaDB Vector Store
# ---------------------------------------------------------------------------


def build_semantic_chunks(cfg: PipelineConfig) -> List[Tuple[str, str, Dict[str, Any]]]:
    """Build meaningful structured text chunks from COCO JSON & metrics_log.json.

    Returns:
        List of (chunk_id, text_content, metadata_dict).
    """
    with cfg.instances_json_path.open("r", encoding="utf-8") as f:
        instances = json.load(f)
    with cfg.train_json_path.open("r", encoding="utf-8") as f:
        train_data = json.load(f)
    with cfg.val_json_path.open("r", encoding="utf-8") as f:
        val_data = json.load(f)

    train_img_ids = {img["id"] for img in train_data["images"]}
    cat_by_id = {cat["id"]: cat["name"] for cat in instances["categories"]}

    anns_by_img: Dict[int, List[Dict[str, Any]]] = {
        img["id"]: [] for img in instances["images"]
    }
    anns_by_cat: Dict[int, List[Dict[str, Any]]] = {
        cat["id"]: [] for cat in instances["categories"]
    }
    for ann in instances["annotations"]:
        anns_by_img.setdefault(ann["image_id"], []).append(ann)
        anns_by_cat.setdefault(ann["category_id"], []).append(ann)

    chunks: List[Tuple[str, str, Dict[str, Any]]] = []

    # 1. Dataset-level overview chunk
    widths = [im["width"] for im in instances["images"]]
    heights = [im["height"] for im in instances["images"]]
    avg_boxes = len(instances["annotations"]) / max(1, len(instances["images"]))
    zero_box_imgs = sum(1 for im in instances["images"] if not anns_by_img[im["id"]])
    overview_text = (
        f"Dataset Overview: Industrial Robotic Arms COCO dataset containing "
        f"{len(instances['images'])} images ({len(train_data['images'])} train, "
        f"{len(val_data['images'])} val) and {len(instances['annotations'])} total "
        f"bounding-box annotations (average {avg_boxes:.2f} boxes/image; "
        f"{zero_box_imgs} images with 0 annotations). Categories: "
        f"{', '.join(cat_by_id.values())}. Image widths range {min(widths)}-{max(widths)}px; "
        f"heights range {min(heights)}-{max(heights)}px."
    )
    chunks.append(
        (
            "chunk_dataset_overview",
            overview_text,
            {"chunk_type": "dataset_overview", "source": "instances.json"},
        )
    )

    # 2. Per-category summary chunks
    img_by_id = {im["id"]: im for im in instances["images"]}
    for cid, cname in cat_by_id.items():
        cat_anns = anns_by_cat.get(cid, [])
        if cat_anns:
            areas = [float(a["area"]) for a in cat_anns]
            ratios = [
                float(a["area"])
                / float(img_by_id[a["image_id"]]["width"] * img_by_id[a["image_id"]]["height"])
                for a in cat_anns
            ]
            sample_files = sorted({img_by_id[a["image_id"]]["file_name"] for a in cat_anns})[
                :6
            ]
            pct = len(cat_anns) / max(1, len(instances["annotations"])) * 100
            cat_text = (
                f"Category Summary [{cname}] (category_id={cid}): "
                f"{len(cat_anns)} annotations ({pct:.1f}% of dataset). "
                f"Pixel area min={min(areas):.1f}, median={statistics.median(areas):.1f}, "
                f"mean={statistics.mean(areas):.1f}, max={max(areas):.1f}. "
                f"Mean image area ratio={statistics.mean(ratios):.4f}. "
                f"Example files: {', '.join(sample_files)}."
            )
        else:
            cat_text = f"Category Summary [{cname}] (category_id={cid}): 0 annotations."
        chunks.append(
            (
                f"chunk_category_{cid}",
                cat_text,
                {
                    "chunk_type": "category_summary",
                    "category": cname,
                    "source": "instances.json",
                },
            )
        )

    # 3. Per-image chunks
    for img in instances["images"]:
        iid = img["id"]
        anns = anns_by_img.get(iid, [])
        split_name = "train" if iid in train_img_ids else "val"
        img_area = float(img["width"] * img["height"])
        cls_names = [cat_by_id[a["category_id"]] for a in anns]
        unique_classes = sorted(set(cls_names))
        if anns:
            areas = [float(a["area"]) for a in anns]
            min_ratio = min(a / img_area for a in areas)
            max_ratio = max(a / img_area for a in areas)
            box_desc = (
                f"classes={cls_names}, unique_classes={unique_classes}, "
                f"min_area={min(areas):.1f}px ({min_ratio:.4f} of image), "
                f"max_area={max(areas):.1f}px ({max_ratio:.4f} of image)"
            )
        else:
            box_desc = "no bounding boxes annotated"

        img_text = (
            f"Image Record [{img['file_name']}] (image_id={iid}, split={split_name}): "
            f"resolution={img['width']}x{img['height']}, num_boxes={len(anns)}, {box_desc}."
        )
        chunks.append(
            (
                f"chunk_image_{iid:04d}",
                img_text,
                {
                    "chunk_type": "image_record",
                    "image_id": iid,
                    "file_name": img["file_name"],
                    "split": split_name,
                    "num_boxes": len(anns),
                },
            )
        )

    # 4. Training metrics chunks (from outputs/metrics_log.json)
    if cfg.metrics_log_path.exists():
        with cfg.metrics_log_path.open("r", encoding="utf-8") as f:
            metrics = json.load(f)

        overfit = metrics.get("overfit_sanity_check") or {}
        summary_text = (
            f"Training Run Summary: model={metrics.get('model')}, "
            f"device={metrics.get('device')}, params={metrics.get('trainable_params')}, "
            f"epochs_completed={metrics.get('epochs_completed')}, "
            f"early_stopped={metrics.get('early_stopped')}, "
            f"best_val_loss={metrics.get('best_val_loss')} "
            f"at epoch {metrics.get('best_val_loss_epoch')}, "
            f"best_val_map50={metrics.get('best_val_map50')} "
            f"at epoch {metrics.get('best_val_map50_epoch')}, "
            f"training_seconds={metrics.get('training_seconds')}. "
            f"8-image overfit sanity check: initial_loss={overfit.get('initial_loss')}, "
            f"final_loss={overfit.get('final_loss')}."
        )
        chunks.append(
            (
                "chunk_training_summary",
                summary_text,
                {"chunk_type": "training_summary", "source": "metrics_log.json"},
            )
        )

        for ep in metrics.get("history", []):
            ep_num = ep["epoch"]
            gap = ep["val_loss"] - ep["train_loss"]
            ep_text = (
                f"Training Epoch {ep_num}: lr={ep['lr']}, "
                f"train_loss={ep['train_loss']} (obj={ep['train_obj_loss']}, "
                f"box={ep['train_box_loss']}, cls={ep['train_cls_loss']}), "
                f"val_loss={ep['val_loss']} (obj={ep['val_obj_loss']}, "
                f"box={ep['val_box_loss']}, cls={ep['val_cls_loss']}), "
                f"val_map50={ep['val_map50']}, overfitting_gap={gap:.4f}, "
                f"is_best={ep['is_best']}."
            )
            chunks.append(
                (
                    f"chunk_epoch_{ep_num:03d}",
                    ep_text,
                    {
                        "chunk_type": "epoch_metric",
                        "epoch": ep_num,
                        "source": "metrics_log.json",
                    },
                )
            )

    return chunks


class AuditorVectorStore:
    """Persistent ChromaDB wrapper with local SentenceTransformer embeddings."""

    def __init__(self, cfg: PipelineConfig) -> None:
        self.cfg = cfg
        self.embedder = SentenceTransformer(cfg.embed_model)
        self.client = chromadb.PersistentClient(path=str(cfg.chroma_dir))

    def rebuild_index(self) -> int:
        """Idempotently rebuild the Chroma collection from current JSON logs."""
        try:
            self.client.delete_collection(name=self.cfg.chroma_collection)
        except Exception:
            pass

        collection = self.client.get_or_create_collection(
            name=self.cfg.chroma_collection,
            metadata={"hnsw:space": "cosine"},
        )
        chunks = build_semantic_chunks(self.cfg)
        ids = [c[0] for c in chunks]
        docs = [c[1] for c in chunks]
        metas = [c[2] for c in chunks]
        embeddings = self.embedder.encode(docs, show_progress_bar=False).tolist()

        # Batch upsert for clean scalability
        batch_size = 64
        for start in range(0, len(ids), batch_size):
            end = start + batch_size
            collection.upsert(
                ids=ids[start:end],
                documents=docs[start:end],
                metadatas=metas[start:end],
                embeddings=embeddings[start:end],
            )
        return len(chunks)

    def retrieve(self, query: str, top_k: int = 6) -> List[Dict[str, Any]]:
        """Retrieve top-k semantically similar chunks for a natural-language query."""
        collection = self.client.get_collection(name=self.cfg.chroma_collection)
        q_emb = self.embedder.encode([query], show_progress_bar=False).tolist()
        res = collection.query(query_embeddings=q_emb, n_results=top_k)

        retrieved: List[Dict[str, Any]] = []
        ids = res["ids"][0]
        docs = res["documents"][0]
        metas = res["metadatas"][0]
        dists = res.get("distances", [[]])[0]

        for cid, doc, meta, dist in zip(ids, docs, metas, dists):
            retrieved.append(
                {
                    "chunk_id": cid,
                    "text": doc,
                    "metadata": meta,
                    "distance": round(float(dist), 4),
                }
            )
        return retrieved


# ---------------------------------------------------------------------------
# 3. Agentic RAG Loop (Groq + Gemini free-tier providers)
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You are a precise ML Data & Training Auditor for an industrial robotic arms "
    "object detection pipeline.\n"
    "Rules:\n"
    "1. Ground every factual claim in either the retrieved RAG context chunks or "
    "exact Python tool outputs.\n"
    "2. NEVER perform arithmetic, counting, averaging, or filtering in your head. "
    "Whenever a question asks about counts, percentages, class imbalance, bounding box "
    "area stats, small boxes, or training metrics/overfitting, ALWAYS call the "
    "appropriate tool (`find_small_boxes`, `class_distribution`, `bbox_area_stats`, "
    "`get_training_summary`).\n"
    "3. If the retrieved RAG context chunks already give concrete image-level facts "
    "(filenames, resolutions, classes) and no statistical aggregation is required, "
    "answer directly from the chunks and cite the chunk IDs.\n"
    "4. Always cite the chunk IDs or tool names that support your conclusions."
)


def _run_groq_agent(
    query: str,
    retrieved: List[Dict[str, Any]],
    tools: DatasetAuditTools,
    cfg: PipelineConfig,
) -> Dict[str, Any]:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not set in environment or .env.")

    model_name = os.getenv("GROQ_MODEL", cfg.default_groq_model)
    client = Groq(api_key=api_key)

    context_block = "\n".join(f"- [{c['chunk_id']}] {c['text']}" for c in retrieved)
    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Retrieved Context Chunks:\n{context_block}\n\n" f"User Question: {query}"
            ),
        },
    ]

    tool_trace: List[Dict[str, Any]] = []
    final_answer = ""

    for iteration in range(1, cfg.max_agent_iterations + 1):
        resp = client.chat.completions.create(
            model=model_name,
            messages=messages,
            tools=TOOL_SCHEMAS,
            tool_choice="auto",
            temperature=0.1,
            max_tokens=1500,
        )
        msg = resp.choices[0].message

        if msg.tool_calls:
            messages.append(
                {
                    "role": "assistant",
                    "content": msg.content or "",
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments or "{}",
                            },
                        }
                        for tc in msg.tool_calls
                    ],
                }
            )
            for tc in msg.tool_calls:
                fn_name = tc.function.name
                try:
                    fn_args = json.loads(tc.function.arguments or "{}")
                    if not isinstance(fn_args, dict):
                        fn_args = {}
                except json.JSONDecodeError:
                    fn_args = {}

                result_str = tools.dispatch(fn_name, fn_args)
                tool_trace.append(
                    {
                        "iteration": iteration,
                        "tool": fn_name,
                        "arguments": fn_args,
                        "result": result_str,
                    }
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": result_str,
                    }
                )
        else:
            final_answer = (msg.content or "").strip()
            break

    if not final_answer:
        final_answer = (
            "Reached maximum agent iterations without a final text response. "
            "See executed tool outputs above."
        )

    return {
        "provider": f"groq ({model_name})",
        "query": query,
        "retrieved_chunks": retrieved,
        "tool_calls": tool_trace,
        "final_answer": final_answer,
    }


def _run_gemini_agent(
    query: str,
    retrieved: List[Dict[str, Any]],
    tools: DatasetAuditTools,
    cfg: PipelineConfig,
) -> Dict[str, Any]:
    from google import genai
    from google.genai import types

    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set in environment or .env.")

    model_name = os.getenv("GEMINI_MODEL", cfg.default_gemini_model)
    client = genai.Client(api_key=api_key)

    def find_small_boxes(max_area_ratio: float = 0.01, min_pixels: float = 0.0) -> str:
        """Find suspiciously small bounding boxes in COCO JSON."""
        return tools.find_small_boxes(max_area_ratio=max_area_ratio, min_pixels=min_pixels)

    def class_distribution() -> str:
        """Compute exact class counts, percentages, and imbalance ratio."""
        return tools.class_distribution()

    def bbox_area_stats(category: Optional[str] = None) -> str:
        """Compute exact min/mean/median/max bounding-box areas."""
        return tools.bbox_area_stats(category=category)

    def get_training_summary() -> str:
        """Get training metrics summary from outputs/metrics_log.json."""
        return tools.get_training_summary()

    context_block = "\n".join(f"- [{c['chunk_id']}] {c['text']}" for c in retrieved)
    prompt = f"Retrieved Context Chunks:\n{context_block}\n\n" f"User Question: {query}"

    tool_trace: List[Dict[str, Any]] = []
    # Use manual function-calling loop so we capture exact tool trace transparently
    fn_map = {
        "find_small_boxes": find_small_boxes,
        "class_distribution": class_distribution,
        "bbox_area_stats": bbox_area_stats,
        "get_training_summary": get_training_summary,
    }
    declarations = [
        types.FunctionDeclaration.from_callable(client=client, callable=fn)
        for fn in fn_map.values()
    ]
    gemini_tools = [types.Tool(function_declarations=declarations)]
    contents: List[Any] = [
        types.Content(role="user", parts=[types.Part.from_text(text=prompt)])
    ]
    final_answer = ""

    for iteration in range(1, cfg.max_agent_iterations + 1):
        resp = client.models.generate_content(
            model=model_name,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                tools=gemini_tools,
                temperature=0.1,
            ),
        )
        candidate = resp.candidates[0]
        contents.append(candidate.content)

        fn_calls = [p.function_call for p in candidate.content.parts if p.function_call]
        if fn_calls:
            response_parts = []
            for fc in fn_calls:
                args = dict(fc.args) if fc.args else {}
                result_str = tools.dispatch(fc.name, args)
                tool_trace.append(
                    {
                        "iteration": iteration,
                        "tool": fc.name,
                        "arguments": args,
                        "result": result_str,
                    }
                )
                response_parts.append(
                    types.Part.from_function_response(
                        name=fc.name,
                        response={"result": result_str},
                    )
                )
            contents.append(types.Content(role="user", parts=response_parts))
        else:
            final_answer = (resp.text or "").strip()
            break

    return {
        "provider": f"gemini ({model_name})",
        "query": query,
        "retrieved_chunks": retrieved,
        "tool_calls": tool_trace,
        "final_answer": final_answer or "Reached max iterations.",
    }


def run_query(
    query: str,
    store: AuditorVectorStore,
    tools: DatasetAuditTools,
    cfg: PipelineConfig,
    provider: str = "auto",
) -> Dict[str, Any]:
    """Retrieve top-k chunks and run the tool-calling agent for a single query."""
    retrieved = store.retrieve(query, top_k=cfg.top_k)

    selected = provider
    if selected == "auto":
        if os.getenv("GROQ_API_KEY"):
            selected = "groq"
        elif os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"):
            selected = "gemini"
        else:
            raise RuntimeError(
                "No LLM API key found. Set GROQ_API_KEY or GEMINI_API_KEY in .env."
            )

    if selected == "groq":
        return _run_groq_agent(query, retrieved, tools, cfg)
    if selected == "gemini":
        return _run_gemini_agent(query, retrieved, tools, cfg)
    raise ValueError(f"Unsupported provider '{selected}'. Choose auto, groq, or gemini.")


def format_result_markdown(result: Dict[str, Any], index: Optional[int] = None) -> str:
    """Format a complete query trace (chunks, tools, answer) in Markdown."""
    header = (
        f"## Query {index}: {result['query']}" if index else f"## Query: {result['query']}"
    )
    lines = [header, f"**Provider:** `{result['provider']}`", ""]

    lines.append("### Retrieved Context Chunks")
    for ch in result["retrieved_chunks"]:
        lines.append(f"- **`{ch['chunk_id']}`** (dist={ch['distance']}): {ch['text']}")
    lines.append("")

    lines.append("### Tool Calls")
    if result["tool_calls"]:
        for tc in result["tool_calls"]:
            lines.append(
                f"- **Iter {tc['iteration']} -> `{tc['tool']}({json.dumps(tc['arguments'])})`**"
            )
            lines.append("```json")
            lines.append(tc["result"])
            lines.append("```")
    else:
        lines.append(
            "_No tool calls triggered (answered directly from retrieved RAG chunks)._"
        )
    lines.append("")

    lines.append("### Final Answer")
    lines.append(result["final_answer"])
    lines.append("")
    return "\n".join(lines)


def print_result_cli(result: Dict[str, Any]) -> None:
    """Pretty-print query results and sources to terminal."""
    print("\n" + "=" * 72)
    print(f"QUERY: {result['query']}")
    print(f"PROVIDER: {result['provider']}")
    print("- Retrieved sources:")
    for ch in result["retrieved_chunks"]:
        print(f"  * [{ch['chunk_id']}] (dist={ch['distance']}) {ch['text'][:120]}...")
    if result["tool_calls"]:
        print("- Tool calls executed:")
        for tc in result["tool_calls"]:
            print(f"  * {tc['tool']}({tc['arguments']}) -> {len(tc['result'])} chars")
    else:
        print("- Tool calls executed: None (RAG-only)")
    print("- Answer:")
    print(result["final_answer"])
    print("=" * 72)


def run_demo(
    store: AuditorVectorStore,
    tools: DatasetAuditTools,
    cfg: PipelineConfig,
    provider: str = "auto",
) -> None:
    """Run >=3 curated audit scenarios and save transcript to outputs/demo_run.md."""
    demo_queries = [
        (
            "Are there suspiciously small bounding boxes in the dataset? "
            "Report how many and show examples with image filenames and annotation IDs."
        ),
        (
            "Is my dataset class imbalanced, and how do the bounding box pixel areas "
            "compare across robotic_arm, gripper, and base_pedestal?"
        ),
        (
            "Based strictly on the retrieved image records, give me concrete examples of "
            "images in the dataset that show multiple components or specific resolutions, "
            "citing their filenames and image IDs (no statistics tools needed)."
        ),
        (
            "How did the custom CNN model perform during training? Report the best epoch, "
            "final train/val losses, mAP@0.5, overfitting gap, and whether early stopping fired."
        ),
    ]

    cfg.demo_run_path.parent.mkdir(parents=True, exist_ok=True)
    md_sections = [
        "# Agentic RAG Data Auditor — Demo Run Transcript",
        "",
        (
            f"Embedding model: `{cfg.embed_model}` | "
            f"Vector store: `ChromaDB ({cfg.chroma_dir_rel})` | Top-k: `{cfg.top_k}`"
        ),
        "",
    ]

    for i, q in enumerate(demo_queries, start=1):
        res = run_query(q, store, tools, cfg, provider=provider)
        print_result_cli(res)
        md_sections.append(format_result_markdown(res, index=i))

    with cfg.demo_run_path.open("w", encoding="utf-8") as f:
        f.write("\n".join(md_sections))
    print(f"\n[Demo] Saved full demo transcript to {cfg.demo_run_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 3: Agentic RAG Data & Training Auditor."
    )
    parser.add_argument("--query", type=str, default=None, help="Run a single query and exit.")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run the 4-query audit demo and save outputs/demo_run.md.",
    )
    parser.add_argument(
        "--provider",
        type=str,
        default="auto",
        choices=["auto", "groq", "gemini"],
        help="LLM provider (default: auto-detect from .env).",
    )
    parser.add_argument(
        "--skip-rebuild",
        action="store_true",
        help="Reuse existing ./chroma_db index instead of rebuilding idempotently.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = PipelineConfig()
    tools = DatasetAuditTools(cfg)
    store = AuditorVectorStore(cfg)

    if not args.skip_rebuild or not cfg.chroma_dir.exists():
        n_chunks = store.rebuild_index()
        print(f"[RAG] Indexed {n_chunks} semantic chunks into {cfg.chroma_dir}.")

    if args.demo:
        run_demo(store, tools, cfg, provider=args.provider)
        return

    if args.query:
        res = run_query(args.query, store, tools, cfg, provider=args.provider)
        print_result_cli(res)
        return

    print("\nInteractive Agentic Data Auditor (type 'exit' or 'quit' to stop):")
    while True:
        try:
            user_q = input("\nAudit Question> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not user_q or user_q.lower() in {"exit", "quit", "q"}:
            break
        res = run_query(user_q, store, tools, cfg, provider=args.provider)
        print_result_cli(res)


if __name__ == "__main__":
    main()
