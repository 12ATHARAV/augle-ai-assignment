# Project Plan — Augle AI Intern Assignment

## 1. Overview & End-to-End Architecture

This repository implements an end-to-end, reproducible, CPU-friendly vision & agentic-RAG pipeline for **industrial robotic arms** (`robotic_arm`, `gripper`, `base_pedestal`).

```mermaid
flowchart LR
    A[Playwright Scraper<br/>Wikimedia Commons] -->|>=150 high-res images + sources.csv| B[Grounding DINO<br/>Zero-Shot Auto-Labeler]
    B -->|NMS + filtering| C[COCO JSON Export<br/>instances / train / val]
    C -->|validate_coco| D[dataset.py<br/>OpenCV Letterbox + Affine]
    D -->|DataLoader| E[train.py<br/>Custom ResNet-YOLO CNN]
    E -->|outputs/metrics_log.json + TensorBoard| F[llm_auditor.py<br/>ChromaDB + Tool-Calling Agent]
    C --> F
```

## 2. Repository File Tree

```text
augle-ai-assignment/
├── .env.example                 # Template for Groq/Gemini/W&B keys
├── .gitignore                   # Ignores raw images, weights, .env, runs, chroma_db
├── PLAN.md                      # This architecture & design plan
├── README.md                    # Setup, architecture notes, real demo outputs, limitations
├── INTERVIEW_GUIDE.md           # Deep-dive defense guide, Q&A, math, scripts, cheat-sheet
├── requirements.txt             # Exact pinned dependencies (==) + Python version note
├── config.py                    # Shared dataclass configuration, seed & device helpers
├── collect_and_annotate.py      # Phase 1: Playwright scraper, Grounding DINO, COCO export & validator
├── dataset.py                   # Phase 1 (cont.): Custom CocoDetectionDataset + OpenCV affine geometry
├── train.py                     # Phase 2: Custom CNN, custom GIoU/YOLO loss, manual loop, mAP, TB/W&B
├── llm_auditor.py               # Phase 3: Semantic chunking, ChromaDB RAG + Groq/Gemini tool calling
├── tests/
│   └── test_geometry.py         # Pytest suite verifying affine box geometry invariants
├── data/
│   ├── raw/                     # Scraped raw images (git-ignored) + sources.csv
│   └── annotations/             # instances.json, train.json, val.json
└── outputs/
    ├── label_samples/           # Visualized Grounding DINO labels
    ├── augmented_samples/       # Visualized OpenCV affine-augmented training batches
    ├── checkpoints/             # best.pt / last.pt (git-ignored)
    ├── tb_logs/                 # TensorBoard event logs (git-ignored)
    ├── metrics_log.json         # Per-epoch training/val metrics & mAP@0.5
    └── demo_run.md              # Saved transcript of llm_auditor.py --demo
```

## 3. Key Technical Decisions & Justifications

### Ground Rules & Shared Engineering (`config.py`)
- **Single Config Dataclass (`PipelineConfig`)**: Eliminates magic numbers across all scripts; supports clean CLI overrides via `argparse`.
- **Reproducibility**: `seed_everything(seed=42)` seeds `random`, `os.environ["PYTHONHASHSEED"]`, `numpy`, and `torch`.
- **Device Portability**: `get_device()` checks `cuda -> mps -> cpu` automatically so every phase runs cleanly on CPU without code edits.

### Phase 1A: Collection & Auto-Annotation (`collect_and_annotate.py`)
- **Target Category & Multi-Class Design**: `"industrial robotic arms"` with 3 semantic parts:
  1. `robotic_arm` (`"industrial robotic arm"` / `"robot arm"`)
  2. `gripper` (`"robotic gripper"` / `"robotic end effector"`)
  3. `base_pedestal` (`"robot base pedestal"` / `"robot mounting base"`)
  Using 3 classes naturally exposes real-world class imbalance (more arms than close-up grippers/pedestals) for Phase 3 auditing.
- **Scraping Strategy**: Headless Chromium via **Playwright (sync API)** targeting Wikimedia Commons search & category pages (open licenses, high-res originals, clean attribution, explicit `robots.txt` check via `urllib.robotparser`), with Pexels/Unsplash as fallback if needed. Enforces `min_short_side >= 800px`, SHA-256 deduplication, PIL/OpenCV integrity check, polite delays, retries, and logs `data/raw/sources.csv`.
- **Zero-Shot Labeling**: HuggingFace `IDEA-Research/grounding-dino-tiny` (CPU-feasible) queried with text prompts. Post-processed with per-class NMS (`torchvision.ops.nms`), minimum/maximum area filtering (drop tiny `< 0.5%` or full-image `> 95%` degenerate boxes), and exported strictly to COCO JSON (`info`, `licenses`, `categories`, `images`, `annotations`) plus seeded 80/20 `train.json` and `val.json`.
- **Strict Validation (`validate_coco`)**: Verifies JSON schema (`jsonschema`), unique IDs, referential integrity (`image_id`, `category_id`), positive `w, h`, bounds within `[0, width] x [0, height]`, area consistency (`area == w * h`), and `pycocotools.coco.COCO` load check. Aborts immediately on failure.

### Phase 1B: Dataset & OpenCV Geometry (`dataset.py`, `tests/test_geometry.py`)
- **Custom Dataset**: Subclasses `torch.utils.data.Dataset` directly (no `torchvision.datasets.CocoDetection`). Indexes annotations by `image_id` in `__init__` and reads images with `cv2.imread` (`BGR -> RGB`).
- **OpenCV Pipeline**:
  1. **Letterbox resize** to `320x320` (aspect-ratio preserving scale + centered padding) with exact `(scale, pad_x, pad_y)` box mapping.
  2. **Affine augmentation** via a single composed `2x3` matrix `M` (`cv2.warpAffine`) combining rotation, scale, translation, and shear, plus horizontal flip and photometric brightness/contrast jitter.
  3. **Exact BBox Corner Transform**: Transforms all 4 corners `(x1,y1), (x2,y1), (x2,y2), (x1,y2)` of every box by `M`, takes axis-aligned `[min_x, min_y, max_x, max_y]`, clips to `[0, W] x [0, H]`, and drops boxes whose area ratio drops below `min_visibility` (or width/height `< 2px`).
  4. **Normalization & Tensor**: Mean/std normalization to `float32` CHW tensor + custom `collate_fn`.

### Phase 2: Custom CNN & Training (`train.py`)
- **Custom Backbone (`CompactResNetBackbone`)**: Built strictly from `nn.Conv2d`, `nn.BatchNorm2d`, `nn.LeakyReLU(0.1)` residual blocks (no `torchvision.models`). Five downsampling stages (`stride 2` each -> total stride `32`, turning `320x320` into a `10x10` feature grid). Uses `3x3` spatial kernels and `1x1` channel-mixing shortcuts/projections. Compact width (`32 -> 64 -> 128 -> 192 -> 256`) keeps parameter count ~1.5M–2.5M for fast CPU training.
- **YOLO-Style Single-Scale Head (`GridDetectionHead`)**: Predicts `(1 + 4 + num_classes)` channels per `10x10` grid cell (`objectness_logit`, `tx, ty, tw, th`, `class_logits`).
- **Custom Loss (`DetectionLoss`)**:
  - Target assignment maps each GT box center `(cx, cy)` to its owning grid cell `(gy, gx)`.
  - `BCEWithLogitsLoss` on objectness (with positive weight / focal-friendly balancing for sparse cells).
  - **GIoU Loss** on decoded `(x1, y1, x2, y2)` boxes for positive cells (scale-invariant, handles non-overlapping boxes cleanly).
  - `CrossEntropyLoss` on class logits for positive cells.
- **Training Loop & Tracking**: Manual loop with `AdamW`, `CosineAnnealingLR`, gradient clipping (`max_norm=5.0`), `EarlyStopping` (patience on val loss, restores best weights), `best.pt` / `last.pt` checkpoints, TensorBoard logging (losses, LR, mAP@0.5, augmented sample grids, val predictions), optional `--wandb` flag, `--overfit-n 8` sanity check mode, and `outputs/metrics_log.json` export.

### Phase 3: Agentic RAG Data Auditor (`llm_auditor.py`)
- **Semantic Chunking & Vector Store**: Parses `instances.json`, `train.json`, `val.json`, and `outputs/metrics_log.json` into structured natural-language documents:
  - 1 dataset-level overview chunk
  - 1 chunk per category
  - 1 chunk per image (filename, resolution, box count, classes, min/max box area)
  - 1 chunk per training epoch (train/val losses, mAP@0.5, LR)
  Embedded locally with `sentence-transformers` (`all-MiniLM-L6-v2`) into persistent `ChromaDB` (`./chroma_db`, idempotent rebuild).
- **Exact Tool Calling + Agent Loop**: Supports **Groq** (`llama-3.3-70b-versatile`, primary free-tier key) and **Gemini** (`gemini-2.5-flash`, optional via `GEMINI_API_KEY`). Exposes 4 exact Python analytical tools so the LLM never guesses arithmetic:
  1. `find_small_boxes(max_area_ratio, min_pixels)`
  2. `class_distribution()`
  3. `bbox_area_stats(category=None)`
  4. `get_training_summary()`
- **Interfaces**: Interactive REPL, single-shot `--query "..."`, and `--demo` (runs 4 curated queries covering tool calls, RAG-only, and training metrics, saving the full trace to `outputs/demo_run.md`).
