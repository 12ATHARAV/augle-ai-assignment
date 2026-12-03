"""Shared configuration, reproducibility seeding, and device utilities.

Centralizes all hyperparameters, paths, class mappings, and runtime settings
used across Phase 1 (collection/annotation & dataset), Phase 2 (training), and
Phase 3 (agentic RAG auditor) so there are no magic numbers scattered across
the codebase.
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch


def get_device() -> torch.device:
    """Auto-detect the best available compute device (CUDA -> MPS -> CPU).

    Returns:
        torch.device: Selected PyTorch device.
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_everything(seed: int = 42) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for reproducibility.

    Args:
        seed: Integer random seed.
    """
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


@dataclass(frozen=True)
class CategorySpec:
    """Defines a COCO object category and its Grounding DINO text prompt."""

    category_id: int
    name: str
    supercategory: str
    prompt_phrases: Tuple[str, ...]


DEFAULT_CATEGORIES: Tuple[CategorySpec, ...] = (
    CategorySpec(
        category_id=1,
        name="robotic_arm",
        supercategory="industrial_robot",
        prompt_phrases=("industrial robotic arm", "robot arm"),
    ),
    CategorySpec(
        category_id=2,
        name="gripper",
        supercategory="robot_component",
        prompt_phrases=("robotic gripper", "mechanical gripper"),
    ),
    CategorySpec(
        category_id=3,
        name="base_pedestal",
        supercategory="robot_component",
        prompt_phrases=("robot base pedestal", "metal mounting pedestal"),
    ),
)


@dataclass
class PipelineConfig:
    """Unified configuration dataclass for all pipeline phases."""

    # General & reproducibility
    seed: int = 42
    root_dir: Path = field(default_factory=lambda: Path(__file__).resolve().parent)

    # Paths (relative to root_dir, resolved via properties below)
    raw_dir_rel: str = "data/raw"
    annotations_dir_rel: str = "data/annotations"
    outputs_dir_rel: str = "outputs"
    chroma_dir_rel: str = "chroma_db"

    # Categories
    categories: Tuple[CategorySpec, ...] = DEFAULT_CATEGORIES

    # Phase 1A: Scraping
    target_num_images: int = 160
    min_short_side: int = 800
    request_delay_sec: float = 0.5
    max_retries: int = 3
    scrape_timeout_ms: int = 25000
    user_agent: str = (
        "AugleAIAssignmentBot/1.0 (https://github.com/12ATHARAV/augle-ai-assignment)"
    )

    # Phase 1A: Grounding DINO auto-labeling
    grounding_dino_model: str = "IDEA-Research/grounding-dino-tiny"
    box_threshold: float = 0.25
    text_threshold: float = 0.22
    nms_iou_threshold: float = 0.50
    min_box_pixels: int = 16
    min_box_area_ratio: float = 0.002
    max_box_area_ratio: float = 0.95
    num_label_samples: int = 8

    # Phase 1B: Dataset, split & OpenCV geometry
    train_split_ratio: float = 0.80
    img_size: int = 320
    norm_mean: Tuple[float, float, float] = (0.485, 0.456, 0.406)
    norm_std: Tuple[float, float, float] = (0.229, 0.224, 0.225)
    letterbox_pad_value: int = 114

    # Affine & photometric augmentation settings
    aug_prob: float = 0.85
    max_rotate_deg: float = 15.0
    scale_range: Tuple[float, float] = (0.85, 1.15)
    max_translate_frac: float = 0.08
    max_shear_deg: float = 6.0
    hflip_prob: float = 0.50
    brightness_delta: float = 0.15
    contrast_range: Tuple[float, float] = (0.85, 1.15)
    min_bbox_visibility: float = 0.25
    min_aug_box_pixels: float = 4.0

    # Phase 2: Model & training
    backbone_channels: Tuple[int, ...] = (32, 64, 128, 192, 256)
    grid_stride: int = 32
    epochs: int = 25
    batch_size: int = 8
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    grad_clip_norm: float = 5.0
    early_stopping_patience: int = 8
    lambda_obj: float = 1.0
    lambda_box: float = 5.0
    lambda_cls: float = 1.0
    pos_obj_weight: float = 4.0
    eval_conf_threshold: float = 0.05
    eval_nms_iou: float = 0.50
    num_workers: int = 0

    # Phase 3: Agentic RAG Data Auditor
    embed_model: str = "all-MiniLM-L6-v2"
    chroma_collection: str = "augle_dataset_audit"
    top_k: int = 6
    max_agent_iterations: int = 6
    default_groq_model: str = "llama-3.3-70b-versatile"
    default_gemini_model: str = "gemini-2.5-flash"

    @property
    def raw_dir(self) -> Path:
        return self.root_dir / self.raw_dir_rel

    @property
    def sources_csv_path(self) -> Path:
        return self.raw_dir / "sources.csv"

    @property
    def annotations_dir(self) -> Path:
        return self.root_dir / self.annotations_dir_rel

    @property
    def instances_json_path(self) -> Path:
        return self.annotations_dir / "instances.json"

    @property
    def train_json_path(self) -> Path:
        return self.annotations_dir / "train.json"

    @property
    def val_json_path(self) -> Path:
        return self.annotations_dir / "val.json"

    @property
    def outputs_dir(self) -> Path:
        return self.root_dir / self.outputs_dir_rel

    @property
    def label_samples_dir(self) -> Path:
        return self.outputs_dir / "label_samples"

    @property
    def augmented_samples_dir(self) -> Path:
        return self.outputs_dir / "augmented_samples"

    @property
    def checkpoints_dir(self) -> Path:
        return self.outputs_dir / "checkpoints"

    @property
    def tb_logs_dir(self) -> Path:
        return self.outputs_dir / "tb_logs"

    @property
    def metrics_log_path(self) -> Path:
        return self.outputs_dir / "metrics_log.json"

    @property
    def demo_run_path(self) -> Path:
        return self.outputs_dir / "demo_run.md"

    @property
    def chroma_dir(self) -> Path:
        return self.root_dir / self.chroma_dir_rel

    @property
    def num_classes(self) -> int:
        return len(self.categories)

    @property
    def grid_size(self) -> int:
        return self.img_size // self.grid_stride

    @property
    def id_to_name(self) -> Dict[int, str]:
        return {c.category_id: c.name for c in self.categories}

    @property
    def name_to_id(self) -> Dict[str, int]:
        return {c.name: c.category_id for c in self.categories}

    @property
    def coco_categories_list(self) -> List[Dict[str, object]]:
        return [
            {
                "id": c.category_id,
                "name": c.name,
                "supercategory": c.supercategory,
            }
            for c in self.categories
        ]
