"""Phase 1 (cont.): Custom PyTorch Dataset and OpenCV geometry preprocessing.

Implements `CocoDetectionDataset` from scratch (without torchvision.datasets),
an aspect-preserving letterbox resizer, a unified 2x3 affine augmentation matrix
(rotation, scale, translation, shear, horizontal flip), exact 4-corner bounding
box transformation with clipping and degenerate-box filtering, photometric
jitter, ImageNet normalization to CHW tensors, and custom `collate_fn`.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from config import PipelineConfig


def letterbox_image(
    image_rgb: np.ndarray,
    boxes_xyxy: np.ndarray,
    target_size: int,
    pad_value: int = 114,
) -> Tuple[np.ndarray, np.ndarray, Tuple[float, int, int]]:
    """Resize an RGB image to (target_size, target_size) preserving aspect ratio.

    Scales the image uniformly so the longer edge equals `target_size`, pads
    the shorter dimension symmetrically with `pad_value`, and maps all bounding
    boxes into the padded coordinate frame.

    Args:
        image_rgb: Input RGB image of shape (H, W, 3).
        boxes_xyxy: Float array of shape (N, 4) in [x1, y1, x2, y2] pixels.
        target_size: Target square output side length in pixels.
        pad_value: Constant border fill value (0-255).

    Returns:
        Tuple of (letterboxed_image, adjusted_boxes_xyxy, (scale, pad_left, pad_top)).
    """
    orig_h, orig_w = image_rgb.shape[:2]
    scale = min(float(target_size) / float(orig_w), float(target_size) / float(orig_h))
    new_w = max(1, int(round(orig_w * scale)))
    new_h = max(1, int(round(orig_h * scale)))

    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(image_rgb, (new_w, new_h), interpolation=interp)

    pad_w = target_size - new_w
    pad_h = target_size - new_h
    pad_left = pad_w // 2
    pad_right = pad_w - pad_left
    pad_top = pad_h // 2
    pad_bottom = pad_h - pad_top

    padded = cv2.copyMakeBorder(
        resized,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
        borderType=cv2.BORDER_CONSTANT,
        value=(pad_value, pad_value, pad_value),
    )

    if boxes_xyxy.size == 0:
        return padded, np.zeros((0, 4), dtype=np.float32), (scale, pad_left, pad_top)

    out_boxes = boxes_xyxy.astype(np.float32).copy()
    out_boxes[:, [0, 2]] = out_boxes[:, [0, 2]] * scale + float(pad_left)
    out_boxes[:, [1, 3]] = out_boxes[:, [1, 3]] * scale + float(pad_top)
    out_boxes[:, [0, 2]] = np.clip(out_boxes[:, [0, 2]], 0.0, float(target_size))
    out_boxes[:, [1, 3]] = np.clip(out_boxes[:, [1, 3]], 0.0, float(target_size))
    return padded, out_boxes, (scale, pad_left, pad_top)


def build_affine_matrix(
    width: int,
    height: int,
    angle_deg: float = 0.0,
    scale: float = 1.0,
    tx_px: float = 0.0,
    ty_px: float = 0.0,
    shear_x_deg: float = 0.0,
    shear_y_deg: float = 0.0,
    hflip: bool = False,
) -> np.ndarray:
    """Build an explicit 2x3 affine matrix around the image center.

    Composes: center-to-origin -> optional horizontal flip -> scale -> shear ->
    rotation -> origin-to-center + translation. Using the exact same 2x3 matrix
    for both `cv2.warpAffine` and the 4 bounding-box corners guarantees zero
    coordinate convention mismatch.

    Returns:
        np.ndarray of shape (2, 3), dtype float64.
    """
    cx = width / 2.0
    cy = height / 2.0

    t_to_origin = np.array(
        [[1.0, 0.0, -cx], [0.0, 1.0, -cy], [0.0, 0.0, 1.0]], dtype=np.float64
    )
    flip_m = np.array(
        [[-1.0 if hflip else 1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    scale_m = np.array(
        [[scale, 0.0, 0.0], [0.0, scale, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
    )
    shear_m = np.array(
        [
            [1.0, math.tan(math.radians(shear_x_deg)), 0.0],
            [math.tan(math.radians(shear_y_deg)), 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    rad = math.radians(angle_deg)
    cos_a = math.cos(rad)
    sin_a = math.sin(rad)
    rot_m = np.array(
        [[cos_a, -sin_a, 0.0], [sin_a, cos_a, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
    )
    t_back = np.array(
        [[1.0, 0.0, cx + tx_px], [0.0, 1.0, cy + ty_px], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )

    full = t_back @ rot_m @ shear_m @ scale_m @ flip_m @ t_to_origin
    return full[:2, :]


def transform_bboxes_affine(
    boxes_xyxy: np.ndarray,
    labels: np.ndarray,
    affine_2x3: np.ndarray,
    width: int,
    height: int,
    min_visibility: float = 0.25,
    min_pixels: float = 4.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Transform all 4 corners of each bbox through `affine_2x3` and filter.

    For each box, transforms its 4 corners, computes the tight axis-aligned
    enclosing box, clips it to [0, width] x [0, height], and discards boxes
    that become degenerate or lose most of their pre-clipping area.

    Args:
        boxes_xyxy: Array of shape (N, 4) in [x1, y1, x2, y2].
        labels: Array of shape (N,) with integer class indices.
        affine_2x3: 2x3 affine matrix used for `cv2.warpAffine`.
        width: Target image width in pixels.
        height: Target image height in pixels.
        min_visibility: Minimum ratio (clipped_area / unclipped_aabb_area).
        min_pixels: Minimum surviving box width and height in pixels.

    Returns:
        Tuple of (filtered_boxes_xyxy, filtered_labels).
    """
    if boxes_xyxy.size == 0:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int64)

    boxes = boxes_xyxy.astype(np.float64)
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]

    # Build homogeneous corner coordinates: shape (N, 4, 3)
    corners = np.stack(
        [
            np.stack([x1, y1, np.ones_like(x1)], axis=-1),
            np.stack([x2, y1, np.ones_like(x1)], axis=-1),
            np.stack([x2, y2, np.ones_like(x1)], axis=-1),
            np.stack([x1, y2, np.ones_like(x1)], axis=-1),
        ],
        axis=1,
    )

    # Apply M_2x3 to all corners -> shape (N, 4, 2)
    transformed = corners @ affine_2x3.T
    tx_min = transformed[:, :, 0].min(axis=1)
    ty_min = transformed[:, :, 1].min(axis=1)
    tx_max = transformed[:, :, 0].max(axis=1)
    ty_max = transformed[:, :, 1].max(axis=1)

    unclipped_w = np.maximum(0.0, tx_max - tx_min)
    unclipped_h = np.maximum(0.0, ty_max - ty_min)
    unclipped_area = unclipped_w * unclipped_h

    cx1 = np.clip(tx_min, 0.0, float(width))
    cy1 = np.clip(ty_min, 0.0, float(height))
    cx2 = np.clip(tx_max, 0.0, float(width))
    cy2 = np.clip(ty_max, 0.0, float(height))

    clipped_w = np.maximum(0.0, cx2 - cx1)
    clipped_h = np.maximum(0.0, cy2 - cy1)
    clipped_area = clipped_w * clipped_h

    orig_w = np.maximum(0.0, x2 - x1)
    orig_h = np.maximum(0.0, y2 - y1)

    visibility = np.where(
        unclipped_area > 1e-6, clipped_area / np.maximum(unclipped_area, 1e-6), 0.0
    )

    keep = (
        (orig_w > 1e-3)
        & (orig_h > 1e-3)
        & (clipped_w >= min_pixels)
        & (clipped_h >= min_pixels)
        & (visibility >= min_visibility)
    )

    out_boxes = np.stack([cx1[keep], cy1[keep], cx2[keep], cy2[keep]], axis=-1).astype(
        np.float32
    )
    out_labels = labels[keep].astype(np.int64)
    return out_boxes, out_labels


def apply_photometric_jitter(
    image_rgb: np.ndarray,
    brightness_delta: float,
    contrast_factor: float,
) -> np.ndarray:
    """Adjust image contrast and brightness in RGB uint8 space."""
    shifted = (
        image_rgb.astype(np.float32) * float(contrast_factor)
        + float(brightness_delta) * 255.0
    )
    return np.clip(shifted, 0.0, 255.0).astype(np.uint8)


def normalize_to_tensor(
    image_rgb: np.ndarray,
    mean: Sequence[float],
    std: Sequence[float],
) -> torch.Tensor:
    """Convert HWC uint8 RGB image to normalized CHW float32 PyTorch tensor."""
    img_f = image_rgb.astype(np.float32) / 255.0
    mean_arr = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.asarray(std, dtype=np.float32).reshape(1, 1, 3)
    normed = (img_f - mean_arr) / std_arr
    chw = np.transpose(normed, (2, 0, 1))
    return torch.from_numpy(np.ascontiguousarray(chw))


def denormalize_to_rgb(
    tensor_chw: torch.Tensor,
    mean: Sequence[float],
    std: Sequence[float],
) -> np.ndarray:
    """Invert CHW tensor normalization back to HWC uint8 RGB for visualization."""
    arr = tensor_chw.detach().cpu().numpy().transpose(1, 2, 0)
    mean_arr = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.asarray(std, dtype=np.float32).reshape(1, 1, 3)
    rgb = (arr * std_arr + mean_arr) * 255.0
    return np.clip(rgb, 0.0, 255.0).astype(np.uint8)


class CocoDetectionDataset(Dataset):
    """From-scratch PyTorch Dataset reading COCO JSON and OpenCV transforms."""

    def __init__(
        self,
        coco_json_path: Path,
        images_dir: Path,
        cfg: PipelineConfig,
        augment: bool = False,
    ) -> None:
        super().__init__()
        self.coco_json_path = Path(coco_json_path)
        self.images_dir = Path(images_dir)
        self.cfg = cfg
        self.augment = augment

        with self.coco_json_path.open("r", encoding="utf-8") as f:
            coco_data = json.load(f)

        self.categories: List[Dict[str, Any]] = sorted(
            coco_data["categories"], key=lambda c: c["id"]
        )
        # Map COCO category_id (e.g., 1,2,3) -> contiguous 0-based class index (0,1,2)
        self.cat_id_to_idx: Dict[int, int] = {
            cat["id"]: idx for idx, cat in enumerate(self.categories)
        }
        self.idx_to_name: Dict[int, str] = {
            idx: cat["name"] for idx, cat in enumerate(self.categories)
        }

        self.images: List[Dict[str, Any]] = list(coco_data["images"])
        self.anns_by_image: Dict[int, List[Dict[str, Any]]] = {
            img["id"]: [] for img in self.images
        }
        for ann in coco_data["annotations"]:
            img_id = ann["image_id"]
            if img_id in self.anns_by_image:
                self.anns_by_image[img_id].append(ann)

    def __len__(self) -> int:
        return len(self.images)

    def _sample_affine_params(self) -> Dict[str, Any]:
        """Sample random geometric augmentation parameters from config bounds."""
        angle = random.uniform(-self.cfg.max_rotate_deg, self.cfg.max_rotate_deg)
        scale = random.uniform(*self.cfg.scale_range)
        max_shift = self.cfg.max_translate_frac * self.cfg.img_size
        tx = random.uniform(-max_shift, max_shift)
        ty = random.uniform(-max_shift, max_shift)
        shear_x = random.uniform(-self.cfg.max_shear_deg, self.cfg.max_shear_deg)
        shear_y = random.uniform(-self.cfg.max_shear_deg, self.cfg.max_shear_deg)
        hflip = random.random() < self.cfg.hflip_prob
        return {
            "angle_deg": angle,
            "scale": scale,
            "tx_px": tx,
            "ty_px": ty,
            "shear_x_deg": shear_x,
            "shear_y_deg": shear_y,
            "hflip": hflip,
        }

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, Dict[str, Any]]:
        img_meta = self.images[index]
        img_path = self.images_dir / img_meta["file_name"]
        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Failed to read image with OpenCV: {img_path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        orig_h, orig_w = rgb.shape[:2]

        anns = self.anns_by_image.get(img_meta["id"], [])
        if anns:
            xywh = np.array([a["bbox"] for a in anns], dtype=np.float32)
            boxes_xyxy = np.column_stack(
                [xywh[:, 0], xywh[:, 1], xywh[:, 0] + xywh[:, 2], xywh[:, 1] + xywh[:, 3]]
            )
            labels = np.array(
                [self.cat_id_to_idx[a["category_id"]] for a in anns], dtype=np.int64
            )
        else:
            boxes_xyxy = np.zeros((0, 4), dtype=np.float32)
            labels = np.zeros((0,), dtype=np.int64)

        # 1. Letterbox resize to fixed square (img_size x img_size)
        lb_img, lb_boxes, lb_meta = letterbox_image(
            rgb,
            boxes_xyxy,
            target_size=self.cfg.img_size,
            pad_value=self.cfg.letterbox_pad_value,
        )

        # 2. Optional affine + photometric augmentation
        if self.augment and random.random() < self.cfg.aug_prob:
            params = self._sample_affine_params()
            affine_m = build_affine_matrix(
                width=self.cfg.img_size,
                height=self.cfg.img_size,
                **params,
            )
            lb_img = cv2.warpAffine(
                lb_img,
                affine_m,
                (self.cfg.img_size, self.cfg.img_size),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(
                    self.cfg.letterbox_pad_value,
                    self.cfg.letterbox_pad_value,
                    self.cfg.letterbox_pad_value,
                ),
            )
            lb_boxes, labels = transform_bboxes_affine(
                lb_boxes,
                labels,
                affine_m,
                width=self.cfg.img_size,
                height=self.cfg.img_size,
                min_visibility=self.cfg.min_bbox_visibility,
                min_pixels=self.cfg.min_aug_box_pixels,
            )
            brightness = random.uniform(
                -self.cfg.brightness_delta, self.cfg.brightness_delta
            )
            contrast = random.uniform(*self.cfg.contrast_range)
            lb_img = apply_photometric_jitter(lb_img, brightness, contrast)

        # 3. Normalize & convert HWC -> CHW tensor
        img_tensor = normalize_to_tensor(lb_img, self.cfg.norm_mean, self.cfg.norm_std)

        target: Dict[str, Any] = {
            "boxes": torch.as_tensor(lb_boxes, dtype=torch.float32),
            "labels": torch.as_tensor(labels, dtype=torch.int64),
            "image_id": int(img_meta["id"]),
            "file_name": img_meta["file_name"],
            "orig_size": (orig_h, orig_w),
            "letterbox_meta": lb_meta,
        }
        return img_tensor, target


def detection_collate_fn(
    batch: Sequence[Tuple[torch.Tensor, Dict[str, Any]]],
) -> Tuple[torch.Tensor, List[Dict[str, Any]]]:
    """Custom collate function stacking image tensors and preserving variable-size targets."""
    images = torch.stack([item[0] for item in batch], dim=0)
    targets = [item[1] for item in batch]
    return images, targets


def render_annotated_image(
    image_tensor: torch.Tensor,
    boxes_xyxy: torch.Tensor,
    labels: torch.Tensor,
    cfg: PipelineConfig,
    scores: Optional[torch.Tensor] = None,
) -> np.ndarray:
    """Draw boxes on a normalized CHW tensor and return an HWC uint8 RGB array."""
    rgb = denormalize_to_rgb(image_tensor, cfg.norm_mean, cfg.norm_std).copy()
    palette = {
        0: (46, 204, 113),   # robotic_arm
        1: (52, 152, 219),   # gripper
        2: (255, 165, 0),    # base_pedestal
    }
    idx_to_name = {idx: cat.name for idx, cat in enumerate(cfg.categories)}

    boxes_np = boxes_xyxy.detach().cpu().numpy()
    labels_np = labels.detach().cpu().numpy()
    scores_np = scores.detach().cpu().numpy() if scores is not None else None

    for i, (box, cls_idx) in enumerate(zip(boxes_np, labels_np)):
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        color = palette.get(int(cls_idx), (255, 255, 255))
        name = idx_to_name.get(int(cls_idx), str(cls_idx))
        text = f"{name} {scores_np[i]:.2f}" if scores_np is not None else name
        cv2.rectangle(rgb, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            rgb,
            text,
            (x1, max(12, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            color,
            1,
            cv2.LINE_AA,
        )
    return rgb


def save_augmented_grid(
    dataset: CocoDetectionDataset,
    cfg: PipelineConfig,
    out_path: Optional[Path] = None,
    num_samples: int = 8,
) -> Path:
    """Save a 2x4 visual grid of augmented dataset samples with transformed boxes."""
    cfg.augmented_samples_dir.mkdir(parents=True, exist_ok=True)
    target_path = out_path or (cfg.augmented_samples_dir / "augmented_grid.png")

    tiles: List[np.ndarray] = []
    count = min(num_samples, len(dataset))
    for i in range(count):
        img_t, tgt = dataset[i]
        rgb = render_annotated_image(img_t, tgt["boxes"], tgt["labels"], cfg)
        tiles.append(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

    # Pad up to 8 tiles if dataset is smaller
    while len(tiles) < 8 and tiles:
        tiles.append(np.zeros_like(tiles[0]))

    row1 = np.hstack(tiles[:4])
    row2 = np.hstack(tiles[4:8])
    grid = np.vstack([row1, row2])
    cv2.imwrite(str(target_path), grid)
    return target_path
