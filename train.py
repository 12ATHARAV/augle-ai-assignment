"""Phase 2: Custom ResNet-style YOLO detector, custom GIoU loss & training loop.

Implements:
- `RobotArmDetector`: a hand-written ResNet-style backbone (Conv-BN-LeakyReLU +
  residual skip blocks downsampling by 32x) paired with a single-scale grid
  detection head (no pretrained or torchvision backbones).
- `DetectionLoss`: custom multi-part loss combining weighted BCEWithLogitsLoss
  for objectness, GIoU loss for bounding-box regression, and CrossEntropyLoss
  for classification, with explicit grid-cell target assignment.
- Manual PyTorch training loop with AdamW, CosineAnnealingLR, gradient clipping,
  EarlyStopping, best/last checkpoints, mAP@0.5 via pycocotools, TensorBoard
  (with image logging), optional W&B, and an 8-image overfit sanity check mode.
"""

from __future__ import annotations

import argparse
import copy
import io
import json
import math
import time
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter
from torchvision.ops import nms

from config import PipelineConfig, get_device, seed_everything
from dataset import (
    CocoDetectionDataset,
    detection_collate_fn,
    render_annotated_image,
    save_augmented_grid,
)


class ConvBNLeaky(nn.Module):
    """Basic Conv2d + BatchNorm2d + LeakyReLU building block."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: Optional[int] = None,
    ) -> None:
        super().__init__()
        if padding is None:
            padding = kernel_size // 2
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.LeakyReLU(0.1, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class ResidualBlock(nn.Module):
    """Two-layer 3x3 residual block with optional 1x1 strided projection shortcut."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = ConvBNLeaky(in_channels, out_channels, kernel_size=3, stride=stride)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)

        if stride != 1 or in_channels != out_channels:
            self.shortcut: nn.Module = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

        self.act = nn.LeakyReLU(0.1, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.bn2(self.conv2(self.conv1(x)))
        out = out + self.shortcut(x)
        return self.act(out)


class CompactResNetBackbone(nn.Module):
    """Hand-built 5-stage ResNet-style CNN downsampling input by stride 32."""

    def __init__(self, channels: Tuple[int, ...] = (32, 64, 128, 192, 256)) -> None:
        super().__init__()
        c1, c2, c3, c4, c5 = channels
        # Stage 1: stride 2 -> 160x160 for 320x320 input
        self.stage1 = nn.Sequential(
            ConvBNLeaky(3, c1, kernel_size=3, stride=2),
            ResidualBlock(c1, c1, stride=1),
        )
        # Stage 2: stride 4 -> 80x80
        self.stage2 = nn.Sequential(
            ResidualBlock(c1, c2, stride=2),
            ResidualBlock(c2, c2, stride=1),
        )
        # Stage 3: stride 8 -> 40x40
        self.stage3 = nn.Sequential(
            ResidualBlock(c2, c3, stride=2),
            ResidualBlock(c3, c3, stride=1),
        )
        # Stage 4: stride 16 -> 20x20
        self.stage4 = nn.Sequential(
            ResidualBlock(c3, c4, stride=2),
            ResidualBlock(c4, c4, stride=1),
        )
        # Stage 5: stride 32 -> 10x10
        self.stage5 = nn.Sequential(
            ResidualBlock(c4, c5, stride=2),
            ResidualBlock(c5, c5, stride=1),
        )
        self.out_channels = c5

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.stage5(x)
        return x


class GridDetectionHead(nn.Module):
    """Single-scale YOLO-style grid head predicting [obj, cx, cy, w, h, classes]."""

    def __init__(self, in_channels: int, num_classes: int) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.refine = nn.Sequential(
            ConvBNLeaky(in_channels, 128, kernel_size=1),
            ConvBNLeaky(128, 128, kernel_size=3),
        )
        # Output channels per cell: 1 objectness + 4 box coords + num_classes logits
        self.pred = nn.Conv2d(128, 5 + num_classes, kernel_size=1)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return self.pred(self.refine(feat))


class RobotArmDetector(nn.Module):
    """End-to-end custom CNN object detector (no pretrained weights)."""

    def __init__(
        self,
        num_classes: int,
        backbone_channels: Tuple[int, ...] = (32, 64, 128, 192, 256),
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.backbone = CompactResNetBackbone(channels=backbone_channels)
        self.head = GridDetectionHead(self.backbone.out_channels, num_classes)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(
                    m.weight, a=0.1, mode="fan_out", nonlinearity="leaky_relu"
                )
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return raw grid predictions of shape (B, 5 + num_classes, S, S)."""
        return self.head(self.backbone(x))


def assign_targets(
    targets: List[Dict[str, Any]],
    grid_size: int,
    img_size: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Assign each GT box to the grid cell containing its center (cx, cy).

    If multiple GT boxes map to the same grid cell, the larger-area box wins so
    every cell has a single unambiguous supervision target.

    Returns:
        target_obj: FloatTensor (B, S, S) with 1.0 on positive cells, 0.0 elsewhere.
        target_xyxy: FloatTensor (B, S, S, 4) normalized in [0, 1].
        target_cls: LongTensor (B, S, S) class index on positive cells.
        pos_mask: BoolTensor (B, S, S) marking responsible cells.
    """
    batch_size = len(targets)
    target_obj = torch.zeros(
        (batch_size, grid_size, grid_size), dtype=torch.float32, device=device
    )
    target_xyxy = torch.zeros(
        (batch_size, grid_size, grid_size, 4), dtype=torch.float32, device=device
    )
    target_cls = torch.zeros(
        (batch_size, grid_size, grid_size), dtype=torch.long, device=device
    )
    pos_mask = torch.zeros((batch_size, grid_size, grid_size), dtype=torch.bool, device=device)

    stride = float(img_size) / float(grid_size)

    for b, tgt in enumerate(targets):
        boxes = tgt["boxes"]  # (N, 4) in [0, img_size]
        labels = tgt["labels"]  # (N,)
        if boxes.numel() == 0:
            continue

        # Sort by ascending area so larger objects overwrite smaller collisions last
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        order = torch.argsort(areas)

        for idx in order.tolist():
            x1, y1, x2, y2 = boxes[idx].tolist()
            cx = 0.5 * (x1 + x2)
            cy = 0.5 * (y1 + y2)
            gx = min(grid_size - 1, max(0, int(cx / stride)))
            gy = min(grid_size - 1, max(0, int(cy / stride)))

            pos_mask[b, gy, gx] = True
            target_obj[b, gy, gx] = 1.0
            target_xyxy[b, gy, gx] = torch.tensor(
                [x1 / img_size, y1 / img_size, x2 / img_size, y2 / img_size],
                dtype=torch.float32,
                device=device,
            )
            target_cls[b, gy, gx] = int(labels[idx].item())

    return target_obj, target_xyxy, target_cls, pos_mask


def decode_grid_boxes_normalized(
    raw_box: torch.Tensor,
    grid_size: int,
) -> torch.Tensor:
    """Decode raw (B, 4, S, S) predictions into normalized [x1, y1, x2, y2] in [0, 1]."""
    batch_size = raw_box.shape[0]
    device = raw_box.device

    gy, gx = torch.meshgrid(
        torch.arange(grid_size, device=device, dtype=torch.float32),
        torch.arange(grid_size, device=device, dtype=torch.float32),
        indexing="ij",
    )
    gx = gx.view(1, grid_size, grid_size).expand(batch_size, -1, -1)
    gy = gy.view(1, grid_size, grid_size).expand(batch_size, -1, -1)

    cx = (gx + torch.sigmoid(raw_box[:, 0])) / float(grid_size)
    cy = (gy + torch.sigmoid(raw_box[:, 1])) / float(grid_size)
    w = torch.clamp(torch.sigmoid(raw_box[:, 2]), min=1e-4, max=1.0)
    h = torch.clamp(torch.sigmoid(raw_box[:, 3]), min=1e-4, max=1.0)

    x1 = cx - 0.5 * w
    y1 = cy - 0.5 * h
    x2 = cx + 0.5 * w
    y2 = cy + 0.5 * h
    return torch.stack([x1, y1, x2, y2], dim=-1)


def compute_giou(pred_xyxy: torch.Tensor, target_xyxy: torch.Tensor) -> torch.Tensor:
    """Compute element-wise Generalized IoU (GIoU) for matched box tensors (K, 4)."""
    eps = 1e-7
    px1, py1, px2, py2 = pred_xyxy.unbind(dim=-1)
    tx1, ty1, tx2, ty2 = target_xyxy.unbind(dim=-1)

    ix1 = torch.maximum(px1, tx1)
    iy1 = torch.maximum(py1, ty1)
    ix2 = torch.minimum(px2, tx2)
    iy2 = torch.minimum(py2, ty2)
    inter = torch.clamp(ix2 - ix1, min=0.0) * torch.clamp(iy2 - iy1, min=0.0)

    area_p = torch.clamp(px2 - px1, min=0.0) * torch.clamp(py2 - py1, min=0.0)
    area_t = torch.clamp(tx2 - tx1, min=0.0) * torch.clamp(ty2 - ty1, min=0.0)
    union = area_p + area_t - inter + eps
    iou = inter / union

    ex1 = torch.minimum(px1, tx1)
    ey1 = torch.minimum(py1, ty1)
    ex2 = torch.maximum(px2, tx2)
    ey2 = torch.maximum(py2, ty2)
    enc_area = torch.clamp(ex2 - ex1, min=0.0) * torch.clamp(ey2 - ey1, min=0.0) + eps

    return iou - (enc_area - union) / enc_area


class DetectionLoss(nn.Module):
    """Custom detection loss: weighted BCE objectness + GIoU box + CE class."""

    def __init__(self, cfg: PipelineConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.register_buffer(
            "pos_weight", torch.tensor([cfg.pos_obj_weight], dtype=torch.float32)
        )

    def forward(
        self,
        preds: torch.Tensor,
        targets: List[Dict[str, Any]],
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        grid_size = preds.shape[-1]
        device = preds.device

        target_obj, target_xyxy, target_cls, pos_mask = assign_targets(
            targets, grid_size=grid_size, img_size=self.cfg.img_size, device=device
        )

        obj_logits = preds[:, 0]  # (B, S, S)
        pred_boxes = decode_grid_boxes_normalized(preds[:, 1:5], grid_size=grid_size)
        cls_logits = preds[:, 5:].permute(0, 2, 3, 1)  # (B, S, S, C)

        loss_obj = F.binary_cross_entropy_with_logits(
            obj_logits,
            target_obj,
            pos_weight=self.pos_weight.to(device),
        )

        if pos_mask.any():
            matched_pred_boxes = pred_boxes[pos_mask]
            matched_tgt_boxes = target_xyxy[pos_mask]
            giou = compute_giou(matched_pred_boxes, matched_tgt_boxes)
            loss_box = (1.0 - giou).mean()

            loss_cls = F.cross_entropy(cls_logits[pos_mask], target_cls[pos_mask])
        else:
            loss_box = preds.sum() * 0.0
            loss_cls = preds.sum() * 0.0

        total = (
            self.cfg.lambda_obj * loss_obj
            + self.cfg.lambda_box * loss_box
            + self.cfg.lambda_cls * loss_cls
        )
        parts = {
            "total": float(total.item()),
            "obj": float(loss_obj.item()),
            "box": float(loss_box.item()),
            "cls": float(loss_cls.item()),
        }
        return total, parts


@torch.no_grad()
def decode_predictions(
    preds: torch.Tensor,
    img_size: int,
    conf_threshold: float,
    nms_iou: float,
) -> List[Dict[str, torch.Tensor]]:
    """Decode raw network predictions into filtered, NMS-pruned pixel boxes."""
    batch_size, _, grid_size, _ = preds.shape
    obj_probs = torch.sigmoid(preds[:, 0])  # (B, S, S)
    pred_boxes_norm = decode_grid_boxes_normalized(preds[:, 1:5], grid_size=grid_size)
    cls_probs = torch.softmax(preds[:, 5:], dim=1)  # (B, C, S, S)
    best_cls_prob, best_cls_idx = torch.max(cls_probs, dim=1)  # (B, S, S)

    scores_grid = obj_probs * best_cls_prob
    outputs: List[Dict[str, torch.Tensor]] = []

    for b in range(batch_size):
        scores_flat = scores_grid[b].reshape(-1)
        boxes_flat = (pred_boxes_norm[b].reshape(-1, 4) * float(img_size)).clamp(
            0.0, float(img_size)
        )
        labels_flat = best_cls_idx[b].reshape(-1)

        keep_mask = scores_flat >= conf_threshold
        if not keep_mask.any():
            outputs.append(
                {
                    "boxes": torch.zeros((0, 4), dtype=torch.float32),
                    "scores": torch.zeros((0,), dtype=torch.float32),
                    "labels": torch.zeros((0,), dtype=torch.int64),
                }
            )
            continue

        b_boxes = boxes_flat[keep_mask].cpu()
        b_scores = scores_flat[keep_mask].cpu()
        b_labels = labels_flat[keep_mask].cpu()

        kept_indices: List[int] = []
        for cls_id in b_labels.unique().tolist():
            cls_mask = torch.where(b_labels == cls_id)[0]
            keep_cls = nms(b_boxes[cls_mask], b_scores[cls_mask], nms_iou)
            kept_indices.extend(cls_mask[keep_cls].tolist())

        kept_t = torch.tensor(kept_indices, dtype=torch.long)
        order = torch.argsort(b_scores[kept_t], descending=True)[:50]
        final_idx = kept_t[order]
        outputs.append(
            {
                "boxes": b_boxes[final_idx],
                "scores": b_scores[final_idx],
                "labels": b_labels[final_idx],
            }
        )

    return outputs


class EarlyStopping:
    """Stops training when validation loss stalls and restores best model weights."""

    def __init__(self, patience: int = 8, min_delta: float = 1e-4) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss: float = math.inf
        self.best_epoch: int = 0
        self.counter: int = 0
        self.best_state: Optional[Dict[str, torch.Tensor]] = None
        self.should_stop: bool = False

    def step(self, val_loss: float, model: nn.Module, epoch: int) -> bool:
        """Update early-stopping state; return True if a new best was achieved."""
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.best_epoch = epoch
            self.counter = 0
            self.best_state = copy.deepcopy(model.state_dict())
            return True
        self.counter += 1
        if self.counter >= self.patience:
            self.should_stop = True
        return False

    def restore_best(self, model: nn.Module) -> None:
        if self.best_state is not None:
            model.load_state_dict(self.best_state)


@torch.no_grad()
def evaluate_val(
    model: nn.Module,
    val_loader: DataLoader,
    criterion: DetectionLoss,
    val_coco_path: Path,
    cfg: PipelineConfig,
    device: torch.device,
) -> Tuple[Dict[str, float], float, Optional[Tuple[torch.Tensor, Dict[str, torch.Tensor]]]]:
    """Evaluate validation loss, compute mAP@0.5 via pycocotools, and return sample pred."""
    model.eval()
    loss_sums = {"total": 0.0, "obj": 0.0, "box": 0.0, "cls": 0.0}
    num_batches = 0

    coco_predictions: List[Dict[str, Any]] = []
    idx_to_cat_id = {idx: cat.category_id for idx, cat in enumerate(cfg.categories)}
    sample_vis: Optional[Tuple[torch.Tensor, Dict[str, torch.Tensor]]] = None

    for images, targets in val_loader:
        images = images.to(device)
        preds = model(images)
        _, parts = criterion(preds, targets)
        for k in loss_sums:
            loss_sums[k] += parts[k]
        num_batches += 1

        decoded = decode_predictions(
            preds,
            img_size=cfg.img_size,
            conf_threshold=cfg.eval_conf_threshold,
            nms_iou=cfg.eval_nms_iou,
        )

        if sample_vis is None and len(targets) > 0:
            sample_vis = (images[0].cpu(), decoded[0])

        for tgt, det in zip(targets, decoded):
            scale, pad_left, pad_top = tgt["letterbox_meta"]
            orig_h, orig_w = tgt["orig_size"]
            img_id = int(tgt["image_id"])

            boxes_np = det["boxes"].numpy()
            scores_np = det["scores"].numpy()
            labels_np = det["labels"].numpy()

            for box, score, cls_idx in zip(boxes_np, scores_np, labels_np):
                x1 = max(0.0, min(float(orig_w), (box[0] - pad_left) / scale))
                y1 = max(0.0, min(float(orig_h), (box[1] - pad_top) / scale))
                x2 = max(0.0, min(float(orig_w), (box[2] - pad_left) / scale))
                y2 = max(0.0, min(float(orig_h), (box[3] - pad_top) / scale))
                bw = x2 - x1
                bh = y2 - y1
                if bw <= 0.0 or bh <= 0.0:
                    continue
                coco_predictions.append(
                    {
                        "image_id": img_id,
                        "category_id": idx_to_cat_id[int(cls_idx)],
                        "bbox": [round(x1, 2), round(y1, 2), round(bw, 2), round(bh, 2)],
                        "score": round(float(score), 4),
                    }
                )

    avg_losses = {k: v / max(1, num_batches) for k, v in loss_sums.items()}

    map50 = 0.0
    if coco_predictions:
        with redirect_stdout(io.StringIO()):
            coco_gt = COCO(str(val_coco_path))
            coco_dt = coco_gt.loadRes(coco_predictions)
            coco_eval = COCOeval(coco_gt, coco_dt, iouType="bbox")
            coco_eval.params.iouThrs = np.array([0.5])
            coco_eval.evaluate()
            coco_eval.accumulate()
            coco_eval.summarize()
        map50 = float(max(0.0, coco_eval.stats[0]))

    return avg_losses, map50, sample_vis


def run_overfit_sanity_check(
    cfg: PipelineConfig,
    device: torch.device,
    steps: int = 150,
    subset_size: int = 8,
) -> Dict[str, Any]:
    """Train briefly on 8 fixed images without augmentations to verify loss -> ~0."""
    print(
        f"\n[Sanity Check] Overfitting {subset_size} images for {steps} steps on {device}..."
    )
    ds = CocoDetectionDataset(cfg.train_json_path, cfg.raw_dir, cfg, augment=False)
    n = min(subset_size, len(ds))
    sub = Subset(ds, list(range(n)))
    loader = DataLoader(sub, batch_size=n, shuffle=False, collate_fn=detection_collate_fn)
    # Cache the single fixed 8-image batch in memory so we don't re-decode JPEGs every step.
    fixed_images, fixed_targets = next(iter(loader))
    fixed_images = fixed_images.to(device)

    model = RobotArmDetector(
        num_classes=cfg.num_classes, backbone_channels=cfg.backbone_channels
    ).to(device)
    criterion = DetectionLoss(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.0)

    initial_loss = None
    final_loss = None
    log_steps = {1, max(1, steps // 4), max(1, steps // 2), max(1, (3 * steps) // 4), steps}
    for step in range(1, steps + 1):
        model.train()
        optimizer.zero_grad()
        preds = model(fixed_images)
        loss, parts = criterion(preds, fixed_targets)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
        optimizer.step()

        avg_loss = float(loss.item())
        if step == 1:
            initial_loss = avg_loss
        final_loss = avg_loss
        if step in log_steps:
            print(
                f"  Overfit step {step:03d}/{steps}: total={avg_loss:.4f} "
                f"(obj={parts['obj']:.4f}, box={parts['box']:.4f}, cls={parts['cls']:.4f})"
            )

    return {
        "subset_size": n,
        "steps": steps,
        "initial_loss": round(initial_loss or 0.0, 4),
        "final_loss": round(final_loss or 0.0, 4),
    }


def train_pipeline(
    cfg: PipelineConfig, use_wandb: bool = False, run_overfit: bool = True
) -> None:
    """Run full Phase 2 training, evaluation, logging, and checkpointing."""
    seed_everything(cfg.seed)
    device = get_device()
    cfg.checkpoints_dir.mkdir(parents=True, exist_ok=True)
    cfg.tb_logs_dir.mkdir(parents=True, exist_ok=True)

    overfit_stats: Optional[Dict[str, Any]] = None
    if run_overfit:
        overfit_stats = run_overfit_sanity_check(cfg, device)

    train_ds = CocoDetectionDataset(cfg.train_json_path, cfg.raw_dir, cfg, augment=True)
    val_ds = CocoDetectionDataset(cfg.val_json_path, cfg.raw_dir, cfg, augment=False)

    # Save an augmented visual grid to outputs/augmented_samples/ as proof of geometry
    aug_grid_path = save_augmented_grid(train_ds, cfg)
    print(f"[Dataset] Saved augmented sample grid to {aug_grid_path}")

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        collate_fn=detection_collate_fn,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        collate_fn=detection_collate_fn,
    )

    model = RobotArmDetector(
        num_classes=cfg.num_classes, backbone_channels=cfg.backbone_channels
    ).to(device)
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"\n[Train] RobotArmDetector on {device} | trainable params={param_count:,} "
        f"| train={len(train_ds)}, val={len(val_ds)}, epochs={cfg.epochs}"
    )

    criterion = DetectionLoss(cfg).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, cfg.epochs), eta_min=cfg.learning_rate * 0.05
    )
    early_stopper = EarlyStopping(patience=cfg.early_stopping_patience)

    writer = SummaryWriter(log_dir=str(cfg.tb_logs_dir))
    wandb_run = None
    if use_wandb:
        try:
            import wandb

            wandb_run = wandb.init(
                project="augle-robotic-arm-detector",
                config={
                    "epochs": cfg.epochs,
                    "batch_size": cfg.batch_size,
                    "lr": cfg.learning_rate,
                    "img_size": cfg.img_size,
                    "params": param_count,
                },
                mode="offline",
            )
        except Exception as exc:
            print(
                f"[Warn] W&B requested but unavailable ({exc}); continuing with TensorBoard."
            )

    epoch_history: List[Dict[str, Any]] = []
    start_time = time.time()

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        train_sums = {"total": 0.0, "obj": 0.0, "box": 0.0, "cls": 0.0}
        train_batches = 0
        sample_aug_vis: Optional[Tuple[torch.Tensor, Dict[str, Any]]] = None

        for images, targets in train_loader:
            if sample_aug_vis is None and len(targets) > 0:
                sample_aug_vis = (images[0].cpu(), targets[0])

            images = images.to(device)
            optimizer.zero_grad()
            preds = model(images)
            loss, parts = criterion(preds, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
            optimizer.step()

            for k in train_sums:
                train_sums[k] += parts[k]
            train_batches += 1

        scheduler.step()
        current_lr = float(optimizer.param_groups[0]["lr"])
        train_avg = {k: v / max(1, train_batches) for k, v in train_sums.items()}

        val_avg, val_map50, sample_val_vis = evaluate_val(
            model, val_loader, criterion, cfg.val_json_path, cfg, device
        )

        is_best = early_stopper.step(val_avg["total"], model, epoch)

        # Save last and best checkpoints
        ckpt_payload = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "val_loss": val_avg["total"],
            "val_map50": val_map50,
            "img_size": cfg.img_size,
            "num_classes": cfg.num_classes,
        }
        torch.save(ckpt_payload, cfg.checkpoints_dir / "last.pt")
        if is_best:
            torch.save(ckpt_payload, cfg.checkpoints_dir / "best.pt")

        # TensorBoard scalar & image logging at each epoch checkpoint
        writer.add_scalar("loss/train_total", train_avg["total"], epoch)
        writer.add_scalar("loss/val_total", val_avg["total"], epoch)
        writer.add_scalar("loss_parts/train_obj", train_avg["obj"], epoch)
        writer.add_scalar("loss_parts/train_box", train_avg["box"], epoch)
        writer.add_scalar("loss_parts/train_cls", train_avg["cls"], epoch)
        writer.add_scalar("metrics/val_mAP50", val_map50, epoch)
        writer.add_scalar("lr", current_lr, epoch)

        if sample_aug_vis is not None:
            aug_img = render_annotated_image(
                sample_aug_vis[0],
                sample_aug_vis[1]["boxes"],
                sample_aug_vis[1]["labels"],
                cfg,
            )
            writer.add_image("samples/train_augmented", aug_img, epoch, dataformats="HWC")

        if sample_val_vis is not None:
            val_img = render_annotated_image(
                sample_val_vis[0],
                sample_val_vis[1]["boxes"],
                sample_val_vis[1]["labels"],
                cfg,
                scores=sample_val_vis[1]["scores"],
            )
            writer.add_image("samples/val_predictions", val_img, epoch, dataformats="HWC")

        if wandb_run is not None:
            wandb_run.log(
                {
                    "epoch": epoch,
                    "train_loss": train_avg["total"],
                    "val_loss": val_avg["total"],
                    "val_map50": val_map50,
                    "lr": current_lr,
                }
            )

        epoch_record = {
            "epoch": epoch,
            "lr": round(current_lr, 6),
            "train_loss": round(train_avg["total"], 4),
            "train_obj_loss": round(train_avg["obj"], 4),
            "train_box_loss": round(train_avg["box"], 4),
            "train_cls_loss": round(train_avg["cls"], 4),
            "val_loss": round(val_avg["total"], 4),
            "val_obj_loss": round(val_avg["obj"], 4),
            "val_box_loss": round(val_avg["box"], 4),
            "val_cls_loss": round(val_avg["cls"], 4),
            "val_map50": round(val_map50, 4),
            "is_best": is_best,
        }
        epoch_history.append(epoch_record)

        star = " *" if is_best else ""
        print(
            f"Epoch {epoch:02d}/{cfg.epochs:02d} | "
            f"train_loss={train_avg['total']:.4f} | "
            f"val_loss={val_avg['total']:.4f} | "
            f"mAP@0.5={val_map50:.4f} | lr={current_lr:.6f}{star}"
        )

        if early_stopper.should_stop:
            print(
                f"[EarlyStopping] Triggered at epoch {epoch} "
                f"(best epoch={early_stopper.best_epoch}, "
                f"best val_loss={early_stopper.best_loss:.4f})."
            )
            break

    early_stopper.restore_best(model)
    elapsed_sec = round(time.time() - start_time, 2)
    writer.close()
    if wandb_run is not None:
        wandb_run.finish()

    best_map_entry = max(epoch_history, key=lambda r: r["val_map50"])
    metrics_payload = {
        "model": "RobotArmDetector (Custom ResNet + Single-Scale Grid Head)",
        "device": str(device),
        "trainable_params": param_count,
        "img_size": cfg.img_size,
        "grid_size": cfg.grid_size,
        "train_images": len(train_ds),
        "val_images": len(val_ds),
        "epochs_completed": len(epoch_history),
        "early_stopped": early_stopper.should_stop,
        "best_val_loss_epoch": early_stopper.best_epoch,
        "best_val_loss": round(early_stopper.best_loss, 4),
        "best_val_map50_epoch": best_map_entry["epoch"],
        "best_val_map50": best_map_entry["val_map50"],
        "training_seconds": elapsed_sec,
        "overfit_sanity_check": overfit_stats,
        "history": epoch_history,
    }
    cfg.metrics_log_path.parent.mkdir(parents=True, exist_ok=True)
    with cfg.metrics_log_path.open("w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    print(
        f"\n[Done] Training finished in {elapsed_sec}s. "
        f"Best val_loss={early_stopper.best_loss:.4f} (ep {early_stopper.best_epoch}), "
        f"Best mAP@0.5={best_map_entry['val_map50']:.4f} (ep {best_map_entry['epoch']}). "
        f"Metrics saved to {cfg.metrics_log_path}."
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 2: Train custom ResNet-YOLO detector from scratch."
    )
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--img-size", type=int, default=320)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--wandb", action="store_true", help="Enable W&B offline logging.")
    parser.add_argument(
        "--skip-overfit-check",
        action="store_true",
        help="Skip the 8-image overfit sanity check before full training.",
    )
    parser.add_argument(
        "--overfit-only",
        action="store_true",
        help="Run only the 8-image overfit sanity check and exit.",
    )
    parser.add_argument("--overfit-steps", type=int, default=150)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = PipelineConfig(
        seed=args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        img_size=args.img_size,
    )
    if args.overfit_only:
        seed_everything(cfg.seed)
        device = get_device()
        stats = run_overfit_sanity_check(cfg, device, steps=args.overfit_steps)
        if cfg.metrics_log_path.exists():
            with cfg.metrics_log_path.open("r", encoding="utf-8") as f:
                payload = json.load(f)
            payload["overfit_sanity_check"] = stats
            with cfg.metrics_log_path.open("w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
        return

    train_pipeline(
        cfg,
        use_wandb=args.wandb,
        run_overfit=not args.skip_overfit_check,
    )


if __name__ == "__main__":
    main()
