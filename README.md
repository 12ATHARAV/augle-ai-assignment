# Augle AI — End-to-End Automated Vision & Agentic RAG Pipeline

An end-to-end, CPU-compatible ML engineering pipeline targeting **industrial robotic arms** (`robotic_arm`, `gripper`, `base_pedestal`):

1. **Phase 1A (`collect_and_annotate.py`)**: Headless Chromium scraping via **Playwright** (`>=150` verified high-resolution images), zero-shot bounding-box auto-labeling with HuggingFace **Grounding DINO** (`IDEA-Research/grounding-dino-tiny`), strict **COCO JSON** export + `80/20` seeded split, and `validate_coco()` enforcement.
2. **Phase 1B (`dataset.py`, `tests/test_geometry.py`)**: From-scratch PyTorch `CocoDetectionDataset` (no `torchvision.datasets`) with an **OpenCV** aspect-preserving letterbox resize, unified `2x3` affine augmentation matrix (rotation, scale, translation, shear, horizontal flip), exact 4-corner bounding-box transformation, clipping, and degenerate-box removal.
3. **Phase 2 (`train.py`)**: Hand-written custom ResNet-style CNN backbone + single-scale YOLO-style grid head (`RobotArmDetector`, `4,365,096` params, zero pretrained weights), custom multi-part loss (`BCEWithLogitsLoss` + **GIoU** + `CrossEntropyLoss`), manual training loop (`AdamW`, `CosineAnnealingLR`, gradient clipping, `EarlyStopping`), `pycocotools` `mAP@0.5`, TensorBoard scalar + image logging, optional W&B offline mode, and an 8-image overfit sanity check.
4. **Phase 3 (`llm_auditor.py`)**: Agentic RAG Data & Training Auditor that semantically chunks COCO JSON + `outputs/metrics_log.json`, embeds locally with `all-MiniLM-L6-v2` into persistent **ChromaDB** (`./chroma_db`), and answers natural-language health queries via native tool/function calling (**Groq** free tier `openai/gpt-oss-120b` or **Google Gemini** `gemini-2.5-flash`) backed by 4 exact Python analytical tools.

---

## Architecture Diagram

```mermaid
flowchart TB
    subgraph Phase1["Phase 1: Data Curation & Geometry"]
        S[Playwright Chromium Scraper<br/>Wikimedia Commons + Pexels] -->|160 images >=800px + sources.csv| GD[Grounding DINO Tiny<br/>Zero-Shot + Per-Class NMS]
        GD -->|instances.json / train.json / val.json| VAL[validate_coco<br/>jsonschema + pycocotools]
        VAL --> DS[CocoDetectionDataset<br/>OpenCV Letterbox + 2x3 Affine]
    end

    subgraph Phase2["Phase 2: Custom Detector & Training"]
        DS -->|320x320 CHW Tensor + Targets| CNN[RobotArmDetector<br/>Custom 5-Stage ResNet + 10x10 Grid Head]
        CNN --> LOSS[DetectionLoss<br/>Weighted BCE + GIoU + CrossEntropy]
        LOSS -->|AdamW + CosineLR + EarlyStopping| LOGS[metrics_log.json + best.pt + TensorBoard]
    end

    subgraph Phase3["Phase 3: Agentic RAG Data Auditor"]
        VAL --> CHUNK[Semantic Chunker<br/>Overview / Category / Image / Epoch]
        LOGS --> CHUNK
        CHUNK -->|all-MiniLM-L6-v2| DB[(ChromaDB<br/>./chroma_db)]
        USER[User Query / --demo] --> AGENT[Groq / Gemini Agent Loop]
        DB -->|Top-k Chunks| AGENT
        AGENT <-->|Native Tool Calls| TOOLS[Exact Python Tools<br/>find_small_boxes, class_distribution,<br/>bbox_area_stats, get_training_summary]
    end
```

---

## Repository Structure

```text
augle-ai-assignment/
├── config.py                     # Centralized PipelineConfig dataclass, seed_everything(), get_device()
├── collect_and_annotate.py       # Phase 1A: Playwright scraper, Grounding DINO, COCO export & validator
├── dataset.py                    # Phase 1B: Custom CocoDetectionDataset + OpenCV letterbox/affine pipeline
├── train.py                      # Phase 2: Custom ResNet-YOLO CNN, GIoU loss, manual loop, TB/W&B
├── llm_auditor.py                # Phase 3: Semantic RAG (ChromaDB) + native tool-calling auditor
├── tests/
│   └── test_geometry.py          # Pytest verification of affine bbox corner transforms & clipping
├── data/
│   ├── raw/sources.csv           # Image provenance, URLs, licenses, dimensions, SHA-256 hashes
│   └── annotations/              # instances.json, train.json, val.json (strict COCO JSON)
├── outputs/
│   ├── label_samples/            # Grounding DINO visual label previews
│   ├── augmented_samples/        # 2x4 grid of OpenCV affine-augmented training samples
│   ├── screenshots/              # TensorBoard & RAG CLI verification captures
│   ├── metrics_log.json          # Per-epoch training/val loss, LR, mAP@0.5, overfit sanity check
│   └── demo_run.md               # Saved 4-query transcript from `llm_auditor.py --demo`
├── dashboard/                    # Interactive React + Vite + TypeScript MLOps analytics dashboard
├── requirements.txt              # Exact pinned package versions (Python 3.12.7)
└── .env.example                  # API key template for Groq / Gemini / W&B
```

---

## Setup Guide (Fresh Clone)

> Tested on **Python 3.12.7** (Windows x64). Python >= 3.10 is recommended.

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

# 2. Install exact pinned dependencies
pip install -r requirements.txt

# 3. Install Playwright headless Chromium browser
playwright install chromium

# 4. Configure API keys for Phase 3 (at least one free-tier key)
cp .env.example .env
# Edit .env and set GROQ_API_KEY=... (or GEMINI_API_KEY=...)
```

---

## Exact Run Commands

### Phase 1A — Scrape & Auto-Annotate
```bash
# Scrape >=150 high-res images (target 160), run Grounding DINO, split 80/20, and validate COCO JSON
python collect_and_annotate.py --target-images 160

# Optional flags:
# python collect_and_annotate.py --scrape-only
# python collect_and_annotate.py --skip-scrape
```

### Phase 1B — Verify OpenCV Bounding-Box Geometry Tests
```bash
python -m pytest -v tests/test_geometry.py
```

### Phase 2 — Train Custom CNN Detector & Launch TensorBoard
```bash
# Run 8-image overfit sanity check (150 steps) + 25-epoch full training
python train.py --epochs 25 --batch-size 8 --lr 0.001 --img-size 320 --seed 42

# Run only the 8-image overfit sanity check (~4 min on CPU)
python train.py --overfit-only --overfit-steps 150

# View loss curves, mAP@0.5, augmented samples, and val predictions in TensorBoard
tensorboard --logdir outputs/tb_logs
```

### Phase 3 — Agentic RAG Data Auditor
```bash
# Run 4-query automated audit demo and save outputs/demo_run.md
python llm_auditor.py --demo

# Single-shot natural-language audit query
python llm_auditor.py --query "Are there suspiciously small bounding boxes?"

# Interactive CLI session
python llm_auditor.py
```

### Code Quality Checks
```bash
python -m flake8 --max-line-length=100 config.py collect_and_annotate.py dataset.py train.py llm_auditor.py tests/test_geometry.py
```

### Interactive Analytics Dashboard (`dashboard/`)
> Requires **Node.js >= 20** (tested on Node v24.20.0 / npm 11.17.0).

```bash
cd dashboard
npm install

# Sync real data/ and outputs/ artifacts and start dev server (http://localhost:5173)
npm run dev

# Production type-check + build
npm run build
```

---

## Architecture & Engineering Justifications

### 1. Custom CNN Backbone & Grid Head (`train.py`)
- **Depth & Downsampling (`stride 32`)**: `CompactResNetBackbone` uses 5 residual stages with `stride=2` downsampling per stage (`320 -> 160 -> 80 -> 40 -> 20 -> 10`), producing a `10x10` spatial grid where each cell covers a `32x32` px receptive field. Five stages balance semantic abstraction (recognizing articulated robot limbs vs backgrounds) with CPU training feasibility.
- **Channel Progression (`32 -> 64 -> 128 -> 192 -> 256`)**: Kept compact (`4,365,096` trainable parameters) so one batch of 8 `320x320` images completes forward + backward in `~2.55s` on CPU without memory blowup.
- **Kernel Sizes (`3x3` spatial + `1x1` projections/head)**: Stacked `3x3` convolutions achieve larger effective receptive fields with fewer parameters than `5x5` or `7x7` kernels, while `1x1` convolutions handle residual channel/stride projections and head channel mixing (`256 -> 128 -> 8`).
- **Residual Skip Connections & `LeakyReLU(0.1)`**: Skip connections mitigate vanishing gradients when training from random Kaiming initialization on a small dataset. `LeakyReLU(0.1)` avoids dead ReLU units under sparse objectness gradients.
- **Loss Function (`DetectionLoss`)**:
  - **Objectness (`BCEWithLogitsLoss` with `pos_weight=4.0`)**: Only ~3% of `10x10` cells contain an object center; positive weighting prevents the model from collapsing to predicting all-zero objectness.
  - **Bounding Box (`GIoU Loss`)**: Unlike L1/Smooth-L1, Generalized IoU (`1 - GIoU`) is scale-invariant and provides non-zero gradients even when predicted and ground-truth boxes do not yet overlap. Box widths/heights use `sigmoid(tw/th)` in `(0, 1]` instead of `exp(tw/th)` to prevent exponential gradient spikes on small datasets.
  - **Classification (`CrossEntropyLoss`)**: Applied strictly at positive (`pos_mask`) cells so background cells never corrupt class boundaries.

### 2. OpenCV Preprocessing & Exact Box Geometry (`dataset.py`)
1. **Letterbox Resize (`320x320`)**: Preserves original aspect ratio by scaling with `s = min(320/W, 320/H)` and symmetric gray padding (`114`), mapping boxes via `x' = x*s + pad_x`, `y' = y*s + pad_y`.
2. **Unified `2x3` Affine Matrix**: `build_affine_matrix()` composes center-shift -> horizontal flip -> scale -> shear -> rotation -> translate-back into a **single** `2x3` matrix `M`.
3. **4-Corner Box Transform**: Passing `M` to `cv2.warpAffine` transforms image pixels, while `transform_bboxes_affine()` multiplies all **4 corners** `(x1,y1), (x2,y1), (x2,y2), (x1,y2)` of every box by `M`, takes the new tight axis-aligned enclosing `[min_x, min_y, max_x, max_y]`, clips to `[0, 320]`, and removes degenerate boxes (`width/height < 4px` or `clipped_area / unclipped_area < 0.25`). Transforming only 2 diagonal corners would under-estimate rotated boxes!

---

## Sample Visual Outputs

### Auto-Labeled Grounding DINO Previews (`outputs/label_samples/`)
![Label Sample 1](outputs/label_samples/sample_01_robot_0116.png)

### OpenCV Affine-Augmented Training Grid (`outputs/augmented_samples/augmented_grid.png`)
![Augmented Sample Grid](outputs/augmented_samples/augmented_grid.png)

### TensorBoard Training & Loss Curves
![TensorBoard Total Train and Val Loss](outputs/screenshots/tensorboard_total_loss.png)
![TensorBoard Box and Class Loss Parts](outputs/screenshots/tensorboard_loss_parts.png)

### Interactive Agentic RAG Auditor CLI (`llm_auditor.py`)
![Agentic RAG Auditor CLI Session](outputs/screenshots/auditor_cli.jpg)

---

## End-to-End Demo Run (Real Logged Outputs)

All metrics below come directly from actual executed runs in this repository.

### 1. Phase 1A Scraping, Grounding DINO & COCO Validation
- **Scraped & Verified Images**: `160` (`86` Wikimedia Commons, `74` Pexels; all `min(W, H) >= 800px`, SHA-256 deduplicated, logged in [sources.csv](data/raw/sources.csv))
- **Grounding DINO Auto-Annotations (`IDEA-Research/grounding-dino-tiny`)**: `545` boxes across `3` classes:
  - `robotic_arm`: `249` (`45.69%`)
  - `base_pedestal`: `214` (`39.27%`)
  - `gripper`: `82` (`15.05%`)
- **Train / Val Split (`80/20`, `seed=42`)**: `128` train images (`433` boxes) / `32` val images (`112` boxes)
- **COCO Validation Output**:
```text
[Validate] PASS instances.json: 160 images, 545 annotations, 3 categories.
[Validate] PASS train.json: 128 images, 433 annotations, 3 categories.
[Validate] PASS val.json: 32 images, 112 annotations, 3 categories.
```

### 2. Phase 1B Geometry Unit Tests (`pytest`)
```text
tests/test_geometry.py::test_identity_transform_preserves_boxes PASSED
tests/test_geometry.py::test_horizontal_flip_reflects_x_coordinates PASSED
tests/test_geometry.py::test_known_90deg_rotation_and_half_scale PASSED
tests/test_geometry.py::test_clipping_keeps_partially_visible_box_inside_bounds PASSED
tests/test_geometry.py::test_degenerate_and_mostly_clipped_boxes_are_dropped PASSED
tests/test_geometry.py::test_letterbox_landscape_and_portrait PASSED
6 passed
```

### 3. Phase 2 Overfit Sanity Check & Full Training (`cpu`)
**8-Image Overfit Sanity Check (`150` steps, `lr=3e-3`, no augmentation)**:
```text
[Sanity Check] Overfitting 8 images for 150 steps on cpu...
  Overfit step 001/150: total=10.9045 (obj=2.0517, box=1.0601, cls=3.5523)
  Overfit step 037/150: total=4.1222 (obj=0.1973, box=0.7683, cls=0.0835)
  Overfit step 075/150: total=2.2069 (obj=0.1341, box=0.4124, cls=0.0109)
  Overfit step 112/150: total=1.3902 (obj=0.1117, box=0.2529, cls=0.0141)
  Overfit step 150/150: total=1.2030 (obj=0.0684, box=0.2260, cls=0.0045)
```

**Full 25-Epoch Run (`RobotArmDetector`, `4,365,096` params, `batch_size=8`, `lr=1e-3`, `patience=8`)**:
```text
Epoch 01/25 | train_loss=7.8792 | val_loss=15.4887 | mAP@0.5=0.0085 | lr=0.000996 *
Epoch 05/25 | train_loss=4.9841 | val_loss=4.8897  | mAP@0.5=0.0359 | lr=0.000909 *
Epoch 10/25 | train_loss=4.2757 | val_loss=4.3493  | mAP@0.5=0.0545 | lr=0.000672 *
Epoch 15/25 | train_loss=3.8414 | val_loss=4.0203  | mAP@0.5=0.0725 | lr=0.000378 *
Epoch 16/25 | train_loss=3.8951 | val_loss=3.9741  | mAP@0.5=0.0605 | lr=0.000323 *
Epoch 20/25 | train_loss=3.6694 | val_loss=4.1211  | mAP@0.5=0.0544 | lr=0.000141
Epoch 24/25 | train_loss=3.6334 | val_loss=4.1648  | mAP@0.5=0.0531 | lr=0.000054
[EarlyStopping] Triggered at epoch 24 (best epoch=16, best val_loss=3.9741).
[Done] Training finished in 1460.19s. Best val_loss=3.9741 (ep 16), Best mAP@0.5=0.0725 (ep 15).
```
Full per-epoch history is stored in [outputs/metrics_log.json](outputs/metrics_log.json).

### 4. Phase 3 Agentic RAG Auditor (`python llm_auditor.py --demo`)
Indexed `189` semantic chunks (`1` dataset overview + `3` category summaries + `160` image records + `1` training summary + `24` epoch chunks) into `./chroma_db` using `all-MiniLM-L6-v2` and queried `groq (openai/gpt-oss-120b)`:
- **Query 1 (Small Boxes)**: Triggered `find_small_boxes(max_area_ratio=0.01, min_pixels=0)` -> found **13** boxes under 1% of image area (`0.0038` to `0.0097` ratio), e.g., `annotation_id=333` in `robot_0098.jpg` (`base_pedestal`).
- **Query 2 (Class Imbalance & Area Stats)**: Triggered `class_distribution()` + 3x `bbox_area_stats(category=...)` -> reported `robotic_arm: 249 (45.69%)`, `base_pedestal: 214 (39.27%)`, `gripper: 82 (15.05%)`, max-to-min imbalance ratio **`3.04`**, and median box areas (`899,076 px²` vs `443,104 px²` vs `262,773 px²`).
- **Query 3 (RAG-only Image Inspection)**: Triggered `0` tool calls -> retrieved `chunk_image_0117`, `chunk_image_0017`, `chunk_image_0160`, `chunk_image_0137` directly from ChromaDB and cited exact filenames, IDs, and resolutions.
- **Query 4 (Training Diagnostics)**: Triggered `get_training_summary()` -> accurately reported best mAP@0.5 `0.0725` (epoch 15), best val loss `3.9741` (epoch 16), final epoch 24 losses (`3.6334` train / `4.1648` val, gap `0.5314`), and `early_stopped: true`.

Sample logged console output from `python llm_auditor.py --demo`:
```text
[RAG] Indexed 189 semantic chunks into chroma_db.

QUERY: Are there suspiciously small bounding boxes in the dataset? Report how many and show examples with image filenames and annotation IDs.
PROVIDER: groq (openai/gpt-oss-120b)
- Retrieved sources:
  * [chunk_dataset_overview] (dist=0.4389) Dataset Overview: Industrial Robotic Arms COCO dataset containing 160 images (128 train, 32 val) and 545 total bounding-...
  * [chunk_category_2] (dist=0.5382) Category Summary [gripper] (category_id=2): 82 annotations (15.0% of dataset)...
- Tool calls executed:
  * find_small_boxes({'max_area_ratio': 0.01, 'min_pixels': 0}) -> 3784 chars
- Answer:
Yes. Using the find_small_boxes query with a maximum box-to-image-area ratio of 0.01, the dataset contains 13 annotations that meet this criterion (area-to-image ratios ranging from 0.0038 to 0.0097), e.g. annotation 333 (robot_0098.jpg, base_pedestal), annotation 14 (robot_0004.jpg, base_pedestal), annotation 442 (robot_0130.jpg, robotic_arm).
```

Full 4-query transcript (including retrieved chunks, tool call JSON outputs, and final answers): [outputs/demo_run.md](outputs/demo_run.md).

---

## Limitations & Honest Notes

1. **Modest Validation `mAP@0.5` (`0.0725`)**: Training a 4.36M-parameter object detector completely **from scratch** (without ImageNet/COCO pretraining) on only **128 training images** is severely data-limited. While train loss dropped steadily (`7.88 -> 3.63`) and the 8-image overfit check dropped `10.90 -> 1.20` (proving the architecture and GIoU loss work), 128 images are too few for high-precision generalization across diverse factory lighting and viewpoints.
2. **Zero-Shot Auto-Label Noise**: Grounding DINO (`box_threshold=0.25`) occasionally mislabels background factory fixtures (e.g., car chassis or control cabinets in `sample_01_robot_0116.png`) as `base_pedestal`, or detects overlapping `robotic_arm` + `gripper` regions. A human-in-the-loop review pass or higher confidence threshold + SAM mask refinement would improve label precision.
3. **Class Imbalance (`3.04x`)**: `gripper` has only `82` instances (`15.05%`) vs `249` `robotic_arm` instances (`45.69%`), and grippers are physically smaller, making them harder for a single-scale `10x10` stride-32 grid head to localize.
4. **Single-Scale Grid Collision**: A `10x10` grid assigns at most one GT box per `32x32` px cell; when a small `gripper` center falls in the same cell as a `robotic_arm` center, the larger box overwrites it in `assign_targets()`. Adding multi-scale FPN heads (stride 8, 16, 32) is the natural next upgrade.
