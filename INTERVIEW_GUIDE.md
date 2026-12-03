# Interview Defense & Technical Deep-Dive Guide

Prepared for presenting and defending the **Augle AI Intern Assignment** ("Automated Curation, Vision Training & LLM Data Auditing" for **industrial robotic arms**).

---

## 1. Key Numbers Cheat-Sheet (Real Observed Runs)

| Metric / Fact | Exact Value from Our Run |
|---|---|
| Target domain & classes | Industrial robotic arms: `robotic_arm` (1), `gripper` (2), `base_pedestal` (3) |
| Scraped high-res images (`min >= 800px`) | **160** (`86` Wikimedia Commons + `74` Pexels) |
| Image resolution range | Width `900–5925 px`, Height `808–6000 px` |
| Auto-labeler model | `IDEA-Research/grounding-dino-tiny` (`box_thresh=0.25`, `text_thresh=0.22`, NMS `0.50`) |
| Total validated COCO annotations | **545** (`3.41` boxes/image, `0` empty images) |
| Class counts & imbalance | `robotic_arm`: **249** (`45.69%`), `base_pedestal`: **214** (`39.27%`), `gripper`: **82** (`15.05%`) — **3.04x** max-to-min imbalance |
| Suspiciously small boxes (`area_ratio <= 0.01`) | **13** boxes (`0.0038` to `0.0097` of image area) |
| Train / Val split (`seed=42`, `80/20`) | **128** train images (`433` boxes) / **32** val images (`112` boxes) |
| Model input & grid size | `320 x 320` RGB -> stride `32` -> `10 x 10` grid (`8` channels/cell = `1 + 4 + 3`) |
| Custom CNN parameter count | **4,365,096** trainable parameters (zero pretrained weights) |
| CPU batch speed | `~2.55 s` per 8-image batch (forward + backward) |
| 8-image overfit sanity check (150 steps) | Total loss `10.9045 -> 1.2030` (`obj`: `2.0517 -> 0.0684`, `box`: `1.0601 -> 0.2260`, `cls`: `3.5523 -> 0.0045`) |
| Full training run (25 max epochs, CPU) | Stopped at **epoch 24** via `EarlyStopping(patience=8)` in **1460.19 s** (`~24.3 min`) |
| Best validation loss / epoch | **3.9741** at **epoch 16** (train loss `3.8951`, gap `0.0790`) |
| Best validation `mAP@0.5` / epoch | **0.0725** at **epoch 15** |
| Final epoch (24) metrics | `train_loss=3.6334`, `val_loss=4.1648`, `mAP@0.5=0.0531`, gap `0.5314` |
| RAG vector store & chunk count | **189** semantic chunks in `./chroma_db` (`all-MiniLM-L6-v2` embeddings) |
| Agentic LLM provider & model | Groq free tier (`openai/gpt-oss-120b`), 4 custom Python tools, `top_k=6` |
| Geometry unit tests | **6 / 6** passing (`tests/test_geometry.py`), `flake8` **0** errors |

---

## 2. Phase-by-Phase & File-by-File Breakdown

### `config.py` — Shared Configuration, Device & Reproducibility
- **WHAT**: Defines `PipelineConfig` (dataclass), `CategorySpec`, `seed_everything(seed)`, and `get_device()`.
- **HOW**: Stores every threshold, path, class name, augmentation bound, loss weight, and RAG setting in one place. `get_device()` checks `cuda -> mps -> cpu`. `seed_everything(42)` seeds Python `random`, `PYTHONHASHSEED`, `numpy`, and `torch`.
- **WHY**: Eliminates magic numbers across 4 scripts and guarantees identical train/val splits and deterministic runs. *Rejected*: YAML configs + Hydra (overkill and harder to trace quickly in an interview).

### `collect_and_annotate.py` — Phase 1A: Scraper, Zero-Shot Labeler & Validator
- **WHAT**: Scrapes `>=150` high-res images of industrial robotic arms, auto-labels them with Grounding DINO, exports strict COCO JSON (`instances.json`, `train.json`, `val.json`), validates everything, and saves 8 preview PNGs.
- **HOW** (data flow example):
  1. `RobotsGuard` fetches and parses `robots.txt` per domain using our custom `User-Agent` before visiting any URL.
  2. `scrape_images()` launches headless Chromium via Playwright sync API, collects `/wiki/File:...` links from Wikimedia Commons `Category:` pages (and Pexels search fallback), extracts full-res URL + license + attribution, verifies `PIL.Image.verify()` + `cv2.imdecode()`, checks `min(W, H) >= 800`, deduplicates via SHA-256 hash, saves `data/raw/robot_0001.jpg`, and checkpoints `data/raw/sources.csv` every 5 images.
  3. `annotate_with_grounding_dino()` runs `IDEA-Research/grounding-dino-tiny` on each image with text prompts `["industrial robotic arm", "robotic gripper", "robot base pedestal"]`, clamps boxes to image bounds, drops tiny (`<16 px` or `<0.2%` area) and full-image (`>95%` area) boxes, applies per-class NMS (`IoU=0.50`), and formats COCO `[x, y, w, h]`.
  4. `split_coco_train_val()` shuffles image IDs with `seed=42` (`128` train / `32` val).
  5. `validate_coco()` checks `jsonschema`, unique IDs, `image_id`/`category_id` foreign keys, positive `w, h`, bounds inside `(width, height)`, `area == w * h`, and `pycocotools.coco.COCO()` loading — aborting on any failure.
- **WHY**: Grounding DINO gives zero-shot multi-class bounding boxes without manual annotation; strict `validate_coco()` acts as a data contract before training. *Rejected*: Scraping Google Images (fragile DOM, unclear licensing) or training without `validate_coco()` (silent coordinate bugs corrupt training).

### `dataset.py` & `tests/test_geometry.py` — Phase 1B: Custom Dataset & OpenCV Geometry
- **WHAT**: Implements `CocoDetectionDataset` from scratch (`torch.utils.data.Dataset`), `letterbox_image()`, `build_affine_matrix()`, `transform_bboxes_affine()`, photometric jitter, normalization, and `detection_collate_fn()`.
- **HOW** (concrete example for a `1600x1200` image with box `[200, 100, 600, 500]`):
  1. `letterbox_image(..., 320)`: `scale = min(320/1600, 320/1200) = 0.2`. Image resizes to `320x240`, padded top/bottom by `pad_top = 40` gray (`114`). Box becomes `[40, 60, 120, 140]`.
  2. `build_affine_matrix(...)`: Composes center-shift -> hflip -> scale -> shear -> rotation -> translate-back into ONE `2x3` matrix `M`.
  3. `cv2.warpAffine` warps image pixels with `M`. `transform_bboxes_affine` transforms all 4 corners `(40,60), (120,60), (120,140), (40,140)` with `M`, takes `[min_x, min_y, max_x, max_y]`, clips to `[0, 320]`, and drops any box with `<4px` side or `<25%` visible area.
  4. `normalize_to_tensor()` scales `/255.0`, subtracts ImageNet mean, divides by std, and transposes `HWC -> CHW`.
- **WHY**: Writing the unified `2x3` matrix guarantees pixels and boxes share identical coordinates, eliminating sign/origin bugs. *Rejected*: `torchvision.datasets.CocoDetection` (forbidden by spec) and Albumentations (hides the geometry math we are being evaluated on).

### `train.py` — Phase 2: Custom ResNet-YOLO CNN, Custom Loss & Manual Training Loop
- **WHAT**: Defines `RobotArmDetector`, `assign_targets()`, `compute_giou()`, `DetectionLoss`, `EarlyStopping`, `evaluate_val()` (`COCOeval` mAP@0.5), TensorBoard/W&B hooks, and `--overfit-only`.
- **HOW**:
  - `CompactResNetBackbone`: 5 stages of `ConvBNLeaky` (`3x3`) + `ResidualBlock` (`3x3` + `1x1` strided skip projection) downsampling `320x320 -> 10x10x256` (`stride=32`).
  - `GridDetectionHead`: `1x1` channel mix (`256 -> 128`) -> `3x3` refine -> `1x1` head (`128 -> 8`: `obj, tx, ty, tw, th, cls0, cls1, cls2`).
  - `assign_targets()` maps each GT box center `(cx, cy)` to grid cell `(gy, gx)`.
  - `train_pipeline()` runs manual loop: `model.train()`, `optimizer.zero_grad()`, `preds = model(images)`, `loss.backward()`, `clip_grad_norm_(5.0)`, `optimizer.step()`, `CosineAnnealingLR`, `val` evaluation with `torch.no_grad()`, `EarlyStopping`, and TensorBoard scalar + image logging.
- **WHY**: Compact custom ResNet + anchor-free YOLO grid head is easy to explain, has zero black-box wrappers, and trains on CPU. *Rejected*: Multi-anchor Faster R-CNN / FPN (complex ROIAlign + RPN plumbing, too slow on CPU) or `exp(tw/th)` box sizes (unstable gradients on small datasets).

### `llm_auditor.py` — Phase 3: Semantic RAG + Tool-Calling Agent
- **WHAT**: Chunks COCO JSON + `metrics_log.json`, embeds into `./chroma_db`, and answers dataset/training audit queries using RAG retrieval + native Python tool calling.
- **HOW**:
  1. `build_semantic_chunks()` creates **189** meaningful chunks (`1` overview, `3` categories, `160` images, `1` training summary, `24` epochs) — NOT arbitrary 500-char text splits.
  2. `AuditorVectorStore` embeds with `all-MiniLM-L6-v2` and rebuilds ChromaDB idempotently.
  3. `run_query()` retrieves `top_k=6` chunks, passes them + `TOOL_SCHEMAS` to Groq (`openai/gpt-oss-120b`, or Gemini fallback), loops up to `max_agent_iterations=6` executing `find_small_boxes`, `class_distribution`, `bbox_area_stats`, or `get_training_summary` via `DatasetAuditTools`, and returns grounded answers citing sources.
- **WHY**: Semantic chunking preserves per-image & per-epoch boundaries; tool calling guarantees exact arithmetic on JSON instead of LLM hallucinations.

---

## 3. The Math in Plain Words

1. **Why Transform All 4 Box Corners?**
   Suppose a tall thin box `[x1, y1, x2, y2]` rotates by `45°`. If you only transform top-left `(x1, y1)` and bottom-right `(x2, y2)`, those two points rotate closer together horizontally or vertically, shrinking or inverting the box! Transforming all **4** corners `(x1,y1), (x2,y1), (x2,y2), (x1,y2)` via `p' = M * [x, y, 1]^T` and taking `[min x', min y', max x', max y']` always gives the exact tight axis-aligned bounding box around the rotated rectangle.
2. **How Homogeneous Affine Composition Works:**
   In 2D, translation isn't a linear `2x2` matrix multiply — it's an addition. Adding a 3rd coordinate `1` (`[x, y, 1]^T`) turns translation, rotation, scale, shear, and flip all into `3x3` matrix multiplications so `M = T_back @ R @ Sh @ S @ F @ T_origin`. Dropping the bottom row `[0, 0, 1]` gives the exact `2x3` matrix `cv2.warpAffine` expects.
3. **IoU vs. GIoU (Generalized IoU):**
   - `IoU = Intersection / Union`. Problem: when two boxes don't overlap, `Intersection = 0` so `IoU = 0` everywhere — zero gradient!
   - `GIoU = IoU - (EnclosingArea - Union) / EnclosingArea`. Even when boxes don't overlap, shrinking the smallest enclosing box `EnclosingArea` gives a smooth gradient pulling the predicted box toward the ground truth! Loss = `1 - GIoU`.
4. **Total Detection Loss:**
   `L = 1.0 * BCE_obj(pos_weight=4.0) + 5.0 * (1 - GIoU) + 1.0 * CE_cls`
   `pos_weight=4.0` counteracts the ~97% background grid cells; `lambda_box=5.0` balances box regression magnitude with objectness and classification.
5. **mAP@0.5:**
   For each class, sort all predicted boxes across validation images by confidence, mark each as TP (`IoU >= 0.5` with an unmatched GT box) or FP, trace the Precision-Recall curve, compute area under the interpolated PR curve (AP), and average AP across the 3 classes.
6. **Cosine Annealing LR & Early Stopping:**
   Cosine LR smoothly decays learning rate from `lr_max = 1e-3` down to `5e-5` following `0.5 * (1 + cos(pi * t / T))`, letting early epochs explore broadly and late epochs settle into minima. Early stopping tracks `val_loss`: after `8` epochs without `>1e-4` improvement (epoch 16 -> 24), it halts and restores epoch 16's weights.
7. **RAG Retrieval & Tool Calling:**
   Queries and semantic chunks are embedded into 384-D unit-normalized vectors by `all-MiniLM-L6-v2`. ChromaDB returns the top-6 chunks with smallest cosine distance (`1 - dot(q, doc)`). When exact counts/averages/ratios are needed, the LLM emits structured JSON tool arguments, Python computes exact numbers on `instances.json` / `metrics_log.json`, and the LLM synthesizes the verified result.

---

## 4. Real Problems We Hit & How We Fixed Them

1. **Wikimedia `robots.txt` returned False with default Python UA**: `urllib.robotparser.RobotFileParser.read()` sends `Python-urllib/3.12`, which Wikimedia rejects with `403`, causing `RobotFileParser` to treat the entire site as disallowed. **Fix**: Fetched `robots.txt` with our descriptive `User-Agent` header via `urllib.request.Request` and parsed lines directly (`Category:` and `File:` are `True`; `/w/index.php?search=` is `False` and respected).
2. **Wikimedia Thumbnail `429` Rate Limits**: Requesting `/thumb/` `1280px` links triggered Wikimedia's dynamic image-scaler throttling (`429`, 16s stalls). **Fix**: Used static edge-cached `.fullImageLink a` URLs with a policy-compliant UA containing the GitHub URL + `1.5s` delay -> `6/6` HTTP 200s immediately.
3. **Pexels Rapid Search Anti-Bot Gate**: Rapid multi-query requests on Pexels returned Cloudflare `"Just a moment..."` pages. **Fix**: Never bypassed the challenge; skipped any page with `"just a moment"` in title, added 3.5s delays, and got the remaining images cleanly from Wikimedia Commons (`86` Wikimedia + `74` Pexels = `160`).
4. **Grounding DINO CPU Bottleneck (`22s/img` -> `7.5s/img`)**: Default `AutoProcessor` resized images to `800x1333`, taking `22s/img` (~60 min for 160 images). **Fix**: Set `processor.image_processor.size = {"shortest_edge": 480, "longest_edge": 640}` on CPU, cutting auto-labeling time by ~3x to `20m11s`.
5. **8-Image Overfit Check Plateaued at 60 Steps**: At `1 batch/epoch` for 60 epochs (`lr=2e-3`), loss plateaued at `4.3385` and re-decoded JPEGs 60 times. **Fix**: Cached the fixed 8-image tensor batch in RAM and ran `150` steps at `lr=3e-3`, dropping total loss `10.9045 -> 1.2030` (`obj=0.0684`, `cls=0.0045`).
6. **Deprecated Groq Model ID (`llama-3.3-70b-versatile`)**: Groq returned `404 model_not_found`. **Fix**: Listed active models via `client.models.list()`, verified tool calling on `openai/gpt-oss-120b`, and updated `config.py` + `.env.example`.
7. **Windows `pytest` vs `python -m pytest` PATH Collision**: Calling bare `pytest` invoked an Anaconda `pytest.exe` missing project dependencies and `.` on `sys.path`. **Fix**: Documented and used `python -m pytest` consistently.

---

## 5. 25 Likely Interview Questions & Crisp Answers

1. **Why not use a pretrained ResNet-50 or YOLOv8?**
   The goal was demonstrating mastery of convolutions, skip connections, gradient flow, and detection heads from scratch. A 4.36M-param custom ResNet-YOLO trains on CPU in ~24 minutes and exposes every tensor shape and loss term transparently.
2. **Why did your model only get `0.0725` mAP@0.5? Does that mean it's broken?**
   No — the 8-image overfit check dropped loss from `10.90 -> 1.20` (`cls -> 0.0045`, `obj -> 0.0684`), proving gradients and GIoU work. Low val mAP is expected when training a randomly initialized detector from scratch on only 128 images with noisy zero-shot labels.
3. **Why did you transform all 4 bbox corners instead of 2?**
   Under rotation or shear, the axis-aligned min/max of a rotated rectangle is determined by all 4 corners; transforming only top-left and bottom-right misses the other two extremes and shrinks or flips the box.
4. **Why compose all affine transforms into one `2x3` matrix?**
   Applying rotation, scale, shear, and flip sequentially introduces repeated pixel interpolation blur and risks coordinate drift between image and boxes. A single `M = T_back @ R @ Sh @ S @ F @ T_origin` applies one `cv2.warpAffine` call and identical math to the 4 box corners.
5. **What happens when an augmented box gets pushed partially off-screen?**
   We clip its post-transform AABB to `[0, 320]`, compute `visibility = clipped_area / unclipped_area`, and drop it if `visibility < 0.25` or `width/height < 4px` so we don't train the detector on invisible background patches.
6. **Why letterbox resize instead of squashing to `320x320`?**
   Squashing distorts aspect ratios (turning vertical robotic arms into squat blobs). Letterboxing preserves geometry and is easily invertible via `(x - pad_x) / scale` for `COCOeval`.
7. **Why use `GIoU` loss instead of `Smooth L1`?**
   `Smooth L1` treats `(x1, y1, x2, y2)` independently and isn't scale-invariant. `GIoU` directly optimizes overlap ratio and still gives a useful gradient toward the target box even when IoU is zero.
8. **Why `sigmoid(tw/th)` instead of `exp(tw/th)` for box size?**
   `exp()` can explode early in training from random weights on CPU; `sigmoid()` bounds normalized width/height smoothly in `(0, 1]`, keeping GIoU gradients bounded.
9. **Why `pos_weight=4.0` in objectness BCE loss?**
   In a `10x10` grid (`100` cells) with ~3.4 boxes per image, ~96.6% of cells are negative. Without positive weighting, predicting all zeros yields low BCE loss and kills recall.
10. **What is the biggest architectural limitation of your single-scale `10x10` head?**
    Cell collisions: if two GT centers fall inside the same `32x32` px cell (e.g., a gripper at the tip of an arm), `assign_targets()` keeps only the larger box, hurting `gripper` recall.
11. **How does `ResidualBlock` handle downsampling?**
    The first `3x3` conv uses `stride=2`, while the skip branch uses a `1x1` conv with `stride=2` + BatchNorm to match spatial dimensions and channel depth before element-wise addition.
12. **Why `LeakyReLU(0.1)` instead of standard `ReLU`?**
    Prevents dying neurons when negative gradients flow back from sparse objectness or unaligned box predictions early in training.
13. **Why `AdamW` + `CosineAnnealingLR` + gradient clipping?**
    `AdamW` decouples weight decay from adaptive gradients; `CosineAnnealingLR` anneals smoothly without step-drop shocks; `clip_grad_norm_(5.0)` stops occasional noisy-box gradient spikes.
14. **How do you prevent data leakage between train and val?**
    `split_coco_train_val()` splits strictly by `image_id` (not by annotation) with a fixed seed (`42`), and `val_ds` runs with `augment=False`.
15. **Why `validate_coco()` before Phase 2?**
    Catches silent bugs like `x + w > width`, `w <= 0`, `area != w * h`, or orphan `category_id`s before wasting 25 minutes training on corrupted targets.
16. **How did you evaluate `mAP@0.5` accurately?**
    Predictions are mapped back from letterbox `320x320` to original image pixel dimensions via `(box - pad) / scale`, formatted in COCO `[x, y, w, h]`, and scored with official `pycocotools.cocoeval.COCOeval` at `iouThrs = [0.5]`.
17. **Why semantic chunking instead of fixed 500-character splitting in Phase 3?**
    Fixed character splits cut JSON records mid-box and destroy metadata filtering. Semantic chunks keep each image, category, and training epoch intact as a self-contained factual unit.
18. **Why give the LLM Python tools instead of putting all 545 annotations in the prompt?**
    545 raw JSON objects overflow/dilute attention and LLMs notoriously hallucinate arithmetic (medians, ratios, counts). Tools execute exact Python math on `instances.json` and `metrics_log.json`.
19. **How does your agent loop prevent infinite tool calls?**
    `max_agent_iterations=6` caps round trips, and `DatasetAuditTools.dispatch()` wraps tool calls in `try/except`, returning structured JSON errors the LLM can recover from.
20. **How did you ensure ChromaDB ingestion is idempotent?**
    `rebuild_index()` deletes/recreates the collection and uses deterministic IDs (`chunk_image_0001`, `chunk_epoch_001`) so re-runs never duplicate vectors.
21. **How does your dataset show real-world class imbalance?**
    `robotic_arm` has `249` boxes (`45.69%`) while `gripper` has only `82` (`15.05%`) — a `3.04x` imbalance, plus grippers have ~2x smaller median area (`443k` vs `899k px²`).
22. **How did you handle `robots.txt` and ethical scraping?**
    `RobotsGuard` parses `robots.txt` with our Bot UA (skipping disallowed `/w/index.php?search=` on Wikimedia and skipping Flickr entirely), avoids anti-bot CAPTCHA gates, enforces polite delays, and logs license/attribution in `sources.csv`.
23. **How do you guarantee reproducibility?**
    `seed_everything(42)` locks Python, NumPy, and PyTorch RNGs, `requirements.txt` pins exact `==` versions, and `train.json`/`val.json` are persisted on disk.
24. **What would you improve with more time and a GPU?**
    (1) Clean/filter Grounding DINO labels with SAM masks + human review, (2) add a multi-scale FPN (`stride 8, 16, 32`) head to fix `10x10` cell collisions on small grippers, (3) apply focal loss + class-balanced sampling for the `3.04x` imbalance, and (4) scale to 2,000+ images on GPU.
25. **How did you verify your OpenCV box math actually works?**
    Six unit tests in `tests/test_geometry.py` assert analytical exactness on identity, horizontal flip, `90°` rotation + `0.5x` scale, boundary clipping, degenerate-box dropping, and letterboxing — plus visual inspection of `outputs/augmented_samples/augmented_grid.png`.

---

## 6. Spoken Walkthrough Scripts

### 2-Minute Elevator Pitch
> "I built an end-to-end vision and agentic-RAG pipeline for detecting industrial robotic arms and their parts—`robotic_arm`, `gripper`, and `base_pedestal`—designed to run reproducibly on CPU.
>
> In **Phase 1**, I used Playwright headless Chromium, respecting `robots.txt` and logging licenses, to scrape 160 high-res images (`>=800px` short side) from Wikimedia Commons and Pexels. I auto-annotated them zero-shot with Grounding DINO, applied per-class NMS, exported strict COCO JSON with an 80/20 split (`545` boxes), and enforced a `validate_coco()` gate with `jsonschema` and `pycocotools`. Then I wrote a custom PyTorch `Dataset` from scratch using OpenCV letterbox resizing and a single unified `2x3` affine matrix that transforms all four corners of every bounding box, verified by 6 `pytest` geometry tests.
>
> In **Phase 2**, I built a 4.36M-parameter ResNet-style backbone and single-scale `10x10` grid detection head from scratch—no pretrained weights—with a custom loss combining positive-weighted BCE objectness, GIoU regression, and cross-entropy classification. I verified learning with an 8-image overfit sanity check (loss dropped from `10.90` to `1.20`), then trained with `AdamW`, cosine annealing, early stopping, TensorBoard image logging, and `pycocotools` `mAP@0.5`.
>
> In **Phase 3**, I built an agentic RAG auditor that chunks the COCO JSON and training metrics into 189 semantic documents in ChromaDB using `all-MiniLM-L6-v2`, paired with Groq tool calling (`openai/gpt-oss-120b`) backed by four exact Python tools so the LLM never guesses math. It accurately detects our 13 tiny boxes, 3.04x class imbalance, and epoch-24 early stopping."

### 5-Minute Technical Walkthrough
> "Let's walk through the data flow across the four core files.
>
> Everything shares `config.py`, which centralizes hyperparameters in a `PipelineConfig` dataclass, auto-detects `cuda/mps/cpu` via `get_device()`, and fixes Python, NumPy, and PyTorch seeds.
>
> **Phase 1A (`collect_and_annotate.py`)**: Our Playwright scraper checks `robots.txt` per domain, navigates Wikimedia Commons category pages and Pexels, verifies every download with both PIL `verify()` and OpenCV `imdecode()`, enforces `>=800px` on the short side, and deduplicates by SHA-256 hash. One real hurdle was Wikimedia's dynamic `/thumb/` scaler returning HTTP 429s—switching to static `.fullImageLink` originals with a contact-URL User-Agent fixed it cleanly. Next, `IDEA-Research/grounding-dino-tiny` generates zero-shot boxes. I tuned CPU input resolution to `480x640` to cut inference from `22s` to `7.5s/image`, applied per-class NMS, and ran `validate_coco()` on `instances.json`, `train.json`, and `val.json`. That gave 160 images and 545 boxes (`249` arms, `214` pedestals, `82` grippers).
>
> **Phase 1B (`dataset.py`)**: Rather than using `torchvision`'s COCO wrapper, `CocoDetectionDataset` indexes the JSON itself, reads BGR->RGB with OpenCV, and applies a two-stage geometric transform: first an aspect-preserving `320x320` letterbox resize, then a composed `2x3` affine matrix combining flip, scale, shear, rotation, and translation. Crucially, `transform_bboxes_affine()` projects all 4 box corners through that exact `2x3` matrix before taking the tight axis-aligned bounding box, clipping to `[0, 320]`, and dropping boxes that lose >75% visibility. Six `pytest` cases and our visual `augmented_grid.png` confirm pixel-box alignment.
>
> **Phase 2 (`train.py`)**: `RobotArmDetector` stacks 5 residual stages (`32->64->128->192->256` channels, stride 32) down to a `10x10` grid. Each cell predicts objectness, `(tx, ty, tw, th)` via sigmoid offsets (preventing `exp()` blowups), and 3 class logits. Our custom `DetectionLoss` assigns each GT center to its cell and sums weighted BCE (`pos_weight=4.0`), `5 * (1 - GIoU)`, and cross-entropy. First, an 8-image overfit check over 150 steps drove loss from `10.90` down to `1.20` (`cls=0.0045`), proving gradient flow. On the full 128-train/32-val split on CPU, `EarlyStopping(patience=8)` stopped at epoch 24 with best `val_loss=3.9741` (epoch 16) and best `mAP@0.5=0.0725` (epoch 15). That low mAP is expected and honest—128 images trained from scratch with noisy zero-shot labels and a single-scale `10x10` grid (which collides when grippers overlap arms) is a tough regime.
>
> **Phase 3 (`llm_auditor.py`)**: To audit dataset health and training behavior without LLM hallucinations, I chunked the data semantically—1 overview, 3 categories, 160 image records, 1 training summary, and 24 epoch chunks—into persistent ChromaDB with `all-MiniLM-L6-v2`. At query time, top-6 chunks provide context while Groq's `openai/gpt-oss-120b` calls four exact Python tools (`find_small_boxes`, `class_distribution`, `bbox_area_stats`, `get_training_summary`). For example, it found 13 boxes under 1% image area, quantified the `3.04x` `robotic_arm`-to-`gripper` imbalance, answered an image-record query purely from RAG chunks, and diagnosed the `0.5314` overfitting gap."
