export interface CvNodeSpec {
  id: string;
  label: string;
  subtitle: string;
  tag: string;
  accent: 'blue' | 'violet' | 'green' | 'amber';
  what: string;
  why: string;
  input: string;
  output: string;
  codeFile: string;
}

export const CV_PIPELINE_NODES: CvNodeSpec[] = [
  {
    id: 'playwright',
    label: 'Playwright Scraper',
    subtitle: 'Headless Chromium + robots.txt',
    tag: 'Phase 1A',
    accent: 'blue',
    what: 'Uses Playwright sync API (headless Chromium) to browse Wikimedia Commons categories and Pexels search pages, checking robots.txt via RobotsGuard before each fetch.',
    why: 'Modern stock/media galleries render lazily with JS; headless Chromium captures real high-res URLs while enforcing >=800px short-side resolution, PIL/OpenCV verification, and SHA-256 deduplication.',
    input: 'Category & search URLs + AugleAIAssignmentBot/1.0 User-Agent + min_short_side=800px',
    output: '160 verified high-res JPEGs in data/raw/ (86 Wikimedia, 74 Pexels) + data/raw/sources.csv',
    codeFile: 'collect_and_annotate.py -> scrape_images()',
  },
  {
    id: 'gdino',
    label: 'Grounding DINO Tiny',
    subtitle: 'Zero-shot open-vocab detection',
    tag: 'HF Model',
    accent: 'violet',
    what: 'Runs IDEA-Research/grounding-dino-tiny via HuggingFace transformers using text prompts for industrial robotic arm, robotic gripper, and robot base pedestal.',
    why: 'Eliminates manual bounding-box labeling for 160 images while supporting multi-class part detection. Resized to 480x640 on CPU (~7.5s/img vs ~22s/img at 800x1333).',
    input: '160 RGB images + prompts ["industrial robotic arm", "robotic gripper", "robot base pedestal"]',
    output: 'Raw candidate [x1, y1, x2, y2] boxes, text labels, and confidence scores (box_thresh=0.25, text_thresh=0.22)',
    codeFile: 'collect_and_annotate.py -> annotate_with_grounding_dino()',
  },
  {
    id: 'nms',
    label: 'Non-Maximum Suppression',
    subtitle: 'Per-class NMS + area filters',
    tag: 'IoU 0.50',
    accent: 'blue',
    what: 'Applies per-class torchvision.ops.nms (IoU threshold 0.50) and removes boxes smaller than 16px side, <0.2% image area, or >95% full-image degenerate boxes.',
    why: 'Grounding DINO frequently emits overlapping duplicate boxes on articulated robot joints and occasional whole-image background detections.',
    input: 'Unfiltered class-mapped boxes and confidence scores per image',
    output: '545 deduplicated, boundary-clamped bounding boxes across 3 classes',
    codeFile: 'collect_and_annotate.py -> annotate_with_grounding_dino()',
  },
  {
    id: 'coco',
    label: 'COCO JSON',
    subtitle: 'Strict schema + 80/20 split',
    tag: 'v1.0',
    accent: 'green',
    what: 'Serializes images, categories, licenses, info, and annotations ([x, y, w, h] pixels, area, iscrowd=0) into instances.json and a seeded (seed=42) 80/20 split.',
    why: 'Industry-standard object detection format compatible with pycocotools COCOeval and Phase 3 semantic RAG chunking.',
    input: '160 image records + 545 filtered annotations',
    output: 'data/annotations/instances.json (160), train.json (128 / 433 boxes), val.json (32 / 112 boxes)',
    codeFile: 'collect_and_annotate.py -> split_coco_train_val()',
  },
  {
    id: 'validate',
    label: 'Dataset Validation',
    subtitle: 'jsonschema + pycocotools gate',
    tag: 'Gate',
    accent: 'green',
    what: 'Runs validate_coco() across instances.json, train.json, and val.json: checks required keys, unique IDs, foreign keys, positive w/h, image bounds, area == w*h, and pycocotools load.',
    why: 'Acts as a strict data contract that aborts before training if any coordinate overflow or orphan ID exists.',
    input: 'COCO JSON files + data/raw/ image directory',
    output: 'PASS verification on all 3 JSON files + 8 annotated preview PNGs in outputs/label_samples/',
    codeFile: 'collect_and_annotate.py -> validate_coco()',
  },
  {
    id: 'opencv',
    label: 'OpenCV Preprocessing',
    subtitle: 'Letterbox + 2x3 affine + 4-corner',
    tag: '320x320',
    accent: 'amber',
    what: 'Applies aspect-preserving 320x320 letterbox resize (pad=114), unified 2x3 affine matrix (flip, scale, shear, rotation, translation), 4-corner bbox transform, clipping, and ImageNet normalization.',
    why: 'Preserves robotic arm aspect ratio without distortion and guarantees exact pixel-to-box alignment using a single warpAffine matrix.',
    input: 'Raw BGR image (cv2.imread) + COCO [x, y, w, h] boxes',
    output: 'Normalized CHW float32 tensor (3x320x320) + surviving [x1, y1, x2, y2] targets',
    codeFile: 'dataset.py -> CocoDetectionDataset.__getitem__()',
  },
  {
    id: 'dataloader',
    label: 'PyTorch DataLoader',
    subtitle: 'Custom Dataset + collate_fn',
    tag: 'Batch 8',
    accent: 'blue',
    what: 'From-scratch CocoDetectionDataset (no torchvision.datasets) paired with detection_collate_fn that stacks images into (B, 3, 320, 320) and keeps variable-length target dicts in a list.',
    why: 'Different images have different numbers of bounding boxes (1 to 10+); a custom collate_fn avoids tensor-stacking shape errors.',
    input: 'train.json / val.json + data/raw/ images',
    output: 'Batches (images: FloatTensor[B,3,320,320], targets: List[Dict]) ready for RobotArmDetector',
    codeFile: 'dataset.py -> detection_collate_fn()',
  },
];

export const GEOMETRY_TESTS = [
  {
    name: 'test_identity_transform_preserves_boxes',
    status: 'PASSED',
    verifies: 'Identity 2x3 affine matrix leaves all bounding boxes and class labels unchanged within 1e-4 px.',
  },
  {
    name: 'test_horizontal_flip_reflects_x_coordinates',
    status: 'PASSED',
    verifies: 'Horizontal flip reflects [x1, x2] to [W - x2, W - x1] while keeping [y1, y2] identical.',
  },
  {
    name: 'test_known_90deg_rotation_and_half_scale',
    status: 'PASSED',
    verifies: 'Analytical 90-degree rotation + 0.5x scaling around center (100,100) matches exact expected corners.',
  },
  {
    name: 'test_clipping_keeps_partially_visible_box_inside_bounds',
    status: 'PASSED',
    verifies: 'Box shifted +40px past right boundary clips cleanly to x2=320 when ~57% remains visible (>= 25%).',
  },
  {
    name: 'test_degenerate_and_mostly_clipped_boxes_are_dropped',
    status: 'PASSED',
    verifies: 'Drops boxes with <25% visibility, width/height < 4px, or zero-area degenerate bounds while keeping valid ones.',
  },
  {
    name: 'test_letterbox_landscape_and_portrait',
    status: 'PASSED',
    verifies: '640x320 landscape image scales by 0.5 to 320x160 with pad_top=80 and maps boxes accurately.',
  },
];

export interface CnnStageSpec {
  id: string;
  name: string;
  channelsIn: number;
  channelsOut: number;
  spatialOut: string;
  stride: number;
  details: string;
}

export const CNN_STAGES: CnnStageSpec[] = [
  {
    id: 'input',
    name: 'Input Tensor',
    channelsIn: 3,
    channelsOut: 3,
    spatialOut: '320 × 320',
    stride: 1,
    details: 'RGB letterboxed image normalized with ImageNet mean/std, shape (B, 3, 320, 320).',
  },
  {
    id: 'stage1',
    name: 'Stage 1 (Stem + ResBlock)',
    channelsIn: 3,
    channelsOut: 32,
    spatialOut: '160 × 160',
    stride: 2,
    details: 'ConvBNLeaky(3->32, 3x3, stride=2) + ResidualBlock(32->32, stride=1). Captures low-level edges & metallic contours.',
  },
  {
    id: 'stage2',
    name: 'Stage 2 (ResBlock ×2)',
    channelsIn: 32,
    channelsOut: 64,
    spatialOut: '80 × 80',
    stride: 4,
    details: 'ResidualBlock(32->64, stride=2 with 1x1 projection shortcut) + ResidualBlock(64->64). Extracts joint hinges and bolts.',
  },
  {
    id: 'stage3',
    name: 'Stage 3 (ResBlock ×2)',
    channelsIn: 64,
    channelsOut: 128,
    spatialOut: '40 × 40',
    stride: 8,
    details: 'ResidualBlock(64->128, stride=2) + ResidualBlock(128->128). Learns gripper jaws and actuator housings.',
  },
  {
    id: 'stage4',
    name: 'Stage 4 (ResBlock ×2)',
    channelsIn: 128,
    channelsOut: 192,
    spatialOut: '20 × 20',
    stride: 16,
    details: 'ResidualBlock(128->192, stride=2) + ResidualBlock(192->192). Aggregates multi-link robotic arm segments.',
  },
  {
    id: 'stage5',
    name: 'Stage 5 (ResBlock ×2)',
    channelsIn: 192,
    channelsOut: 256,
    spatialOut: '10 × 10',
    stride: 32,
    details: 'ResidualBlock(192->256, stride=2) + ResidualBlock(256->256). Global semantic feature map (each cell = 32x32 px).',
  },
  {
    id: 'head',
    name: 'GridDetectionHead',
    channelsIn: 256,
    channelsOut: 8,
    spatialOut: '10 × 10 × 8',
    stride: 32,
    details: '1x1 ConvBNLeaky(256->128) -> 3x3 ConvBNLeaky(128->128) -> 1x1 Conv2d(128->8): [obj, tx, ty, tw, th, cls0, cls1, cls2].',
  },
];

export const DL_CONCEPTS = [
  {
    term: 'CNN (Convolutional Neural Network)',
    desc: 'A hierarchical neural network that slides learned spatial filters over pixels so early layers detect edges and deeper layers recognize full robotic arms.',
  },
  {
    term: 'Convolution & Filters',
    desc: 'Each 3×3 filter computes dot products over a 3×3 patch across all input channels, sharing weights across space for translation equivariance and efficiency.',
  },
  {
    term: 'Feature Maps',
    desc: '2D activation grids produced after each conv + BatchNorm + LeakyReLU layer; deeper feature maps shrink spatially (320 -> 10) while growing semantically (3 -> 256 channels).',
  },
  {
    term: 'Residual Connections',
    desc: 'Add block input x directly to block output F(x) via Identity or a 1×1 strided projection shortcut, giving gradients a direct highway during backpropagation.',
  },
  {
    term: 'Objectness Prediction',
    desc: 'A per-cell logit passed through sigmoid indicating whether a ground-truth object center falls in that 32×32 px grid cell (trained with pos_weight=4.0 BCE).',
  },
  {
    term: 'Bounding-Box Regression',
    desc: 'Predicts (tx, ty) cell-relative center offsets and sigmoid(tw, th) normalized dimensions decoded to [x1, y1, x2, y2], optimized with scale-invariant GIoU loss.',
  },
  {
    term: 'Classification',
    desc: '3 raw class logits per grid cell (robotic_arm, gripper, base_pedestal) trained with CrossEntropyLoss strictly on positive cells (pos_mask).',
  },
  {
    term: 'LeakyReLU(0.1) & BatchNorm',
    desc: 'BatchNorm stabilizes activations across mini-batches of 8 images; LeakyReLU(0.1) keeps a 0.1 negative slope so sparse detection gradients never kill neurons.',
  },
];

export const PYTHON_TOOLS_META = [
  {
    name: 'find_small_boxes(max_area_ratio=0.01, min_pixels=0.0)',
    purpose: 'Scans every annotation in instances.json and returns exact boxes whose area/image_area <= threshold or side < min_pixels.',
    whyTool: 'Prevents LLM hallucination across 545 JSON bounding-box records.',
    sampleFinding: 'Found 13 boxes <= 1% of image area (0.0038 to 0.0097 ratio).',
  },
  {
    name: 'class_distribution()',
    purpose: 'Computes exact counts, percentages, train/val breakdown, zero-annotation images, and max-to-min imbalance ratio.',
    whyTool: 'Exact arithmetic on instances.json, train.json, and val.json.',
    sampleFinding: '249 robotic_arm (45.69%), 214 base_pedestal (39.27%), 82 gripper (15.05%) -> 3.04x imbalance.',
  },
  {
    name: 'bbox_area_stats(category=None)',
    purpose: 'Computes min, mean, median, and max pixel areas and image-area ratios globally or for a single category.',
    whyTool: 'LLMs cannot compute exact medians over hundreds of floating-point areas.',
    sampleFinding: 'Median area: robotic_arm 899,075.6 px², gripper 443,103.6 px², base_pedestal 262,773.2 px².',
  },
  {
    name: 'get_training_summary()',
    purpose: 'Reads outputs/metrics_log.json to extract best val_loss epoch, best mAP@0.5, overfitting gap, and early-stopping status.',
    whyTool: 'Top-k vector retrieval can miss the global best epoch (as observed when comparing Groq vs Gemini).',
    sampleFinding: 'Best mAP@0.5 = 0.0725 (ep 15), best val_loss = 3.9741 (ep 16), early stopped at ep 24.',
  },
];

export const INTERVIEW_QAS = [
  {
    topic: 'Why Grounding DINO?',
    q: 'Why did you use Grounding DINO for Phase 1 instead of a standard COCO-pretrained YOLO detector?',
    a: 'Standard COCO detectors only know 80 fixed classes (like person or car) and do not have classes for "industrial robotic arm", "robotic gripper", or "robot base pedestal". Grounding DINO (IDEA-Research/grounding-dino-tiny) is an open-vocabulary zero-shot detector conditioned on text prompts, letting us generate 545 multi-class boxes across 160 images without manual labeling.',
  },
  {
    topic: 'Why OpenCV?',
    q: 'Why implement preprocessing and affine augmentations from scratch in OpenCV instead of using torchvision.transforms or Albumentations?',
    a: 'The assignment evaluates exact geometric correctness. By building one unified 2x3 homogeneous affine matrix M in OpenCV and passing M to cv2.warpAffine for pixels while projecting all 4 box corners through M.T, there is zero coordinate mismatch between image warping and bounding-box labels.',
  },
  {
    topic: 'Why Custom CNN?',
    q: 'Why design a 4.36M-parameter custom ResNet-style CNN instead of using ResNet-50 or YOLOv8?',
    a: 'Off-the-shelf pretrained backbones were explicitly disallowed. A compact 5-stage ResNet backbone (32->64->128->192->256) with 3x3 kernels, 1x1 projection shortcuts, and a 10x10 YOLO grid head keeps CPU training practical (~2.55s per 8-image batch) while letting us explain every parameter and gradient path.',
  },
  {
    topic: 'Explain Loss Functions',
    q: 'How does your custom DetectionLoss combine BCE, GIoU, and CrossEntropy?',
    a: 'Each GT box center is assigned to its owning cell in the 10x10 grid. Objectness uses BCEWithLogitsLoss with pos_weight=4.0 because ~97% of cells are negative background. Matched positive boxes use (1 - GIoU), which stays smooth and informative even when predicted and GT boxes do not overlap yet. Classification uses CrossEntropyLoss strictly on positive cells.',
  },
  {
    topic: 'Explain mAP@0.5',
    q: 'Why is your validation mAP@0.5 equal to 0.0725, and how is it computed?',
    a: 'Predictions are mapped back from 320x320 letterbox coordinates to original image resolution via (box - pad) / scale and scored using pycocotools COCOeval with iouThrs=[0.5]. A modest 0.0725 is expected when training 4.36M random weights from scratch on only 128 noisy zero-shot images with a single-scale 10x10 grid—meanwhile the 8-image overfit check dropped loss from 10.9045 to 1.2030, proving gradient correctness.',
  },
  {
    topic: 'Explain Agentic RAG',
    q: 'What makes Phase 3 "Agentic RAG" instead of basic vector retrieval?',
    a: 'Basic RAG retrieves top-6 text chunks and feeds them to an LLM, which fails on global aggregations (like counting all tiny boxes across 545 annotations or finding the exact global best epoch). Agentic RAG gives the LLM a multi-step tool-calling loop (up to 6 iterations) where it decides whether retrieved chunks suffice or whether to execute Python tools over the raw JSON.',
  },
  {
    topic: 'Why ChromaDB?',
    q: 'Why store 189 semantic chunks in ChromaDB with all-MiniLM-L6-v2?',
    a: 'all-MiniLM-L6-v2 runs locally on CPU with zero API cost, and ChromaDB PersistentClient provides fast cosine-similarity retrieval stored at ./chroma_db. Our rebuild_index() deletes and recreates the collection with deterministic IDs (chunk_image_0001, chunk_epoch_015) so ingestion is 100% idempotent.',
  },
  {
    topic: 'Why Python Tools?',
    q: 'Why offload statistics to 4 Python tools instead of putting instances.json into the LLM prompt?',
    a: '545 bounding-box JSON objects clutter context and LLMs reliably hallucinate arithmetic (medians, percentages, ratios). Python tools compute exact deterministic stats from instances.json and metrics_log.json and return grounded JSON evidence.',
  },
];

export interface QuizQuestion {
  id: number;
  question: string;
  options: string[];
  correctIndex: number;
  explanation: string;
}

export const MOCK_QUIZ: QuizQuestion[] = [
  {
    id: 1,
    question: 'Why must all 4 corners of a bounding box be transformed during affine rotation?',
    options: [
      'OpenCV warpAffine requires 4 points to compute bilinear pixel interpolation',
      'Transforming only 2 diagonal corners under-estimates the axis-aligned enclosing box after rotation/shear',
      'COCO JSON stores 8 coordinates per bounding box',
      'It reduces the number of anchor boxes needed in Phase 2',
    ],
    correctIndex: 1,
    explanation:
      'Under rotation or shear, the min/max x and y of a rotated rectangle come from all 4 corners—using only top-left and bottom-right shrinks or inverts the box.',
  },
  {
    id: 2,
    question: 'What was the exact best validation mAP@0.5 and when did it occur?',
    options: [
      '0.7250 at epoch 24',
      '0.0725 at epoch 15 (best val_loss 3.9741 at epoch 16)',
      '0.3974 at epoch 16',
      '0.0531 at epoch 1',
    ],
    correctIndex: 1,
    explanation:
      'From outputs/metrics_log.json: best_val_map50 = 0.0725 occurred at epoch 15, best_val_loss = 3.9741 occurred at epoch 16, and EarlyStopping fired at epoch 24.',
  },
  {
    id: 3,
    question: 'Why does DetectionLoss use GIoU instead of plain IoU or L1 for box regression?',
    options: [
      'GIoU gives non-zero gradients toward the target box even when predicted and GT boxes have zero overlap',
      'GIoU removes the need for sigmoid activation on objectness',
      'GIoU is only defined for 3-class datasets',
      'L1 loss cannot be differentiated by PyTorch autograd',
    ],
    correctIndex: 0,
    explanation:
      'Plain IoU is identically 0 whenever two boxes do not overlap, giving zero gradient. GIoU penalizes the enclosing area gap so boxes pull together smoothly.',
  },
  {
    id: 4,
    question: 'Why did we set pos_weight=4.0 in objectness BCEWithLogitsLoss?',
    options: [
      'To multiply the learning rate by 4 during the first epoch',
      'Because ~97% of 10x10 grid cells are empty background; without weighting, the model collapses to predicting all zeros',
      'Because there are 4 bounding-box coordinates',
      'To match the 4 Python tools in Phase 3',
    ],
    correctIndex: 1,
    explanation:
      'With ~3.4 objects across 100 cells per image, background dominates negative gradients; pos_weight=4.0 preserves objectness recall.',
  },
  {
    id: 5,
    question: 'What happens in assign_targets() when a gripper center and arm center fall inside the same 32x32 px cell?',
    options: [
      'The model predicts two boxes per cell automatically',
      'The larger-area box overwrites the smaller one, causing small-object target collisions',
      'validate_coco() aborts the training script',
      'ChromaDB deletes the smaller annotation',
    ],
    correctIndex: 1,
    explanation:
      'assign_targets() sorts boxes by ascending area so larger boxes overwrite collisions in a single-scale 10x10 grid—an honest limitation solved by multi-scale FPN heads.',
  },
  {
    id: 6,
    question: 'Why did Query 4 in Phase 3 require get_training_summary() instead of relying only on RAG chunks?',
    options: [
      'ChromaDB cannot store floating-point numbers',
      'Top-k vector retrieval might not include the global best epoch chunk, whereas get_training_summary() inspects the full metrics_log.json deterministically',
      'Groq refuses to answer questions without at least one tool call',
      'metrics_log.json is encrypted',
    ],
    correctIndex: 1,
    explanation:
      'We observed this live: when Groq skipped get_training_summary() on a combined query, it cited epoch 19 (0.0587) from top-6 chunks, while Gemini called get_training_summary() and got the true global best 0.0725 (epoch 15).',
  },
];

export const LIMITATIONS_LIST = [
  {
    title: 'Modest validation mAP@0.5 (0.0725)',
    detail: 'Training 4.36M parameters completely from random initialization on CPU yields low generalization compared to ImageNet/COCO-pretrained detectors.',
  },
  {
    title: 'Small dataset size (128 training images)',
    detail: '128 train / 32 val images are far below the thousands of labeled examples typically needed for robust multi-view industrial object detection.',
  },
  {
    title: 'Zero-shot auto-label noise',
    detail: 'Grounding DINO at box_threshold=0.25 occasionally mislabels background factory fixtures (e.g., car frames or cabinets) as base_pedestal.',
  },
  {
    title: 'Class imbalance ratio of 3.04',
    detail: 'robotic_arm has 249 boxes (45.69%) and base_pedestal has 214 (39.27%), while gripper has only 82 (15.05%) and smaller pixel areas.',
  },
  {
    title: 'Single-scale 10x10 grid collisions',
    detail: 'Assigning at most one GT center per 32x32 px cell causes larger robotic_arm boxes to overwrite co-located grippers.',
  },
];

export const FUTURE_IMPROVEMENTS = [
  'Human-in-the-loop annotation verification (e.g., Label Studio + SAM mask refinement) to prune false-positive base_pedestal boxes.',
  'Expand dataset from 160 to 2,000+ diverse industrial robotics frames across viewpoints and lighting.',
  'Use a pretrained backbone (when allowed by project constraints) to transfer low-level visual representations.',
  'Add a multi-scale Feature Pyramid Network (stride 8, 16, 32 heads) so small grippers and large arms no longer collide.',
  'Apply Focal Loss and class-balanced oversampling to counter the 3.04x gripper underrepresentation.',
  'Run full COCO evaluation breakdown (per-class AP@0.5, AP@0.5:0.95, mAR@5, confusion matrices).',
  'Add automated RAG evaluation (faithfulness, tool-selection accuracy, and unit tests for all 4 Python tools).',
];

export const ACRONYMS_GLOSSARY = [
  { term: 'COCO', full: 'Common Objects in Context (standard JSON annotation format)' },
  { term: 'CNN', full: 'Convolutional Neural Network' },
  { term: 'DINO', full: 'DETR with Improved DeNoising Anchor Boxes (Grounding DINO)' },
  { term: 'NMS', full: 'Non-Maximum Suppression' },
  { term: 'IoU', full: 'Intersection over Union' },
  { term: 'GIoU', full: 'Generalized Intersection over Union' },
  { term: 'BCE', full: 'Binary Cross-Entropy' },
  { term: 'CE', full: 'Cross-Entropy' },
  { term: 'AP', full: 'Average Precision' },
  { term: 'mAP@0.5', full: 'Mean Average Precision at IoU threshold 0.50' },
  { term: 'mAR@5', full: 'Mean Average Recall with max 5 detections per image' },
  { term: 'FPN', full: 'Feature Pyramid Network' },
  { term: 'RAG', full: 'Retrieval-Augmented Generation' },
  { term: 'LLM', full: 'Large Language Model' },
  { term: 'RGB / BGR', full: 'Red-Green-Blue / Blue-Green-Red (OpenCV default channel order)' },
  { term: 'CHW', full: 'Channels × Height × Width (PyTorch tensor memory layout)' },
];
