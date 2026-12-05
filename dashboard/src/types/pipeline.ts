export interface CocoCategory {
  id: number;
  name: string;
  supercategory: string;
}

export interface CocoImage {
  id: number;
  file_name: string;
  width: number;
  height: number;
  license?: number;
  coco_url?: string;
}

export interface CocoAnnotation {
  id: number;
  image_id: number;
  category_id: number;
  bbox: [number, number, number, number];
  area: number;
  iscrowd: number;
  score?: number;
}

export interface CocoDataset {
  info: {
    description: string;
    version: string;
    year: number;
    date_created?: string;
    auto_labeler?: string;
  };
  licenses: Array<{ id: number; name: string; url: string }>;
  categories: CocoCategory[];
  images: CocoImage[];
  annotations: CocoAnnotation[];
}

export interface EpochMetric {
  epoch: number;
  lr: number;
  train_loss: number;
  train_obj_loss: number;
  train_box_loss: number;
  train_cls_loss: number;
  val_loss: number;
  val_obj_loss: number;
  val_box_loss: number;
  val_cls_loss: number;
  val_map50: number;
  is_best: boolean;
}

export interface MetricsLog {
  model: string;
  device: string;
  trainable_params: number;
  img_size: number;
  grid_size: number;
  train_images: number;
  val_images: number;
  epochs_completed: number;
  early_stopped: boolean;
  best_val_loss_epoch: number;
  best_val_loss: number;
  best_val_map50_epoch: number;
  best_val_map50: number;
  training_seconds: number;
  overfit_sanity_check: {
    subset_size: number;
    steps: number;
    initial_loss: number;
    final_loss: number;
  };
  history: EpochMetric[];
}

export interface RetrievedChunk {
  chunkId: string;
  distance: number;
  text: string;
}

export interface RecordedToolCall {
  iteration: number;
  toolName: string;
  argumentsJson: string;
  resultJson: string;
}

export interface DemoQueryTrace {
  id: number;
  shortLabel: string;
  query: string;
  provider: string;
  retrievedChunks: RetrievedChunk[];
  toolCalls: RecordedToolCall[];
  finalAnswer: string;
}

export interface LabelSamplePreview {
  sampleFile: string;
  imageFileName: string;
  imagePath: string;
  imageMeta: CocoImage | null;
  annotations: CocoAnnotation[];
  split: 'train' | 'val' | 'unknown';
}

export interface ClassStat {
  categoryId: number;
  name: string;
  count: number;
  percentage: number;
  trainCount: number;
  valCount: number;
  minArea: number;
  medianArea: number;
  meanArea: number;
  maxArea: number;
  color: string;
}

export interface SourceRecord {
  filename: string;
  image_url: string;
  page_url: string;
  source: string;
  license: string;
  attribution: string;
  width: number;
  height: number;
}

export interface ProjectDatasetBundle {
  instances: CocoDataset;
  train: CocoDataset;
  val: CocoDataset;
  metrics: MetricsLog;
  demoTraces: DemoQueryTrace[];
  sources: SourceRecord[];
  classStats: ClassStat[];
  imbalanceRatio: number;
  smallBoxesCount: number;
  labelSamples: LabelSamplePreview[];
}
