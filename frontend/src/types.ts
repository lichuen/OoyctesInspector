export type MLClass = 'oocyte_nucleus' | 'oocyte_no_nucleus' | 'non_egg';

export interface ScalePreset {
  name: string;
  um_per_px: number;
}

export interface SlideMetadata {
  sampling_date: string;
  location: string;
  colony_code: string;
  slide_code: string;
  egg_code: string;
}

export interface OogenesisAssessment {
  oogenesis_status: string;
  atresia_level: string;
  spermary_stage: string;
  spermary_status: string;
  slide_quality: string;
  notes: string;
}

export interface SegmentationSettings {
  max_dim: number;
  diameter: number | null;
  flow_threshold: number;
  cellprob_threshold: number;
  min_diameter_um: number;
  max_diameter_um: number;
  exclude_border: boolean;
  require_nucleus: boolean;
  min_circularity: number;
}

export interface EggObject {
  id: number;
  polygon: [number, number][];
  included: boolean;
  excluded_reason: string | null;
  tag: string;
  oogenesis_stage: string;
  note: string;
  source: 'cellpose-sam' | 'manual' | 'merged' | 'split';
  axes_source: 'auto' | 'manual';
  touches_border: boolean;
  has_nucleus: boolean;
  nucleus_polygon: [number, number][];
  ml_class: MLClass | null;
  ml_confidence: number | null;
  ml_probs: Record<string, number>;
  human_label: MLClass | null;
  is_uncertain: boolean;
  centroid: [number, number];
  area_px: number;
  area_um2: number;
  perimeter_px: number;
  major_axis_px: number;
  minor_axis_px: number;
  major_axis_um: number;
  minor_axis_um: number;
  mean_diameter_um: number;
  geom_mean_diameter_um: number;
  equiv_diameter_um: number;
  circularity: number;
  aspect_ratio: number;
  major_line: [number, number][];
  minor_line: [number, number][];
}

export interface SlideData {
  slide_id: string;
  filename: string;
  width: number;
  height: number;
  scale_um_per_px: number;
  magnification_preset: string;
  status: 'pending' | 'queued' | 'running' | 'done' | 'error';
  error_message: string | null;
  runtime_sec: number | null;
  metadata: SlideMetadata;
  assessment: OogenesisAssessment;
  settings: SegmentationSettings;
  eggs: EggObject[];
}

export interface SlideSummary {
  slide_id: string;
  filename: string;
  width: number;
  height: number;
  status: 'pending' | 'queued' | 'running' | 'done' | 'error';
  scale_um_per_px: number;
  magnification_preset: string;
  total_eggs: number;
  included_eggs: number;
  uncertain_eggs: number;
  mean_geom_diameter_um: number | null;
  dominant_stage: string;
  metadata: SlideMetadata;
}

export interface ProjectDetail {
  project_id: string;
  name: string;
  created_at: string;
  updated_at: string;
  default_scale_um_per_px: number;
  default_magnification_preset: string;
  presets: ScalePreset[];
  slide_order: string[];
  slides: SlideSummary[];
}

export interface BatchProgress {
  total: number;
  completed: number;
  remaining: number;
  avg_sec_per_slide: number | null;
  eta_sec: number | null;
}

export interface SystemStatus {
  device: 'cpu' | 'cuda';
  cuda_available: boolean;
  gpu_name: string | null;
  model_loaded: boolean;
  cellpose_version?: string;
  cellpose_model?: string;
  recommended_max_dim: number;
  queue_size: number;
  active_job: { project_id: string; slide_id: string; filename?: string } | null;
  batch_progress?: BatchProgress;
}

export interface MLModelStatus {
  trained: boolean;
  total_samples: number;
  class_counts: Record<string, number>;
  cv_accuracy: number | null;
  cv_macro_f1: number | null;
  last_trained_at: string | null;
  feature_dim: number;
  min_samples_needed: number;
  cnn_backbone: string;
}

export type CanvasTool =
  | 'select'
  | 'exclude'
  | 'merge'
  | 'split'
  | 'draw_poly'
  | 'draw_ellipse'
  | 'scale_bar';
