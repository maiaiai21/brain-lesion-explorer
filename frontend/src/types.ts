export interface SampleItem {
  id: number;
  label: number;
  pixels: number[][]; // 14x14 in [0, 1]
}

export interface SimulateRequest {
  sample_id: number | null;
  custom_image: number[] | null;
  killed_h1: number[];
  killed_h2: number[];
  sever_h1_to_h2: [number, number][];
  global_stroke_pct: number;
  noise_std: number;
  seed: number;
}

export interface MLPResult {
  pred: number;
  probs: number[];
  h1: number[];
  h2: number[];
}

export interface SNNResult {
  pred: number;
  spike_counts: number[];
  rates_h1: number[];
  rates_h2: number[];
  raster_h1: number[][]; // [20][32]
  raster_h2: number[][]; // [20][16]
}

export interface MasksResult {
  h1: number[];
  h2: number[];
}

export interface BatchAccuracyResult {
  mlp: number;
  snn: number;
}

export interface SimulateResponse {
  mlp: MLPResult;
  snn: SNNResult;
  masks: MasksResult;
  batch_accuracy: BatchAccuracyResult;
}

export interface SweepRequest {
  levels: number[];
  noise_std: number;
  seed: number;
}

export interface SweepResponse {
  levels: number[];
  mlp_acc: number[];
  snn_acc: number[];
}

