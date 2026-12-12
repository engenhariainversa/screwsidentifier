export const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://127.0.0.1:8787";
export const WS_URL = API_URL.replace(/^http/, "ws") + "/ws";

export type Roi = { x: number; y: number; w: number; h: number };

export type Config = {
  camera_index: number;
  width: number;
  height: number;
  roi: Roi;
  blur: number;
  threshold_mode: "background" | "yellow" | "otsu" | "fixed" | "adaptive";
  threshold_value: number;
  invert: "auto" | "on" | "off";
  morph_kernel: number;
  min_area: number;
  border_margin: number;
  min_confidence: number;
  multi_object: boolean;
  use_size_features: boolean;
  use_appearance_features: boolean;
  novelty_check: boolean;
  novelty_tolerance: number;
  active_model: string | null;
  classes: string[];
};

export type Prediction = {
  label: string;
  confidence: number | null;
  probabilities: Record<string, number>;
  novel?: boolean; // longe de tudo que foi treinado
  novelty_score?: number;
  novelty_limit?: number;
  accepted?: boolean;
  not_part?: boolean; // o modelo respondeu a classe reservada "outro"
};

/** Classe reservada para exemplos do que não é peça. */
export const NOT_PART = "outro";

export type LiveObject = {
  id: number;
  status: "ok" | "small" | "cut";
  area: number;
  bbox: [number, number, number, number];
  holes: number;
  features: Record<string, number> | null;
  prediction: Prediction | null;
};

export type LiveResult = {
  status: "ok" | "small" | "cut" | "empty" | "camera_error" | "starting";
  error?: string;
  area?: number;
  holes?: number;
  features?: Record<string, number> | null;
  prediction?: Prediction | null;
  model?: string | null;
  fps?: number;
  objects?: LiveObject[];
  counts?: Record<string, number>;
  primary_id?: number | null;
  multi_object?: boolean;
};

export type Camera = { index: number; width: number; height: number; thumb: string };

export type ModelInfo = {
  name: string;
  label: string;
  classes: string[];
  trained_at: string;
  metrics: {
    accuracy: number;
    folds: number;
    labels: string[];
    confusion_matrix: number[][];
    samples: number;
    per_class: Record<string, number>;
  };
  skipped?: { file: string; reason: string }[];
};

export type DatasetSummary = { classes: string[]; counts: Record<string, number> };

export const STATUS_LABEL: Record<string, string> = {
  ok: "Peça válida",
  small: "Descartada: pequena demais",
  cut: "Descartada: cortada pela borda da ROI",
  empty: "Nenhuma peça na ROI",
  camera_error: "Erro na câmera",
  starting: "Iniciando…",
};

export async function api<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(API_URL + path, init);
  if (!res.ok) {
    let msg = res.statusText;
    try {
      const body = await res.json();
      msg = body.detail ?? msg;
    } catch {}
    throw new Error(typeof msg === "string" ? msg : JSON.stringify(msg));
  }
  return res.json() as Promise<T>;
}

export const json = (method: string, body: unknown): RequestInit => ({
  method,
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});
