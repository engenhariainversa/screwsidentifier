import Constants from 'expo-constants';
import { File } from 'expo-file-system';
import { NativeModules } from 'react-native';

/** ROI normalizada (0..1) na foto enviada. */
export type Roi = { x: number; y: number; w: number; h: number };
export type Point = [number, number];

export type DetectedObject = {
  id: number;
  status: 'ok' | 'cut' | 'small' | string;
  /** Texto pronto da etiqueta (o mesmo do vídeo da web). */
  text: string;
  /** Cor da etiqueta em hex. */
  color: string;
  label: string | null;
  confidence: number | null;
  accepted: boolean;
  holes: number;
  /** [x, y, w, h] normalizados na foto. */
  bbox: [number, number, number, number];
  contour: Point[];
  hole_contours: Point[][];
};

export type DetectResult = {
  image_size: [number, number];
  roi: Roi;
  objects: DetectedObject[];
  counts: Record<string, number>;
  model: string | null;
  min_confidence: number;
  elapsed_ms: number;
};

export type ServerInfo = { active: string | null; trained: { name: string; accuracy?: number }[] };

export const API_PORT = 8787;

/** Host de onde o JS foi carregado (o Metro), ex.: "192.168.0.10", "localhost" ou "10.0.2.2". */
function metroHost(): string | undefined {
  // Expo Go: o manifesto traz o hostUri ("192.168.0.10:8081").
  const hostUri = Constants.expoConfig?.hostUri;
  if (hostUri) return hostUri.split(':')[0];
  // Build nativo de debug (`yarn android`): a URL do bundle. Com o celular no cabo USB ela é
  // "localhost" (via `adb reverse`); no emulador, "10.0.2.2".
  const sourceCode = NativeModules.SourceCode as
    | { scriptURL?: string; getConstants?: () => { scriptURL?: string } }
    | undefined;
  const scriptURL = sourceCode?.scriptURL ?? sourceCode?.getConstants?.().scriptURL;
  return scriptURL ? /^\w+:\/\/([^/:]+)/.exec(scriptURL)?.[1] : undefined;
}

/**
 * URL padrão do backend. `EXPO_PUBLIC_API_URL` vem dos scripts do package.json (`yarn android`,
 * `yarn start`...), que gravam no bundle o IP da rede local do computador que roda o servidor
 * do modelo (scripts/lan-ip.js). Sem ela, usa o host do Metro. A tela ⚙︎ sobrescreve as duas.
 */
export function defaultApiUrl(): string {
  const fromEnv = process.env.EXPO_PUBLIC_API_URL;
  if (fromEnv) return fromEnv.replace(/\/$/, '');
  return `http://${metroHost() || '192.168.0.10'}:${API_PORT}`;
}

async function withTimeout<T>(ms: number, run: (signal: AbortSignal) => Promise<T>): Promise<T> {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), ms);
  try {
    return await run(ctrl.signal);
  } finally {
    clearTimeout(timer);
  }
}

async function readJson<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const body = await res.json();
      if (body?.detail) detail = String(body.detail);
    } catch {}
    throw new Error(detail);
  }
  return (await res.json()) as T;
}

/** Modelo ativo e modelos treinados na web (também serve de teste de conexão). */
export function fetchServerInfo(apiUrl: string): Promise<ServerInfo> {
  return withTimeout(4000, (signal) => fetch(`${apiUrl}/api/models`, { signal }).then((r) => readJson<ServerInfo>(r)));
}

/**
 * Envia uma foto para o backend, que segmenta e classifica com o modelo ativo.
 * Vai o JPEG cru no corpo e a ROI na query: o fetch do Expo (winter) não manda arquivo local
 * em multipart (`Unsupported FormDataPart implementation`).
 */
export function detectBytes(apiUrl: string, bytes: Uint8Array<ArrayBuffer>, roi: Roi): Promise<DetectResult> {
  const query = `roi=${encodeURIComponent(JSON.stringify(roi))}`;
  return withTimeout(6000, (signal) =>
    fetch(`${apiUrl}/api/detect/raw?${query}`, {
      method: 'POST',
      headers: { 'Content-Type': 'image/jpeg' },
      body: bytes,
      signal,
    }).then((r) => readJson<DetectResult>(r)),
  );
}

export type DatasetInfo = { classes: string[]; counts: Record<string, number> };

export function fetchDataset(apiUrl: string): Promise<DatasetInfo> {
  return withTimeout(4000, (signal) => fetch(`${apiUrl}/api/dataset`, { signal }).then((r) => readJson<DatasetInfo>(r)));
}

export type CaptureResult = { saved: string; label: string; counts: Record<string, number> };

/**
 * Salva no dataset o recorte de uma peça: manda a mesma foto e a mesma ROI do frame em que
 * ela foi tocada, e a bbox para o backend reencontrá-la.
 */
export async function captureSample(
  apiUrl: string,
  photoUri: string,
  roi: Roi,
  object: Pick<DetectedObject, 'id' | 'bbox'>,
  label: string,
): Promise<CaptureResult> {
  const bytes = await new File(photoUri).bytes();
  const query = [
    `label=${encodeURIComponent(label)}`,
    `roi=${encodeURIComponent(JSON.stringify(roi))}`,
    `bbox=${encodeURIComponent(JSON.stringify(object.bbox))}`,
    `object_id=${object.id}`,
  ].join('&');
  return withTimeout(10000, (signal) =>
    fetch(`${apiUrl}/api/dataset/capture/raw?${query}`, {
      method: 'POST',
      headers: { 'Content-Type': 'image/jpeg' },
      body: bytes,
      signal,
    }).then((r) => readJson<CaptureResult>(r)),
  );
}

export const CLASS_LABEL: Record<string, string> = {
  parafuso: 'Parafuso',
  porca: 'Porca',
  arruela: 'Arruela',
  nao_identificado: 'Não identificado',
  outro: 'Outro (não é peça)',
};

export const labelOf = (key: string) => CLASS_LABEL[key] ?? key.charAt(0).toUpperCase() + key.slice(1);
