import type { CameraView } from 'expo-camera';
import { File } from 'expo-file-system';
import { type RefObject, useEffect, useRef, useState } from 'react';

import { type DetectResult, type Roi, detect } from './api';

type Options = {
  camera: RefObject<CameraView | null>;
  /** Só roda com a câmera pronta, o app em primeiro plano e o servidor definido. */
  enabled: boolean;
  apiUrl: string | null;
  /** ROI atual na foto (lida a cada frame, porque depende do tamanho da última foto). */
  getRoi: () => Roi;
};

export type LoopState = {
  result: DetectResult | null;
  error: string | null;
  /** Frames analisados por segundo (média móvel). */
  fps: number;
  /** Tempo de ida e volta de um frame, em ms. */
  latency: number;
};

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

function discard(uri: string) {
  try {
    new File(uri).delete(); // cada foto vai para o cache: apaga para não acumular
  } catch {}
}

/**
 * Laço "tira foto → envia ao backend → recebe as peças", um frame por vez.
 * Fotos em sequência (e não um stream) funcionam no Expo Go e deixam o backend
 * analisar com o mesmo OpenCV e o mesmo modelo da web.
 */
export function useDetectionLoop({ camera, enabled, apiUrl, getRoi }: Options): LoopState {
  const [state, setState] = useState<LoopState>({ result: null, error: null, fps: 0, latency: 0 });
  const getRoiRef = useRef(getRoi);
  useEffect(() => {
    getRoiRef.current = getRoi;
  });

  useEffect(() => {
    if (!enabled || !apiUrl) return;
    let cancelled = false;
    let failures = 0;
    let fps = 0;

    (async () => {
      while (!cancelled) {
        const cam = camera.current;
        if (!cam) {
          await sleep(200);
          continue;
        }
        const started = Date.now();
        let uri: string | null = null;
        try {
          const photo = await cam.takePictureAsync({ quality: 0.5, shutterSound: false });
          uri = photo.uri;
          const result = await detect(apiUrl, uri, getRoiRef.current());
          if (cancelled) break;
          const dt = Date.now() - started;
          fps = fps ? 0.8 * fps + 0.2 * (1000 / dt) : 1000 / dt;
          failures = 0;
          setState({ result, error: null, fps, latency: dt });
        } catch (e) {
          if (cancelled) break;
          failures += 1;
          // uma falha isolada não apaga o último resultado; a partir da segunda, mostra o erro
          if (failures >= 2) {
            const msg = e instanceof Error ? e.message : String(e);
            const friendly = /abort|network|failed to fetch/i.test(msg)
              ? `Sem resposta do backend em ${apiUrl}`
              : msg;
            setState((s) => ({ ...s, result: failures >= 4 ? null : s.result, error: friendly }));
          }
          await sleep(Math.min(500 * failures, 2000));
        } finally {
          if (uri) discard(uri);
        }
      }
    })();

    return () => {
      cancelled = true;
    };
  }, [camera, enabled, apiUrl]);

  return state;
}
