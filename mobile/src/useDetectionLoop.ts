import type { CameraView } from 'expo-camera';
import { File } from 'expo-file-system';
import { type RefObject, useCallback, useEffect, useRef, useState } from 'react';
import { Platform } from 'react-native';

import { type DetectResult, type Roi, detectBytes } from './api';

type Options = {
  camera: RefObject<CameraView | null>;
  /** Só roda com a câmera pronta, o app em primeiro plano e o servidor definido. */
  enabled: boolean;
  apiUrl: string | null;
  /** ROI atual na foto (lida a cada frame, porque depende do tamanho da última foto). */
  getRoi: () => Roi;
};

/** Onde vai o tempo de um frame, em ms (média móvel). */
export type Timing = {
  /** takePictureAsync: captura, JPEG e gravação no cache. */
  capture: number;
  /** Leitura do arquivo para enviar. */
  read: number;
  /** Ida e volta do HTTP, incluindo o backend. */
  network: number;
  /** Só o processamento no backend (segmentação + classificação). */
  server: number;
};

export type LoopState = {
  result: DetectResult | null;
  error: string | null;
  /** Resultados novos desenhados por segundo (média móvel). */
  fps: number;
  /** Tempo da foto até o resultado de um frame, em ms. */
  latency: number;
  timing: Timing;
  /** Foto (arquivo local) que gerou `result`; usada para salvar uma peça no dataset. */
  frameUri: string | null;
  /**
   * Rotação da foto, do EXIF (1 = em pé, 6 = 90° horário, 3 = 180°, 8 = 90° anti-horário).
   * Com `skipProcessing` a foto sai como o sensor entrega e só o EXIF diz como girar.
   */
  frameOrientation: number;
};

export type DetectionLoop = LoopState & {
  /**
   * Fica com a foto de um resultado: o laço não a apaga mais, e quem pegou apaga com
   * `releaseFrame` quando terminar. Devolve false se a foto já foi descartada.
   */
  claimFrame: (uri: string) => boolean;
  releaseFrame: (uri: string) => void;
};

/** Quantas fotos analisadas ficam guardadas (a da tela e a anterior, para o toque não perder a corrida). */
const KEEP_FRAMES = 2;
/**
 * Frames no servidor ao mesmo tempo. Com 2, a próxima foto é tirada enquanto a anterior
 * ainda está na rede: o atraso de cada frame é o mesmo, mas chegam quase o dobro por segundo.
 */
const MAX_IN_FLIGHT = 3;

/**
 * Opções da captura, por plataforma (o tempo de cada etapa aparece na tela):
 * - Android: skipProcessing, a foto sai direto do sensor, sem girar nem recomprimir. A captura
 *   é bem mais rápida (~100 ms contra ~190 ms recomprimindo); o arquivo é maior, mas com vários
 *   envios em paralelo a rede deixa de ser o gargalo. O backend aplica o EXIF.
 * - iOS: não tem skipProcessing e a qualidade padrão é 1 (JPEG enorme); qualidade baixa deixa
 *   o arquivo pequeno para subir rápido. A foto já sai em pé, então o EXIF não é pedido.
 */
const CAPTURE_OPTIONS =
  Platform.OS === 'android'
    ? ({ skipProcessing: true, exif: true, shutterSound: false } as const)
    : ({ quality: 0.5, shutterSound: false } as const);

const FPS_WINDOW_MS = 2000;

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));
const ema = (prev: number, next: number, k = 0.2) => (prev ? prev + k * (next - prev) : next);

function discard(uri: string) {
  try {
    new File(uri).delete(); // cada foto vai para o cache: apaga para não acumular
  } catch {}
}

const ZERO_TIMING: Timing = { capture: 0, read: 0, network: 0, server: 0 };

/**
 * Laço "tira foto → envia ao backend → recebe as peças". A captura é sempre uma por vez (a
 * câmera não tira duas fotos juntas), mas até MAX_IN_FLIGHT envios correm em paralelo.
 * Resposta que chega depois de uma mais nova é descartada, para a tela nunca voltar no tempo.
 */
export function useDetectionLoop({ camera, enabled, apiUrl, getRoi }: Options): DetectionLoop {
  const [state, setState] = useState<LoopState>({
    result: null,
    error: null,
    fps: 0,
    latency: 0,
    timing: ZERO_TIMING,
    frameUri: null,
    frameOrientation: 1,
  });
  const kept = useRef<string[]>([]);
  const claimFrame = useCallback((uri: string) => {
    const i = kept.current.indexOf(uri);
    if (i === -1) return false;
    kept.current.splice(i, 1);
    return true;
  }, []);
  const releaseFrame = useCallback((uri: string) => discard(uri), []);

  // ao desmontar, apaga as fotos que ainda estão guardadas
  useEffect(() => {
    const list = kept.current;
    return () => list.forEach(discard);
  }, []);

  const getRoiRef = useRef(getRoi);
  useEffect(() => {
    getRoiRef.current = getRoi;
  });

  useEffect(() => {
    if (!enabled || !apiUrl) return;
    let cancelled = false;
    let failures = 0;
    let latency = 0;
    let timing = ZERO_TIMING;
    let seq = 0;
    let shownSeq = 0;
    // instantes dos últimos resultados desenhados: fps = quantos chegaram nos últimos 2 s
    // (média de intervalos estoura quando duas respostas paralelas chegam quase juntas)
    const shownTimes: number[] = [];
    const inFlight = new Set<Promise<void>>();

    const fail = (e: unknown) => {
      failures += 1;
      // uma falha isolada não apaga o último resultado; a partir da segunda, mostra o erro
      if (failures < 2) return;
      const msg = e instanceof Error ? e.message : String(e);
      const friendly = /abort|network|failed to fetch/i.test(msg) ? `Sem resposta do backend em ${apiUrl}` : msg;
      setState((s) => ({ ...s, result: failures >= 4 ? null : s.result, error: friendly }));
    };

    /** Envia uma foto já tirada e, se ainda for a mais nova, publica o resultado. */
    const send = async (uri: string, orientation: number, mySeq: number, t0: number, captureMs: number) => {
      let keep = false;
      try {
        const t1 = Date.now();
        const bytes = await new File(uri).bytes();
        const t2 = Date.now();
        const result = await detectBytes(apiUrl, bytes, getRoiRef.current());
        const t3 = Date.now();
        if (cancelled || mySeq < shownSeq) return; // chegou atrasada: já tem coisa mais nova na tela

        failures = 0;
        shownSeq = mySeq;
        shownTimes.push(t3);
        while (shownTimes.length && t3 - shownTimes[0] > FPS_WINDOW_MS) shownTimes.shift();
        const span = t3 - shownTimes[0];
        const fps = shownTimes.length > 1 && span > 0 ? ((shownTimes.length - 1) * 1000) / span : 0;
        latency = ema(latency, t3 - t0);
        timing = {
          capture: ema(timing.capture, captureMs),
          read: ema(timing.read, t2 - t1),
          network: ema(timing.network, t3 - t2),
          server: ema(timing.server, result.elapsed_ms),
        };
        kept.current.push(uri);
        while (kept.current.length > KEEP_FRAMES) discard(kept.current.shift()!);
        keep = true;
        setState({ result, error: null, fps, latency, timing, frameUri: uri, frameOrientation: orientation });
      } catch (e) {
        if (!cancelled) fail(e);
      } finally {
        if (!keep) discard(uri);
      }
    };

    (async () => {
      while (!cancelled) {
        const cam = camera.current;
        if (!cam) {
          await sleep(200);
          continue;
        }
        if (inFlight.size >= MAX_IN_FLIGHT) {
          await Promise.race(inFlight);
          continue;
        }
        if (failures) await sleep(Math.min(500 * failures, 2000));
        if (cancelled) break;

        const t0 = Date.now();
        let photo;
        try {
          photo = await cam.takePictureAsync(CAPTURE_OPTIONS);
        } catch (e) {
          if (!cancelled) fail(e);
          continue;
        }
        if (cancelled) {
          discard(photo.uri);
          break;
        }
        const orientation = Number(photo.exif?.Orientation ?? 1) || 1;
        const job = send(photo.uri, orientation, ++seq, t0, Date.now() - t0);
        inFlight.add(job);
        job.finally(() => inFlight.delete(job));
      }
    })();

    return () => {
      cancelled = true;
    };
  }, [camera, enabled, apiUrl]);

  return { ...state, claimFrame, releaseFrame };
}
