"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import type { LiveObject, LiveResult } from "./api";

export type StableResult = {
  status: LiveResult["status"];
  error?: string;
  fps?: number;
  model?: string | null;
  // objeto principal (maior peça válida), suavizado
  label: string | null;
  confidence: number | null;
  probabilities: Record<string, number>; // média móvel exponencial
  features: Record<string, number> | null; // última leitura válida
  novel: boolean; // maioria dos frames recentes fora do que foi treinado
  noveltyScore: number | null; // distância ao dataset (suavizada)
  noveltyLimit: number | null;
  primaryId: number | null;
  fresh: boolean; // true se a última leitura válida é recente
  // todos os objetos da ROI (configuração mais frequente nos últimos frames)
  objects: LiveObject[];
  counts: Record<string, number>;
};

const STATUS_HOLD_MS = 300; // status precisa ficar estável por esse tempo para trocar
const PRED_HOLD_MS = 1500; // por quanto tempo segura a última predição sem peça válida
const EMA_ALPHA = 0.25;
const UI_HZ = 8;
const OBJ_WINDOW = 10; // frames considerados para estabilizar a lista de objetos

const objKey = (objs: LiveObject[]) =>
  objs.map((o) => `${o.status}:${o.prediction?.accepted ? o.prediction.label : "?"}`).join("|");

/**
 * Recebe os resultados crus do WebSocket (~15/s) e entrega uma versão estável
 * para a UI: status com histerese, probabilidades suavizadas, lista de objetos
 * pela moda dos últimos frames e atualização limitada a ~8 Hz.
 */
export function useStableResult() {
  const raw = useRef<LiveResult | null>(null);
  const shownStatus = useRef<LiveResult["status"]>("starting");
  const candidate = useRef<{ status: LiveResult["status"]; since: number } | null>(null);
  const probs = useRef<Record<string, number>>({});
  const features = useRef<Record<string, number> | null>(null);
  const lastOkAt = useRef<number | null>(null);
  const novelRatio = useRef(0);
  const noveltyScore = useRef<number | null>(null);
  const history = useRef<{ key: string; objects: LiveObject[]; counts: Record<string, number> }[]>([]);
  const [stable, setStable] = useState<StableResult | null>(null);

  const push = useCallback((r: LiveResult) => {
    const now = performance.now();
    raw.current = r;

    // histerese do status
    if (r.status === shownStatus.current) {
      candidate.current = null;
    } else if (!candidate.current || candidate.current.status !== r.status) {
      candidate.current = { status: r.status, since: now };
    } else if (now - candidate.current.since >= STATUS_HOLD_MS || r.status === "camera_error") {
      shownStatus.current = r.status;
      candidate.current = null;
    }

    // lista de objetos
    const objs = r.objects ?? [];
    history.current.push({ key: objKey(objs), objects: objs, counts: r.counts ?? {} });
    if (history.current.length > OBJ_WINDOW) history.current.shift();

    // suavização da predição do objeto principal
    if (r.status === "ok") {
      lastOkAt.current = now;
      if (r.features) features.current = r.features;
      const pred = r.prediction;
      if (pred) {
        novelRatio.current += EMA_ALPHA * ((pred.novel ? 1 : 0) - novelRatio.current);
        if (pred.novelty_score != null) {
          noveltyScore.current =
            noveltyScore.current == null
              ? pred.novelty_score
              : noveltyScore.current + EMA_ALPHA * (pred.novelty_score - noveltyScore.current);
        }
      }
      const p = pred?.probabilities;
      if (p && Object.keys(p).length) {
        const next: Record<string, number> = {};
        for (const k of new Set([...Object.keys(p), ...Object.keys(probs.current)])) {
          const prev = probs.current[k];
          const cur = p[k] ?? 0;
          next[k] = prev === undefined ? cur : prev + EMA_ALPHA * (cur - prev);
        }
        probs.current = next;
      }
    }
  }, []);

  useEffect(() => {
    const id = setInterval(() => {
      const r = raw.current;
      if (!r) return;
      const now = performance.now();
      const fresh = lastOkAt.current !== null && now - lastOkAt.current < PRED_HOLD_MS;
      if (!fresh && lastOkAt.current !== null) {
        probs.current = {}; // peça saiu: zera a média
        novelRatio.current = 0;
        noveltyScore.current = null;
      }
      const entries = Object.entries(probs.current).sort((a, b) => b[1] - a[1]);
      const hasPred = fresh && entries.length > 0;

      // moda da configuração de objetos; usa o frame mais recente com essa configuração
      const freq = new Map<string, number>();
      for (const h of history.current) freq.set(h.key, (freq.get(h.key) ?? 0) + 1);
      const modeKey = [...freq.entries()].sort((a, b) => b[1] - a[1])[0]?.[0];
      const pick = [...history.current].reverse().find((h) => h.key === modeKey);

      setStable({
        status: shownStatus.current,
        error: r.error,
        fps: r.fps,
        model: r.model,
        label: hasPred ? entries[0][0] : null,
        confidence: hasPred ? entries[0][1] : null,
        probabilities: probs.current,
        features: features.current,
        novel: novelRatio.current > 0.5,
        noveltyScore: noveltyScore.current,
        noveltyLimit: r.prediction?.novelty_limit ?? null,
        primaryId: r.primary_id ?? null,
        fresh,
        objects: pick?.objects ?? [],
        counts: pick?.counts ?? {},
      });
    }, 1000 / UI_HZ);
    return () => clearInterval(id);
  }, []);

  return { stable, push, raw };
}
