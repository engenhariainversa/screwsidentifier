"use client";

import { useCallback, useEffect, useState } from "react";
import { api, json, type ModelInfo } from "@/lib/api";

type ModelsResponse = { available: Record<string, string>; trained: ModelInfo[]; active: string | null };

export function TrainPanel({ onActiveChange }: { onActiveChange?: () => void }) {
  const [models, setModels] = useState<ModelsResponse | null>(null);
  const [choice, setChoice] = useState("knn");
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [last, setLast] = useState<ModelInfo | null>(null);

  const refresh = useCallback(async () => setModels(await api<ModelsResponse>("/api/models")), []);
  useEffect(() => {
    api<ModelsResponse>("/api/models")
      .then(setModels)
      .catch((e) => setErr(e.message));
  }, []);

  const train = async () => {
    setBusy(true);
    setErr(null);
    try {
      const info = await api<ModelInfo>("/api/train", json("POST", { model: choice, activate: true }));
      setLast(info);
      await refresh();
      onActiveChange?.();
    } catch (e) {
      setErr((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  const activate = async (name: string | null) => {
    await api("/api/models/select", json("POST", { model: name }));
    await refresh();
    onActiveChange?.();
  };

  const shown = last ?? models?.trained.find((m) => m.name === models.active) ?? null;

  return (
    <div className="grid gap-6 lg:grid-cols-[360px_1fr]">
      <div className="space-y-5">
        <section className="rounded-lg bg-zinc-900 p-4 space-y-3">
          <h3 className="font-medium">Escolher o modelo</h3>
          <select value={choice} onChange={(e) => setChoice(e.target.value)} className="w-full rounded-md bg-zinc-800 px-3 py-2">
            {models &&
              Object.entries(models.available).map(([k, v]) => (
                <option key={k} value={k}>
                  {v}
                </option>
              ))}
          </select>
          <p className="text-xs text-zinc-400">
            Pipeline: features de forma → <b>StandardScaler</b> (padronização) → classificador. Acurácia estimada por
            validação cruzada estratificada.
          </p>
          <button
            onClick={train}
            disabled={busy}
            className="w-full rounded-md bg-sky-600 py-2 font-medium hover:bg-sky-500 disabled:opacity-40"
          >
            {busy ? "Treinando…" : "Treinar e ativar"}
          </button>
          {err && <p className="text-sm text-red-300">{err}</p>}
        </section>

        <section className="rounded-lg bg-zinc-900 p-4 space-y-2">
          <h3 className="font-medium">Modelos treinados</h3>
          {models?.trained.length === 0 && <p className="text-sm text-zinc-500">Nenhum ainda.</p>}
          {models?.trained.map((m) => (
            <div key={m.name} className="flex items-center justify-between rounded-md bg-zinc-800 px-3 py-2 text-sm">
              <div>
                <p>{m.label}</p>
                <p className="text-xs text-zinc-400">
                  acc {(m.metrics.accuracy * 100).toFixed(1)}% · {m.metrics.samples} amostras · {m.trained_at}
                </p>
              </div>
              {models.active === m.name ? (
                <button onClick={() => activate(null)} className="text-xs text-emerald-400">
                  ativo ✓
                </button>
              ) : (
                <button onClick={() => activate(m.name)} className="rounded bg-zinc-700 px-2 py-1 text-xs hover:bg-zinc-600">
                  ativar
                </button>
              )}
            </div>
          ))}
        </section>
      </div>

      <section className="rounded-lg bg-zinc-900 p-4">
        {shown ? <Metrics info={shown} /> : <p className="text-sm text-zinc-500">Treine um modelo para ver as métricas.</p>}
      </section>
    </div>
  );
}

function Metrics({ info }: { info: ModelInfo }) {
  const { metrics } = info;
  const max = Math.max(1, ...metrics.confusion_matrix.flat());
  return (
    <div className="space-y-5">
      <div className="flex items-baseline gap-4">
        <h3 className="text-lg font-medium">{info.label}</h3>
        <span className="text-3xl font-semibold text-emerald-400">{(metrics.accuracy * 100).toFixed(1)}%</span>
        <span className="text-sm text-zinc-400">
          acurácia ({metrics.folds}-fold, {metrics.samples} amostras)
        </span>
      </div>

      <div>
        <p className="mb-2 text-sm text-zinc-400">Matriz de confusão (linhas = real, colunas = previsto)</p>
        <table className="text-sm">
          <thead>
            <tr>
              <th />
              {metrics.labels.map((l) => (
                <th key={l} className="px-3 py-1 font-normal capitalize text-zinc-400">
                  {l}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {metrics.confusion_matrix.map((row, i) => (
              <tr key={i}>
                <td className="pr-3 capitalize text-zinc-400">{metrics.labels[i]}</td>
                {row.map((v, j) => (
                  <td
                    key={j}
                    className="h-12 w-16 text-center tabular-nums"
                    style={{ background: `rgba(${i === j ? "16,185,129" : "239,68,68"}, ${v / max * 0.7})` }}
                  >
                    {v}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {info.skipped && info.skipped.length > 0 && (
        <details className="text-xs">
          <summary className="cursor-pointer text-amber-300">{info.skipped.length} imagem(ns) ignoradas no treino</summary>
          <ul className="mt-2 space-y-0.5 text-zinc-400">
            {info.skipped.map((s) => (
              <li key={s.file}>
                {s.file} — {s.reason}
              </li>
            ))}
          </ul>
        </details>
      )}
    </div>
  );
}
