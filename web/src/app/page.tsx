"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { CameraPicker } from "@/components/CameraPicker";
import { DatasetPanel } from "@/components/DatasetPanel";
import { LiveView, useLiveResult } from "@/components/LiveView";
import { ResultPanel } from "@/components/ResultPanel";
import { SettingsPanel } from "@/components/SettingsPanel";
import { TrainPanel } from "@/components/TrainPanel";
import { api, json, type Config, type Roi } from "@/lib/api";
import { useStableResult } from "@/lib/useStableResult";

type Tab = "live" | "dataset" | "train";
type View = "annotated" | "raw" | "mask";

export default function Home() {
  const [tab, setTab] = useState<Tab>("live");
  const [view, setView] = useState<View>("annotated");
  const [config, setConfig] = useState<Config | null>(null);
  const [backendErr, setBackendErr] = useState<string | null>(null);
  const saveTimer = useRef<ReturnType<typeof setTimeout> | null>(null);

  const { stable, push } = useStableResult();
  useLiveResult(push);

  useEffect(() => {
    api<Config>("/api/config")
      .then(setConfig)
      .catch(() => setBackendErr("Backend offline em " + (process.env.NEXT_PUBLIC_API_URL ?? "http://127.0.0.1:8787")));
  }, []);

  // atualização otimista + PUT com debounce (sliders)
  const update = useCallback((patch: Partial<Config>) => {
    setConfig((c) => (c ? { ...c, ...patch } : c));
    if (saveTimer.current) clearTimeout(saveTimer.current);
    saveTimer.current = setTimeout(() => {
      api<Config>("/api/config", json("PUT", patch)).then(setConfig).catch(() => {});
    }, 150);
  }, []);

  const setRoi = (roi: Roi) => update({ roi });

  const teach = async (label: string, objectId: number | null) => {
    const res = await api<{ label: string; counts: Record<string, number> }>(
      "/api/dataset/capture",
      json("POST", { name: label, object_id: objectId }),
    );
    return `Salvo em "${res.label}" (${res.counts[res.label]} imagens). Treine de novo para aplicar.`;
  };

  return (
    <div className="min-h-screen bg-zinc-950 text-zinc-100">
      <header className="flex flex-wrap items-center gap-4 border-b border-zinc-800 px-6 py-3">
        <h1 className="text-lg font-semibold">
          Screws Identifier <span className="text-sm font-normal text-zinc-500">classificação de peças em tempo real</span>
        </h1>
        <nav className="flex gap-1">
          {(
            [
              ["live", "Ao vivo"],
              ["dataset", "Dataset"],
              ["train", "Treino"],
            ] as const
          ).map(([k, v]) => (
            <button
              key={k}
              onClick={() => setTab(k)}
              className={`rounded-md px-3 py-1.5 text-sm ${tab === k ? "bg-zinc-800 text-white" : "text-zinc-400 hover:text-zinc-200"}`}
            >
              {v}
            </button>
          ))}
        </nav>
        <div className="ml-auto flex items-center gap-2 text-sm">
          <span className="text-zinc-400">Câmera</span>
          <CameraPicker value={config?.camera_index} onChange={(i) => update({ camera_index: i })} disabled={!config} />
        </div>
      </header>

      {backendErr && (
        <div className="bg-red-900/40 px-6 py-2 text-sm text-red-200">
          {backendErr}. Rode <code>./start.sh</code> ou <code>make backend</code>.
        </div>
      )}

      <main className="p-6">
        {tab === "live" && (
          <div className="grid items-start gap-5 lg:grid-cols-[minmax(0,1fr)_320px] 2xl:grid-cols-[minmax(0,1fr)_320px_300px]">
            {/* Câmera */}
            <section className="min-w-0">
              <ColumnTitle title="Câmera">
                <div className="flex gap-1 rounded-md bg-zinc-900 p-0.5 text-xs">
                  {(
                    [
                      ["annotated", "Anotado"],
                      ["raw", "Original"],
                      ["mask", "Máscara"],
                    ] as const
                  ).map(([k, v]) => (
                    <button
                      key={k}
                      onClick={() => setView(k)}
                      className={`rounded px-2.5 py-1 ${view === k ? "bg-zinc-700 text-white" : "text-zinc-400 hover:text-zinc-200"}`}
                    >
                      {v}
                    </button>
                  ))}
                </div>
              </ColumnTitle>
              <LiveView config={config} onRoiChange={setRoi} view={view} />
              <p className="mt-2 text-xs text-zinc-500">Arraste o quadrado amarelo para mover a ROI, puxe os cantos para redimensionar ou arraste fora dele para desenhar uma nova.</p>
            </section>

            {/* Resultado */}
            <section>
              <ColumnTitle title="Resultado" />
              <ResultPanel
                result={stable}
                classes={config?.classes ?? []}
                minConfidence={config?.min_confidence ?? 0.8}
                onTeach={teach}
              />
            </section>

            {/* Setup */}
            <section className="lg:col-span-2 2xl:col-span-1">
              <ColumnTitle title="Setup" />
              <div className="rounded-lg bg-zinc-900 p-4">{config && <SettingsPanel config={config} update={update} />}</div>
            </section>
          </div>
        )}

        {tab === "dataset" && (
          <div className="space-y-6">
            <div className="grid gap-4 md:grid-cols-[480px_1fr] items-start">
              <LiveView config={config} onRoiChange={setRoi} view="annotated" />
              <p className="text-sm text-zinc-400">
                Envie lotes de imagens de cada tipo de peça ou capture direto da câmera. As imagens ficam em{" "}
                <code>dataset/&lt;classe&gt;/</code>. No treino, cada imagem passa pelo mesmo pipeline (segmentar → maior contorno →
                filtros → features), então use fundo uniforme e a peça inteira visível.
              </p>
            </div>
            <DatasetPanel liveStatus={stable?.status} />
          </div>
        )}

        {tab === "train" && <TrainPanel />}
      </main>
    </div>
  );
}

function ColumnTitle({ title, children }: { title: string; children?: React.ReactNode }) {
  return (
    <div className="mb-3 flex h-8 items-center justify-between">
      <h2 className="text-xs font-medium uppercase tracking-wider text-zinc-500">{title}</h2>
      {children}
    </div>
  );
}
