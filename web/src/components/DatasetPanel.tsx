"use client";

import { useCallback, useEffect, useState } from "react";
import { API_URL, api, json, type DatasetSummary } from "@/lib/api";

type UploadResult = { file: string; saved: boolean; status: string; stored_as?: string };

/** Amostra do dataset, com o resultado da segmentação atual (o mesmo que o treino vê). */
type GalleryItem = { file: string; url: string; processed_url: string; status: string; holes: number | null };

const STATUS_HINT: Record<string, string> = {
  ok: "ok",
  small: "peça pequena demais",
  cut: "peça cortada pela borda",
  empty: "nenhuma peça encontrada",
};

export function DatasetPanel({ liveStatus }: { liveStatus?: string }) {
  const [data, setData] = useState<DatasetSummary | null>(null);
  const [label, setLabel] = useState("parafuso");
  const [newClass, setNewClass] = useState("");
  const [files, setFiles] = useState<File[]>([]);
  const [busy, setBusy] = useState(false);
  const [results, setResults] = useState<UploadResult[]>([]);
  const [msg, setMsg] = useState<string | null>(null);
  const [gallery, setGallery] = useState<GalleryItem[]>([]);
  const [dragOver, setDragOver] = useState(false);

  const refresh = useCallback(async () => {
    const d = await api<DatasetSummary>("/api/dataset");
    setData(d);
    return d;
  }, []);

  const loadGallery = useCallback(async (cls: string) => {
    setGallery(await api(`/api/dataset/${encodeURIComponent(cls)}/images`));
  }, []);

  useEffect(() => {
    api<DatasetSummary>("/api/dataset")
      .then(setData)
      .catch((e) => setMsg(e.message));
  }, []);

  useEffect(() => {
    api<GalleryItem[]>(`/api/dataset/${encodeURIComponent(label)}/images`)
      .then(setGallery)
      .catch(() => setGallery([]));
  }, [label]);

  const addFiles = (list: FileList | null) => {
    if (!list) return;
    setFiles((prev) => [...prev, ...Array.from(list)]);
  };

  const upload = async () => {
    if (!files.length) return;
    setBusy(true);
    setMsg(null);
    try {
      const fd = new FormData();
      fd.append("label", label);
      files.forEach((f) => fd.append("files", f));
      const res = await api<{ results: UploadResult[] }>("/api/dataset/upload", { method: "POST", body: fd });
      setResults(res.results);
      setFiles([]);
      await refresh();
      await loadGallery(label);
    } catch (e) {
      setMsg((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  const capture = async () => {
    setMsg(null);
    try {
      await api("/api/dataset/capture", json("POST", { name: label }));
      setMsg(`Frame salvo em "${label}"`);
      await refresh();
      await loadGallery(label);
    } catch (e) {
      setMsg((e as Error).message);
    }
  };

  const createClass = async () => {
    if (!newClass.trim()) return;
    try {
      const d = await api<DatasetSummary>("/api/dataset/classes", json("POST", { name: newClass }));
      setData(d);
      const slug = d.classes.find((c) => c === newClass.trim().toLowerCase().replace(/[^\w-]+/g, "_")) ?? newClass;
      setLabel(slug);
      setNewClass("");
    } catch (e) {
      setMsg((e as Error).message);
    }
  };

  const clearDataset = async (cls: string | null) => {
    setMsg(null);
    try {
      const q = cls ? `?label=${encodeURIComponent(cls)}` : "";
      const res = await api<DatasetSummary & { removed: number }>(`/api/dataset${q}`, { method: "DELETE" });
      setData(res);
      setResults([]);
      setMsg(`${res.removed} imagem(ns) removida(s)${cls ? ` de "${cls}"` : " do dataset"}.`);
      await loadGallery(label);
    } catch (e) {
      setMsg((e as Error).message);
    }
  };

  const total = data ? Object.values(data.counts).reduce((a, b) => a + b, 0) : 0;

  const removeImage = async (file: string) => {
    await api(`/api/dataset/${encodeURIComponent(label)}/images/${encodeURIComponent(file)}`, { method: "DELETE" });
    await refresh();
    await loadGallery(label);
  };

  return (
    <div className="grid gap-6 lg:grid-cols-[360px_1fr]">
      <div className="space-y-5">
        <section className="rounded-lg bg-zinc-900 p-4 space-y-3">
          <h3 className="font-medium">1. Tipo da peça</h3>
          <select
            value={label}
            onChange={(e) => setLabel(e.target.value)}
            className="w-full rounded-md bg-zinc-800 px-3 py-2 capitalize"
          >
            {data?.classes.map((c) => (
              <option key={c} value={c}>
                {c} ({data.counts[c] ?? 0})
              </option>
            ))}
          </select>
          <div className="flex gap-2">
            <input
              value={newClass}
              onChange={(e) => setNewClass(e.target.value)}
              onKeyDown={(e) => e.key === "Enter" && createClass()}
              placeholder="Nova classe (ex: prego)"
              className="flex-1 rounded-md bg-zinc-800 px-3 py-2 text-sm"
            />
            <button onClick={createClass} className="rounded-md bg-zinc-700 px-3 text-sm hover:bg-zinc-600">
              Adicionar
            </button>
          </div>
        </section>

        <section className="rounded-lg bg-zinc-900 p-4 space-y-3">
          <h3 className="font-medium">2. Lote de imagens</h3>
          <label
            onDragOver={(e) => {
              e.preventDefault();
              setDragOver(true);
            }}
            onDragLeave={() => setDragOver(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragOver(false);
              addFiles(e.dataTransfer.files);
            }}
            className={`flex h-32 cursor-pointer flex-col items-center justify-center rounded-md border-2 border-dashed text-sm transition ${
              dragOver ? "border-sky-400 bg-sky-400/10" : "border-zinc-700 hover:border-zinc-500"
            }`}
          >
            <span>Arraste as imagens aqui ou clique</span>
            <span className="text-xs text-zinc-500">PNG, JPG, HEIC…</span>
            <input
              type="file"
              multiple
              accept="image/*,.heic,.heif"
              className="hidden"
              onChange={(e) => {
                addFiles(e.target.files);
                e.target.value = "";
              }}
            />
          </label>
          {files.length > 0 && (
            <div className="flex items-center justify-between text-sm">
              <span>{files.length} arquivo(s) selecionado(s)</span>
              <button onClick={() => setFiles([])} className="text-zinc-400 hover:text-zinc-200">
                limpar
              </button>
            </div>
          )}
          <button
            disabled={!files.length || busy}
            onClick={upload}
            className="w-full rounded-md bg-sky-600 py-2 font-medium hover:bg-sky-500 disabled:opacity-40"
          >
            {busy ? "Enviando…" : `Enviar como "${label}"`}
          </button>
        </section>

        <section className="rounded-lg bg-zinc-900 p-4 space-y-2">
          <h3 className="font-medium">ou capturar da câmera</h3>
          <p className="text-xs text-zinc-400">Salva o recorte da ROI atual. Só funciona com a peça válida na ROI.</p>
          <button
            onClick={capture}
            disabled={liveStatus !== "ok"}
            className="w-full rounded-md bg-emerald-700 py-2 font-medium hover:bg-emerald-600 disabled:opacity-40"
          >
            Capturar frame → {label}
          </button>
        </section>

        <section className="rounded-lg border border-red-900/50 bg-zinc-900 p-4 space-y-2">
          <h3 className="font-medium">Limpar dataset</h3>
          <p className="text-xs text-zinc-400">Apaga as imagens definitivamente. As classes continuam existindo.</p>
          <div className="grid grid-cols-2 gap-2">
            <ConfirmButton
              disabled={!data?.counts[label]}
              label={`Limpar "${label}"`}
              confirmLabel={`Apagar ${data?.counts[label] ?? 0}?`}
              onConfirm={() => clearDataset(label)}
            />
            <ConfirmButton
              disabled={total === 0}
              label="Limpar tudo"
              confirmLabel={`Apagar ${total}?`}
              onConfirm={() => clearDataset(null)}
            />
          </div>
        </section>

        {msg && <p className="text-sm text-amber-300">{msg}</p>}

        {results.length > 0 && (
          <section className="rounded-lg bg-zinc-900 p-4 text-xs space-y-1 max-h-60 overflow-auto">
            <h3 className="mb-2 text-sm font-medium">Resultado do envio</h3>
            {results.map((r, i) => (
              <div key={i} className="flex justify-between gap-2">
                <span className="truncate text-zinc-400">{r.file}</span>
                <span className={r.status === "ok" ? "text-emerald-400" : "text-amber-400"}>
                  {r.saved ? STATUS_HINT[r.status] ?? r.status : r.status}
                </span>
              </div>
            ))}
            <p className="pt-2 text-zinc-500">
              Imagens com aviso foram salvas, mas serão ignoradas no treino até a segmentação encontrá-las.
            </p>
          </section>
        )}
      </div>

      <section>
        <div className="mb-3 flex items-baseline justify-between">
          <h3 className="font-medium capitalize">
            {label} <span className="text-sm text-zinc-500">({gallery.length} imagens)</span>
          </h3>
          <div className="flex gap-3 text-xs text-zinc-400">
            {data?.classes.map((c) => (
              <span key={c} className="capitalize">
                {c}: <b className="text-zinc-200">{data.counts[c] ?? 0}</b>
              </span>
            ))}
          </div>
        </div>
        <p className="mb-3 text-xs text-zinc-500">
          Original e como a segmentação atual a vê (o que o treino usa): peça em branco, contorno em verde, furos em
          ciano. Mude a segmentação no Setup e recarregue a aba para comparar.
        </p>
        <div className="grid gap-3 sm:grid-cols-2 2xl:grid-cols-3">
          {gallery.map((g) => (
            <div key={g.file} className="group relative overflow-hidden rounded-md bg-zinc-900">
              <div className="grid grid-cols-2 gap-px bg-zinc-800">
                <figure className="bg-zinc-900">
                  {/* eslint-disable-next-line @next/next/no-img-element */}
                  <img src={API_URL + g.url} alt={g.file} loading="lazy" className="aspect-square w-full object-contain" />
                  <figcaption className="px-2 py-1 text-[11px] text-zinc-500">original</figcaption>
                </figure>
                <figure className="bg-zinc-900">
                  {/* eslint-disable-next-line @next/next/no-img-element */}
                  <img
                    src={API_URL + g.processed_url}
                    alt={`${g.file} processada`}
                    loading="lazy"
                    className="aspect-square w-full object-contain"
                  />
                  <figcaption className="px-2 py-1 text-[11px] text-zinc-500">processada</figcaption>
                </figure>
              </div>
              <div className="flex items-center justify-between gap-2 px-2 py-1.5 text-xs">
                <span className="truncate text-zinc-500" title={g.file}>
                  {g.file}
                </span>
                <span
                  className={`shrink-0 rounded px-1.5 py-0.5 ${
                    g.status === "ok" ? "bg-emerald-900/60 text-emerald-300" : "bg-red-900/60 text-red-300"
                  }`}
                >
                  {g.status === "ok" ? `ok · ${g.holes} ${g.holes === 1 ? "furo" : "furos"}` : STATUS_HINT[g.status] ?? g.status}
                </span>
              </div>
              <button
                onClick={() => removeImage(g.file)}
                className="absolute right-1 top-1 hidden rounded bg-black/70 px-2 py-0.5 text-xs text-red-300 group-hover:block"
              >
                remover
              </button>
            </div>
          ))}
          {gallery.length === 0 && <p className="col-span-full text-sm text-zinc-500">Nenhuma imagem nesta classe.</p>}
        </div>
      </section>
    </div>
  );
}

/** Botão destrutivo de dois cliques: o primeiro arma, o segundo (em até 4s) confirma. */
function ConfirmButton(props: { label: string; confirmLabel: string; onConfirm: () => void; disabled?: boolean }) {
  const [armed, setArmed] = useState(false);
  useEffect(() => {
    if (!armed) return;
    const t = setTimeout(() => setArmed(false), 4000);
    return () => clearTimeout(t);
  }, [armed]);
  return (
    <button
      disabled={props.disabled}
      onClick={() => {
        if (armed) {
          setArmed(false);
          props.onConfirm();
        } else setArmed(true);
      }}
      className={`truncate rounded-md py-2 text-sm font-medium capitalize transition disabled:opacity-40 ${
        armed ? "bg-red-600 text-white hover:bg-red-500" : "bg-zinc-800 text-red-300 hover:bg-zinc-700"
      }`}
    >
      {armed ? props.confirmLabel : props.label}
    </button>
  );
}
