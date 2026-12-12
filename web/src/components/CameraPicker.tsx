"use client";

import { useEffect, useRef, useState } from "react";
import { API_URL, api, type Camera } from "@/lib/api";

type Props = { value: number | undefined; onChange: (index: number) => void; disabled?: boolean };

/** Dropdown de câmeras com miniatura de cada uma. */
export function CameraPicker({ value, onChange, disabled }: Props) {
  const [open, setOpen] = useState(false);
  const [cameras, setCameras] = useState<Camera[] | null>(null);
  const [probing, setProbing] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [liveTick, setLiveTick] = useState(0);
  const ref = useRef<HTMLDivElement>(null);

  const probe = async () => {
    setProbing(true);
    setError(null);
    try {
      setCameras(await api<Camera[]>("/api/cameras"));
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setProbing(false);
    }
  };

  // fecha ao clicar fora / Esc
  useEffect(() => {
    if (!open) return;
    const onDown = (e: MouseEvent) => ref.current && !ref.current.contains(e.target as Node) && setOpen(false);
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && setOpen(false);
    document.addEventListener("mousedown", onDown);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("mousedown", onDown);
      document.removeEventListener("keydown", onKey);
    };
  }, [open]);

  // miniatura do botão = snapshot da câmera ativa, atualizada a cada 2s
  useEffect(() => {
    const id = setInterval(() => setLiveTick((t) => t + 1), 2000);
    return () => clearInterval(id);
  }, []);

  const current = cameras?.find((c) => c.index === value);

  return (
    <div ref={ref} className="relative">
      <button
        disabled={disabled}
        onClick={() => {
          setOpen((o) => !o);
          if (!cameras && !probing) probe();
        }}
        className="flex items-center gap-2 rounded-md bg-zinc-800 py-1 pl-1 pr-3 text-sm hover:bg-zinc-700 disabled:opacity-50"
      >
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img
          src={`${API_URL}/api/snapshot.jpg?view=raw&t=${liveTick}`}
          alt=""
          className="h-7 w-12 rounded object-cover bg-zinc-900"
        />
        <span>
          #{value ?? 0}
          {current && <span className="ml-1 text-zinc-400">{current.width}×{current.height}</span>}
        </span>
        <span className="text-zinc-500">▾</span>
      </button>

      {open && (
        <div className="absolute right-0 z-20 mt-2 w-[min(90vw,560px)] rounded-lg border border-zinc-800 bg-zinc-900 p-3 shadow-2xl">
          <div className="mb-3 flex items-center justify-between">
            <span className="text-sm font-medium">Escolha a câmera</span>
            <button onClick={probe} disabled={probing} className="rounded bg-zinc-800 px-2 py-1 text-xs hover:bg-zinc-700 disabled:opacity-50">
              {probing ? "Procurando…" : "Atualizar"}
            </button>
          </div>

          {error && <p className="mb-2 text-xs text-red-300">{error}</p>}
          {probing && !cameras && <p className="py-6 text-center text-sm text-zinc-400">Procurando câmeras… (a imagem ao vivo pausa por instantes)</p>}
          {cameras?.length === 0 && <p className="py-6 text-center text-sm text-zinc-400">Nenhuma câmera encontrada.</p>}

          <div className="grid grid-cols-2 gap-3 sm:grid-cols-3">
            {cameras?.map((c) => {
              const active = c.index === value;
              return (
                <button
                  key={c.index}
                  onClick={() => {
                    onChange(c.index);
                    setOpen(false);
                  }}
                  className={`overflow-hidden rounded-md text-left ring-2 transition ${
                    active ? "ring-sky-500" : "ring-transparent hover:ring-zinc-600"
                  }`}
                >
                  {/* eslint-disable-next-line @next/next/no-img-element */}
                  <img src={API_URL + c.thumb} alt={`Câmera ${c.index}`} className="aspect-video w-full bg-black object-cover" />
                  <div className="flex items-center justify-between bg-zinc-800 px-2 py-1.5 text-xs">
                    <span className="font-medium">#{c.index}</span>
                    <span className="text-zinc-400">
                      {c.width}×{c.height}
                    </span>
                    {active && <span className="text-sky-400">ativa</span>}
                  </div>
                </button>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}
