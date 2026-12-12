"use client";

import { useEffect, useRef, useState } from "react";
import { API_URL, WS_URL, type Config, type LiveResult, type Roi } from "@/lib/api";

type Props = {
  config: Config | null;
  onRoiChange: (roi: Roi) => void;
  view: "annotated" | "raw" | "mask";
};

type Handle = "move" | "n" | "s" | "e" | "w" | "ne" | "nw" | "se" | "sw" | "new";
type Drag = { handle: Handle; start: { x: number; y: number }; roi: Roi };

const MIN = 0.03; // tamanho mínimo da ROI (fração do frame)
const clamp = (v: number, lo = 0, hi = 1) => Math.min(Math.max(v, lo), hi);

const HANDLES: { h: Handle; cls: string; cursor: string }[] = [
  { h: "nw", cls: "-left-1.5 -top-1.5", cursor: "nwse-resize" },
  { h: "ne", cls: "-right-1.5 -top-1.5", cursor: "nesw-resize" },
  { h: "sw", cls: "-left-1.5 -bottom-1.5", cursor: "nesw-resize" },
  { h: "se", cls: "-right-1.5 -bottom-1.5", cursor: "nwse-resize" },
  { h: "n", cls: "left-1/2 -top-1.5 -translate-x-1/2", cursor: "ns-resize" },
  { h: "s", cls: "left-1/2 -bottom-1.5 -translate-x-1/2", cursor: "ns-resize" },
  { h: "w", cls: "-left-1.5 top-1/2 -translate-y-1/2", cursor: "ew-resize" },
  { h: "e", cls: "-right-1.5 top-1/2 -translate-y-1/2", cursor: "ew-resize" },
];

function applyDrag(d: Drag, p: { x: number; y: number }): Roi {
  const dx = p.x - d.start.x;
  const dy = p.y - d.start.y;
  const r = d.roi;
  if (d.handle === "move") {
    return { ...r, x: clamp(r.x + dx, 0, 1 - r.w), y: clamp(r.y + dy, 0, 1 - r.h) };
  }
  if (d.handle === "new") {
    const x0 = Math.min(d.start.x, p.x), y0 = Math.min(d.start.y, p.y);
    return { x: x0, y: y0, w: Math.abs(p.x - d.start.x), h: Math.abs(p.y - d.start.y) };
  }
  let left = r.x, top = r.y, right = r.x + r.w, bottom = r.y + r.h;
  if (d.handle.includes("w")) left = clamp(left + dx, 0, right - MIN);
  if (d.handle.includes("e")) right = clamp(right + dx, left + MIN, 1);
  if (d.handle.includes("n")) top = clamp(top + dy, 0, bottom - MIN);
  if (d.handle.includes("s")) bottom = clamp(bottom + dy, top + MIN, 1);
  return { x: left, y: top, w: right - left, h: bottom - top };
}

/** Stream MJPEG do backend + ROI editável (mover, redimensionar ou desenhar nova). */
export function LiveView({ config, onRoiChange, view }: Props) {
  const boxRef = useRef<HTMLDivElement>(null);
  const [drag, setDrag] = useState<Drag | null>(null);
  const [draft, setDraft] = useState<Roi | null>(null);
  const [streamKey, setStreamKey] = useState(0);
  const editable = view !== "mask" && !!config;

  const cam = config?.camera_index ?? 0; // trocar câmera reconecta o stream
  const roi = draft ?? config?.roi ?? null;

  const toNorm = (e: React.PointerEvent) => {
    const r = boxRef.current!.getBoundingClientRect();
    return { x: clamp((e.clientX - r.left) / r.width), y: clamp((e.clientY - r.top) / r.height) };
  };

  const begin = (e: React.PointerEvent, handle: Handle) => {
    if (!editable || !config) return;
    e.stopPropagation();
    e.preventDefault();
    boxRef.current!.setPointerCapture(e.pointerId);
    const p = toNorm(e);
    setDrag({ handle, start: p, roi: handle === "new" ? { x: p.x, y: p.y, w: 0, h: 0 } : config.roi });
  };

  const isNewTooSmall = (r: Roi) => r.w < MIN || r.h < MIN;

  return (
    <div
      ref={boxRef}
      className={`relative w-full touch-none overflow-hidden rounded-lg bg-black select-none ${editable ? "cursor-crosshair" : ""}`}
      onPointerDown={(e) => begin(e, "new")}
      onPointerMove={(e) => {
        if (!drag) return;
        const next = applyDrag(drag, toNorm(e));
        setDraft(next);
        if (drag.handle !== "new" || !isNewTooSmall(next)) onRoiChange(next); // segmentação acompanha ao vivo
      }}
      onPointerUp={() => {
        if (drag && draft && !(drag.handle === "new" && isNewTooSmall(draft))) onRoiChange(draft);
        setDrag(null);
        setDraft(null);
      }}
      onPointerCancel={() => {
        setDrag(null);
        setDraft(null);
      }}
    >
      {/* eslint-disable-next-line @next/next/no-img-element */}
      <img
        key={`${view}-${cam}-${streamKey}`}
        src={`${API_URL}/stream?view=${view}&cam=${cam}&k=${streamKey}`}
        alt="Câmera ao vivo"
        className="pointer-events-none block h-auto w-full"
        onError={() => setTimeout(() => setStreamKey((k) => k + 1), 1500)}
      />

      {editable && roi && (
        <div
          onPointerDown={(e) => begin(e, "move")}
          className={`group absolute border-2 border-yellow-300 ${drag ? "bg-yellow-300/10" : "hover:bg-yellow-300/5"} cursor-move`}
          style={{ left: `${roi.x * 100}%`, top: `${roi.y * 100}%`, width: `${roi.w * 100}%`, height: `${roi.h * 100}%` }}
        >
          <span className="pointer-events-none absolute right-1 top-1 rounded bg-yellow-300 px-1.5 py-0.5 text-[10px] font-semibold text-black opacity-0 transition-opacity group-hover:opacity-100">
            ROI · arraste para mover
          </span>
          {HANDLES.map(({ h, cls, cursor }) => (
            <span
              key={h}
              onPointerDown={(e) => begin(e, h)}
              style={{ cursor }}
              className={`absolute h-3 w-3 rounded-sm border border-black/60 bg-yellow-300 ${cls}`}
            />
          ))}
        </div>
      )}
    </div>
  );
}

export function useLiveResult(onResult?: (r: LiveResult) => void) {
  const cb = useRef(onResult);
  useEffect(() => {
    cb.current = onResult;
  }, [onResult]);

  useEffect(() => {
    let ws: WebSocket | null = null;
    let closed = false;
    let retry: ReturnType<typeof setTimeout>;
    const connect = () => {
      ws = new WebSocket(WS_URL);
      ws.onmessage = (ev) => cb.current?.(JSON.parse(ev.data));
      ws.onclose = () => {
        if (!closed) retry = setTimeout(connect, 1500);
      };
    };
    connect();
    return () => {
      closed = true;
      clearTimeout(retry);
      ws?.close();
    };
  }, []);
}
