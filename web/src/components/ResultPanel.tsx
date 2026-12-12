"use client";

import { useState } from "react";
import { NOT_PART, STATUS_LABEL, type LiveObject } from "@/lib/api";
import type { StableResult } from "@/lib/useStableResult";

const STATUS_STYLE: Record<string, { dot: string; text: string }> = {
  ok: { dot: "bg-emerald-400", text: "text-emerald-300" },
  small: { dot: "bg-amber-400", text: "text-amber-300" },
  cut: { dot: "bg-red-400", text: "text-red-300" },
  empty: { dot: "bg-zinc-500", text: "text-zinc-400" },
  camera_error: { dot: "bg-red-500", text: "text-red-300" },
  starting: { dot: "bg-zinc-500", text: "text-zinc-400" },
};

const FEATURE_LABEL: Record<string, string> = {
  area: "Área",
  perimetro: "Perímetro",
  circularidade: "Circularidade",
  razao_aspecto: "Razão de aspecto",
  extensao: "Extensão",
  solidez: "Solidez",
  diametro_equivalente: "Diâm. equivalente",
  num_furos: "Furos",
  razao_area_furos: "Área dos furos",
};
const MAIN_FEATURES = Object.keys(FEATURE_LABEL);
const HU = ["hu1", "hu2", "hu3", "hu4", "hu5", "hu6", "hu7"];
const APPEARANCE_LABEL: Record<string, string> = {
  cor_saturacao: "Saturação",
  cor_brilho_relativo: "Brilho / fundo",
  cor_contraste: "Contraste interno",
  textura_bordas: "Densidade de bordas",
  textura_gradiente: "Gradiente",
  textura_lbp: "Entropia LBP",
  frisos_brilho: "Frisos (brilho)",
  frisos_contorno: "Frisos (contorno)",
};

function fmt(key: string, v: number | undefined) {
  if (v === undefined) return "—";
  if (key === "num_furos") return String(Math.round(v));
  if (key === "area" || key === "perimetro" || key === "diametro_equivalente") return Math.round(v).toLocaleString("pt-BR");
  return v.toFixed(3);
}

type Props = {
  result: StableResult | null;
  classes: string[];
  minConfidence: number;
  onTeach: (label: string, objectId: number | null) => Promise<string>;
};

export function ResultPanel({ result, classes, minConfidence, onTeach }: Props) {
  const [selected, setSelected] = useState<number | null>(null);
  const status = result?.status ?? "starting";
  const st = STATUS_STYLE[status] ?? STATUS_STYLE.starting;
  const probs = result?.probabilities ?? {};
  const rows = (Object.keys(probs).length ? Object.keys(probs) : classes).slice().sort();
  const feats = result?.features ?? null;
  const stale = !result?.fresh;
  const hasPred = !!result?.label;
  const lowConf = hasPred && result!.confidence != null && result!.confidence < minConfidence;
  const notPart = hasPred && result!.label === NOT_PART;
  const accepted = hasPred && !result!.novel && !lowConf && !notPart;
  const guess = hasPred ? `${result!.label} (${((result!.confidence ?? 0) * 100).toFixed(0)}%)` : "";
  const reason = result?.novel
    ? `O modelo sugere ${guess}, mas a forma está longe dos exemplos do dataset (distância ${result!.noveltyScore?.toFixed(2) ?? "?"} · limite ${result!.noveltyLimit?.toFixed(2) ?? "?"}). Ensine a peça abaixo ou aumente a tolerância no Setup.`
    : lowConf
      ? `O modelo sugere ${guess}, abaixo da confiança mínima de ${(minConfidence * 100).toFixed(0)}%.`
      : "";

  const objects = result?.objects ?? [];
  const multi = objects.length > 1;
  const validIds = objects.filter((o) => o.status === "ok").map((o) => o.id);
  const teachId = selected != null && validIds.includes(selected) ? selected : (result?.primaryId ?? null);

  return (
    <div className="space-y-4">
      {/* status */}
      <div className="flex h-9 items-center justify-between rounded-lg bg-zinc-900 px-3">
        <span className={`flex items-center gap-2 text-sm ${st.text}`}>
          <span className={`h-2 w-2 rounded-full ${st.dot}`} />
          {STATUS_LABEL[status] ?? status}
        </span>
        <span className="w-16 text-right text-xs tabular-nums text-zinc-500">{result?.fps?.toFixed(0) ?? "–"} fps</span>
      </div>
      {result?.error && <p className="text-xs text-red-300">{result.error}</p>}

      {multi && <ObjectsCard objects={objects} counts={result!.counts} selected={teachId} onSelect={setSelected} />}

      {/* classe */}
      <div className="rounded-lg bg-zinc-900 p-4">
        <p className="text-xs uppercase tracking-wide text-zinc-500">
          {multi && result?.primaryId ? `Objeto principal · #${result.primaryId}` : "Classe"}
        </p>
        <div className="flex min-h-16 flex-col justify-center gap-1">
          {accepted ? (
            <div className="flex items-baseline gap-2">
              <span className="truncate text-3xl font-semibold capitalize">{result!.label}</span>
              {result!.confidence != null && (
                <span className="text-lg tabular-nums text-zinc-400">{(result!.confidence * 100).toFixed(0)}%</span>
              )}
            </div>
          ) : notPart ? (
            <>
              <span className="text-base font-medium text-zinc-300">Não é uma peça</span>
              <span className="text-xs text-zinc-400">
                Parecido com os exemplos da classe &quot;{NOT_PART}&quot; ({((result!.confidence ?? 0) * 100).toFixed(0)}%).
              </span>
            </>
          ) : hasPred ? (
            <>
              <span className="text-base font-medium text-amber-300">Objeto detectado, mas não identificado</span>
              <span className="text-xs text-zinc-400">{reason}</span>
            </>
          ) : (
            <span className="text-sm text-zinc-500">
              {!result?.model ? "Nenhum modelo ativo — treine na aba Treino" : "Aguardando peça válida na ROI…"}
            </span>
          )}
        </div>
        <div className="mt-3 space-y-2">
          {rows.map((label) => {
            const p = probs[label] ?? 0;
            const top = accepted && label === result?.label;
            return (
              <div key={label} className="flex items-center gap-2 text-xs">
                <span className={`w-20 truncate capitalize ${top ? "text-zinc-100" : "text-zinc-400"}`}>{label}</span>
                <div className="h-2 flex-1 overflow-hidden rounded bg-zinc-800">
                  <div
                    className={`h-2 rounded transition-[width] duration-300 ${top ? "bg-sky-500" : "bg-zinc-600"}`}
                    style={{ width: `${p * 100}%` }}
                  />
                </div>
                <span className="w-10 text-right tabular-nums text-zinc-400">{(p * 100).toFixed(0)}%</span>
              </div>
            );
          })}
        </div>
      </div>

      {validIds.length > 0 && (
        <TeachCard
          classes={classes}
          objectId={multi ? teachId : null}
          highlight={hasPred && !accepted}
          onTeach={(label) => onTeach(label, multi ? teachId : null)}
        />
      )}

      {/* features */}
      <div className="rounded-lg bg-zinc-900 p-4">
        <div className="mb-2 flex items-center justify-between">
          <p className="text-xs uppercase tracking-wide text-zinc-500">Features</p>
          <span className="text-[11px] text-zinc-500">{feats ? (stale ? "última leitura" : "ao vivo") : ""}</span>
        </div>
        <dl className={`grid grid-cols-2 gap-x-4 gap-y-1.5 text-xs transition-opacity ${stale ? "opacity-50" : ""}`}>
          {MAIN_FEATURES.map((k) => (
            <div key={k} className="flex justify-between gap-2">
              <dt className="truncate text-zinc-400">{FEATURE_LABEL[k]}</dt>
              <dd className="tabular-nums">{fmt(k, feats?.[k])}</dd>
            </div>
          ))}
        </dl>
        <details className="mt-3 text-xs">
          <summary className="cursor-pointer text-zinc-500 hover:text-zinc-300">Cor, textura e frisos</summary>
          <dl className={`mt-2 grid grid-cols-2 gap-x-4 gap-y-1.5 ${stale ? "opacity-50" : ""}`}>
            {Object.entries(APPEARANCE_LABEL).map(([k, label]) => (
              <div key={k} className="flex justify-between gap-2">
                <dt className="truncate text-zinc-400">{label}</dt>
                <dd className="tabular-nums">{fmt(k, feats?.[k])}</dd>
              </div>
            ))}
          </dl>
        </details>
        <details className="mt-3 text-xs">
          <summary className="cursor-pointer text-zinc-500 hover:text-zinc-300">Momentos de Hu</summary>
          <dl className={`mt-2 grid grid-cols-2 gap-x-4 gap-y-1.5 ${stale ? "opacity-50" : ""}`}>
            {HU.map((k) => (
              <div key={k} className="flex justify-between gap-2">
                <dt className="text-zinc-400">{k}</dt>
                <dd className="tabular-nums">{fmt(k, feats?.[k])}</dd>
              </div>
            ))}
          </dl>
        </details>
      </div>
    </div>
  );
}

const OBJ_STYLE = (o: LiveObject) => {
  if (o.status === "cut") return { dot: "bg-red-400", text: "Cortada pela borda" };
  if (o.status === "small") return { dot: "bg-orange-400", text: "Pequena demais" };
  const p = o.prediction;
  if (!p) return { dot: "bg-cyan-400", text: "Encontrado" };
  if (p.not_part) return { dot: "bg-zinc-400", text: "Não é peça" };
  if (p.accepted) return { dot: "bg-emerald-400", text: p.label, conf: p.confidence };
  return { dot: "bg-amber-400", text: "Não identificado" };
};

function ObjectsCard(props: {
  objects: LiveObject[];
  counts: Record<string, number>;
  selected: number | null;
  onSelect: (id: number) => void;
}) {
  const chips = Object.entries(props.counts).sort((a, b) => b[1] - a[1]);
  return (
    <div className="rounded-lg bg-zinc-900 p-4">
      <div className="mb-3 flex items-baseline justify-between">
        <p className="text-xs uppercase tracking-wide text-zinc-500">Objetos na ROI</p>
        <span className="text-xs text-zinc-500">{props.objects.length} encontrados</span>
      </div>
      {chips.length > 0 && (
        <div className="mb-3 flex flex-wrap gap-1.5">
          {chips.map(([k, n]) => (
            <span
              key={k}
              className={`rounded-full px-2 py-0.5 text-xs capitalize ${
                k === "nao_identificado" ? "bg-amber-500/15 text-amber-300" : "bg-emerald-500/15 text-emerald-300"
              }`}
            >
              {n}× {k === "nao_identificado" ? "não identificado" : k}
            </span>
          ))}
        </div>
      )}
      <ul className="space-y-1">
        {props.objects.map((o) => {
          const st = OBJ_STYLE(o);
          const selectable = o.status === "ok";
          const active = selectable && props.selected === o.id;
          return (
            <li key={o.id}>
              <button
                disabled={!selectable}
                onClick={() => props.onSelect(o.id)}
                className={`flex w-full items-center gap-2 rounded-md px-2 py-1.5 text-left text-sm ${
                  active ? "bg-zinc-800 ring-1 ring-sky-500" : selectable ? "hover:bg-zinc-800" : "opacity-60"
                }`}
              >
                <span className="w-6 text-xs tabular-nums text-zinc-500">#{o.id}</span>
                <span className={`h-2 w-2 rounded-full ${st.dot}`} />
                <span className="flex-1 truncate capitalize">{st.text}</span>
                {"conf" in st && st.conf != null && (
                  <span className="text-xs tabular-nums text-zinc-400">{(st.conf * 100).toFixed(0)}%</span>
                )}
              </button>
            </li>
          );
        })}
      </ul>
      <p className="mt-2 text-[11px] text-zinc-500">Clique num objeto para escolher qual ensinar.</p>
    </div>
  );
}

function TeachCard(props: {
  classes: string[];
  objectId: number | null;
  highlight: boolean;
  onTeach: (label: string) => Promise<string>;
}) {
  const [msg, setMsg] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  return (
    <div className={`rounded-lg bg-zinc-900 p-4 ${props.highlight ? "ring-1 ring-amber-500/50" : ""}`}>
      <p className="mb-2 text-xs uppercase tracking-wide text-zinc-500">
        Ensinar: {props.objectId ? `o objeto #${props.objectId}` : "esta peça"} é…
      </p>
      <div className="flex flex-wrap gap-1.5">
        {props.classes.map((c) => (
          <button
            key={c}
            disabled={busy}
            onClick={async () => {
              setBusy(true);
              try {
                setMsg(await props.onTeach(c));
              } catch (e) {
                setMsg((e as Error).message);
              } finally {
                setBusy(false);
              }
            }}
            className="rounded-md bg-zinc-800 px-3 py-1.5 text-sm capitalize hover:bg-zinc-700 disabled:opacity-50"
          >
            {c}
          </button>
        ))}
      </div>
      <p className="mt-2 h-4 text-[11px] text-zinc-400">{msg ?? "Salva o recorte da peça no dataset. Depois, treine de novo."}</p>
    </div>
  );
}
