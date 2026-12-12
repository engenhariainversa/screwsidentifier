"use client";

import type { Config } from "@/lib/api";

type Props = { config: Config; update: (patch: Partial<Config>) => void };

export function SettingsPanel({ config, update }: Props) {
  return (
    <div className="space-y-4 text-sm">
      <Field label="Limiarização">
        <select
          value={config.threshold_mode}
          onChange={(e) => update({ threshold_mode: e.target.value as Config["threshold_mode"] })}
          className="w-full rounded-md bg-zinc-800 px-2 py-1.5"
        >
          <option value="yellow">Fundo amarelo (papel) — recomendado</option>
          <option value="background">Diferença do fundo (cor, qualquer fundo)</option>
          <option value="otsu">Otsu em cinza (automático)</option>
          <option value="fixed">Fixo</option>
          <option value="adaptive">Adaptativo</option>
        </select>
      </Field>
      {config.threshold_mode === "fixed" && (
        <Slider label="Valor do limiar" min={0} max={255} value={config.threshold_value} onChange={(v) => update({ threshold_value: v })} />
      )}
      {!["background", "yellow"].includes(config.threshold_mode) && (
        <Field label="Inverter máscara">
          <select
            value={config.invert}
            onChange={(e) => update({ invert: e.target.value as Config["invert"] })}
            className="w-full rounded-md bg-zinc-800 px-2 py-1.5"
          >
            <option value="auto">Automático (pela borda)</option>
            <option value="off">Não (peça clara, fundo escuro)</option>
            <option value="on">Sim (peça escura, fundo claro)</option>
          </select>
        </Field>
      )}
      <Slider label="Blur (kernel)" min={1} max={21} step={2} value={config.blur} onChange={(v) => update({ blur: v })} />
      <Slider label="Morfologia (kernel)" min={1} max={21} step={2} value={config.morph_kernel} onChange={(v) => update({ morph_kernel: v })} />
      <Slider label="Área mínima (px²)" min={0} max={50000} step={100} value={config.min_area} onChange={(v) => update({ min_area: v })} />
      <Slider label="Margem da borda (px)" min={0} max={30} value={config.border_margin} onChange={(v) => update({ border_margin: v })} />
      <div className="border-t border-zinc-800 pt-4 text-xs uppercase tracking-wide text-zinc-500">Classificação</div>
      <Toggle
        label="Usar tamanho como feature"
        hint="Desligado: classifica só pela forma, sem depender da distância da câmera. Requer retreinar."
        checked={config.use_size_features}
        onChange={(v) => update({ use_size_features: v })}
      />
      <Toggle
        label="Usar cor, textura e frisos"
        hint="Além da silhueta, mede dentro da peça: saturação, brilho, bordas, LBP e periodicidade da rosca. Requer retreinar."
        checked={config.use_appearance_features ?? true}
        onChange={(v) => update({ use_appearance_features: v })}
      />
      <Toggle
        label="Vários objetos na ROI"
        hint="Desligado: só o maior contorno, como no enunciado."
        checked={config.multi_object}
        onChange={(v) => update({ multi_object: v })}
      />
      <Toggle
        label="Rejeitar formas fora do dataset"
        hint="Marca como não identificado o que está longe de todos os exemplos."
        checked={config.novelty_check}
        onChange={(v) => update({ novelty_check: v })}
      />
      {config.novelty_check && (
        <Slider
          label="Tolerância a formas novas (×)"
          min={1}
          max={5}
          step={0.25}
          value={config.novelty_tolerance}
          onChange={(v) => update({ novelty_tolerance: v })}
        />
      )}
      <Slider
        label="Confiança mínima (%)"
        min={0}
        max={100}
        step={5}
        value={Math.round(config.min_confidence * 100)}
        onChange={(v) => update({ min_confidence: v / 100 })}
      />
      <p className="text-xs text-zinc-500">
        ROI atual: x={config.roi.x.toFixed(2)} y={config.roi.y.toFixed(2)} w={config.roi.w.toFixed(2)} h={config.roi.h.toFixed(2)} — arraste
        sobre o vídeo para redefinir.
      </p>
    </div>
  );
}

function Field({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <label className="block space-y-1">
      <span className="text-zinc-400">{label}</span>
      {children}
    </label>
  );
}

function Slider(props: { label: string; min: number; max: number; step?: number; value: number; onChange: (v: number) => void }) {
  return (
    <label className="block space-y-1">
      <span className="flex justify-between text-zinc-400">
        {props.label} <b className="tabular-nums text-zinc-200">{props.value}</b>
      </span>
      <input
        type="range"
        min={props.min}
        max={props.max}
        step={props.step ?? 1}
        value={props.value}
        onChange={(e) => props.onChange(Number(e.target.value))}
        className="w-full accent-sky-500"
      />
    </label>
  );
}

function Toggle(props: { label: string; hint?: string; checked: boolean; onChange: (v: boolean) => void }) {
  return (
    <label className="flex cursor-pointer items-start justify-between gap-3">
      <span>
        <span className="block text-zinc-300">{props.label}</span>
        {props.hint && <span className="block text-xs text-zinc-500">{props.hint}</span>}
      </span>
      <button
        type="button"
        role="switch"
        aria-checked={props.checked}
        onClick={() => props.onChange(!props.checked)}
        className={`relative mt-0.5 h-5 w-9 shrink-0 rounded-full transition ${props.checked ? "bg-sky-600" : "bg-zinc-700"}`}
      >
        <span className={`absolute top-0.5 h-4 w-4 rounded-full bg-white transition-all ${props.checked ? "left-4.5" : "left-0.5"}`} />
      </button>
    </label>
  );
}
