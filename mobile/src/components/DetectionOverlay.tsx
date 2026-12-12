import { useEffect, useMemo, useRef, useState } from 'react';
import { Pressable, StyleSheet, Text, View } from 'react-native';
import Svg, { G, Path, Rect } from 'react-native-svg';

import type { DetectResult, DetectedObject } from '../api';
import { type Cover, type Size, polygonPath, toView } from '../geometry';

type Props = {
  view: Size;
  cover: Cover | null;
  roiRect: { x: number; y: number; w: number; h: number };
  result: DetectResult | null;
  /** Toque numa peça válida (contorno ou etiqueta): abre a tela para salvar no dataset. */
  onSelect?: (object: DetectedObject) => void;
  /** Peça selecionada: fica destacada enquanto a tela de salvar está aberta. */
  selectedId?: number | null;
};

const ROI_COLOR = '#facc15';

/** Caixa em px da tela. */
type Box = { x: number; y: number; w: number; h: number };

function viewBox(cover: Cover, o: DetectedObject): Box {
  const [x0, y0] = toView(cover, [o.bbox[0], o.bbox[1]]);
  const [x1, y1] = toView(cover, [o.bbox[0] + o.bbox[2], o.bbox[1] + o.bbox[3]]);
  return { x: x0, y: y0, w: Math.max(x1 - x0, 1), h: Math.max(y1 - y0, 1) };
}

function iou(a: Box, b: Box) {
  const iw = Math.max(0, Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x));
  const ih = Math.max(0, Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y));
  const inter = iw * ih;
  return inter / (a.w * a.h + b.w * b.h - inter);
}

/** A peça mais provável do frame anterior: a de maior sobreposição, ou a de centro mais perto. */
function match(prev: Box[], t: Box): Box | null {
  let best: Box | null = null;
  let bestScore = 0;
  for (const p of prev) {
    const dist = Math.hypot(p.x + p.w / 2 - (t.x + t.w / 2), p.y + p.h / 2 - (t.y + t.h / 2));
    const near = 1 - dist / Math.max(t.w, t.h); // > 0 quando o centro andou menos que o tamanho da peça
    const score = Math.max(iou(p, t), near * 0.5);
    if (score > bestScore) {
      best = p;
      bestScore = score;
    }
  }
  return bestScore > 0.1 ? best : null;
}

const lerp = (a: Box, b: Box, k: number): Box => ({
  x: a.x + (b.x - a.x) * k,
  y: a.y + (b.y - a.y) * k,
  w: a.w + (b.w - a.w) * k,
  h: a.h + (b.h - a.h) * k,
});

/**
 * Suaviza o contorno entre um resultado e o próximo: em vez de pular, cada peça desliza da
 * posição em que estava até a nova, no tempo que costuma levar até o próximo resultado.
 * O contorno é desenhado na posição nova e movido com uma transformação (translação e escala),
 * porque dois contornos seguidos não têm os mesmos pontos para interpolar.
 */
function useSmoothedBoxes(result: DetectResult | null, cover: Cover | null) {
  const [shown, setShown] = useState<{ result: DetectResult | null; boxes: Box[] }>({ result: null, boxes: [] });
  const current = useRef<Box[]>([]);
  const lastAt = useRef(0);
  const avgInterval = useRef(0);

  useEffect(() => {
    const targets = cover && result ? result.objects.map((o) => viewBox(cover, o)) : [];
    const from = targets.map((t) => match(current.current, t) ?? t);
    const startedAt = performance.now();
    // dura o intervalo médio entre resultados (limitado), para chegar quando o próximo chega.
    // Média, e não o último intervalo: com envios em paralelo, respostas chegam quase juntas.
    if (lastAt.current) {
      const dt = startedAt - lastAt.current;
      avgInterval.current = avgInterval.current ? avgInterval.current + 0.2 * (dt - avgInterval.current) : dt;
    }
    lastAt.current = startedAt;
    const duration = avgInterval.current ? Math.min(Math.max(avgInterval.current, 80), 300) : 0;

    let raf = 0;
    const step = (now: number) => {
      const k = duration ? Math.min((now - startedAt) / duration, 1) : 1;
      const eased = 1 - (1 - k) ** 3;
      const boxes = targets.map((t, i) => lerp(from[i], t, eased));
      current.current = boxes;
      setShown({ result, boxes });
      if (k < 1) raf = requestAnimationFrame(step);
    };
    raf = requestAnimationFrame(step);
    return () => cancelAnimationFrame(raf);
  }, [result, cover]);

  return shown;
}

/** Desenha a ROI, o contorno de cada peça (com os furos) e a etiqueta, como no vídeo da web. */
export function DetectionOverlay({ view, cover, roiRect, result, onSelect, selectedId }: Props) {
  const shown = useSmoothedBoxes(result, cover);
  const objects = useMemo(() => (cover && shown.result ? shown.result.objects : []), [cover, shown.result]);
  // contornos e caixas finais de cada peça (só mudam quando chega um resultado novo)
  const drawn = useMemo(
    () =>
      cover
        ? objects.map((o) => ({
            d: [o.contour, ...o.hole_contours].map((pts) => polygonPath(cover, pts)).join(' '),
            target: viewBox(cover, o),
          }))
        : [],
    [cover, objects],
  );
  const multi = objects.length > 1;

  return (
    <View pointerEvents="box-none" style={StyleSheet.absoluteFill}>
      <Svg width={view.width} height={view.height} pointerEvents="none">
        {/* escurece o que fica fora da ROI */}
        <Path
          d={`M0 0 H${view.width} V${view.height} H0 Z M${roiRect.x} ${roiRect.y} V${roiRect.y + roiRect.h} H${roiRect.x + roiRect.w} V${roiRect.y} Z`}
          fill="rgba(0,0,0,0.35)"
          fillRule="evenodd"
        />
        <Rect
          x={roiRect.x}
          y={roiRect.y}
          width={roiRect.w}
          height={roiRect.h}
          stroke={ROI_COLOR}
          strokeWidth={2}
          strokeDasharray="8 6"
          fill="none"
          rx={6}
        />
        {objects.map((o, i) => {
          const { d, target: t } = drawn[i];
          const cur = shown.boxes[i] ?? t;
          const sx = cur.w / t.w;
          const sy = cur.h / t.h;
          const selected = o.id === selectedId;
          return (
            <G key={o.id} transform={`matrix(${sx} 0 0 ${sy} ${cur.x - t.x * sx} ${cur.y - t.y * sy})`}>
              <Path
                d={d}
                fill={o.color}
                fillOpacity={selected ? 0.45 : 0.22}
                fillRule="evenodd"
                stroke={selected ? '#ffffff' : o.color}
                strokeWidth={selected ? 4 : 3}
                strokeLinejoin="round"
              />
            </G>
          );
        })}
      </Svg>

      {/* áreas de toque sobre cada peça válida (bbox com folga). onPressIn: o overlay redesenha
          ~4x/s e a peça se mexe, o que cancelaria um onPress antes de o dedo subir. */}
      {onSelect &&
        objects.map((o, i) => {
          if (o.status !== 'ok') return null;
          const b = shown.boxes[i] ?? drawn[i].target;
          const pad = 12;
          return (
            <Pressable
              key={`hit-${o.id}`}
              accessibilityRole="button"
              accessibilityLabel={`Salvar peça ${o.id} no dataset`}
              onPressIn={() => onSelect(o)}
              style={{ position: 'absolute', left: b.x - pad, top: b.y - pad, width: b.w + 2 * pad, height: b.h + 2 * pad }}
            />
          );
        })}

      {objects.map((o, i) => {
        const b = shown.boxes[i] ?? drawn[i].target;
        const text = multi ? `#${o.id} ${o.text}` : o.text;
        const left = Math.min(Math.max(b.x, 6), view.width - 220);
        const top = b.y - 30 < 6 ? b.y + 4 : b.y - 30;
        const tappable = !!onSelect && o.status === 'ok';
        return (
          <Pressable
            key={o.id}
            disabled={!tappable}
            onPressIn={() => onSelect?.(o)}
            style={[styles.tag, { left, top, backgroundColor: o.color }]}
          >
            <Text style={styles.tagText} numberOfLines={1}>
              {text}
            </Text>
          </Pressable>
        );
      })}
    </View>
  );
}

const styles = StyleSheet.create({
  tag: {
    position: 'absolute',
    maxWidth: 214,
    paddingHorizontal: 8,
    paddingVertical: 4,
    borderRadius: 6,
  },
  tagText: { color: '#09090b', fontWeight: '700', fontSize: 13 },
});
