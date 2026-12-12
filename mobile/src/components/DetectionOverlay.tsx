import { StyleSheet, Text, View } from 'react-native';
import Svg, { Path, Rect } from 'react-native-svg';

import type { DetectResult } from '../api';
import { type Cover, type Size, polygonPath, toView } from '../geometry';

type Props = {
  view: Size;
  cover: Cover | null;
  roiRect: { x: number; y: number; w: number; h: number };
  result: DetectResult | null;
};

const ROI_COLOR = '#facc15';

/** Desenha a ROI, o contorno de cada peça (com os furos) e a etiqueta, como no vídeo da web. */
export function DetectionOverlay({ view, cover, roiRect, result }: Props) {
  const objects = cover && result ? result.objects : [];
  const multi = objects.length > 1;

  return (
    <View pointerEvents="none" style={StyleSheet.absoluteFill}>
      <Svg width={view.width} height={view.height}>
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
        {cover &&
          objects.map((o) => {
            const d = [o.contour, ...o.hole_contours].map((pts) => polygonPath(cover, pts)).join(' ');
            return (
              <Path
                key={o.id}
                d={d}
                fill={o.color}
                fillOpacity={0.22}
                fillRule="evenodd"
                stroke={o.color}
                strokeWidth={3}
                strokeLinejoin="round"
              />
            );
          })}
      </Svg>

      {cover &&
        objects.map((o) => {
          const [x, y] = toView(cover, [o.bbox[0], o.bbox[1]]);
          const text = multi ? `#${o.id} ${o.text}` : o.text;
          const left = Math.min(Math.max(x, 6), view.width - 220);
          const top = y - 30 < 6 ? y + 4 : y - 30;
          return (
            <View key={o.id} style={[styles.tag, { left, top, backgroundColor: o.color }]}>
              <Text style={styles.tagText} numberOfLines={1}>
                {text}
              </Text>
            </View>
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
