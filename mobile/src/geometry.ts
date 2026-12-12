import type { Point, Roi } from './api';

export type Size = { width: number; height: number };

/**
 * O preview da câmera preenche a tela cortando as sobras ("cover"). Esta transformação leva um
 * ponto normalizado da foto para pixels da tela e vice-versa, assumindo o mesmo enquadramento.
 */
export type Cover = { scale: number; dx: number; dy: number; image: Size };

export function coverTransform(view: Size, image: Size): Cover {
  const scale = Math.max(view.width / image.width, view.height / image.height);
  return {
    scale,
    dx: (view.width - image.width * scale) / 2,
    dy: (view.height - image.height * scale) / 2,
    image,
  };
}

export function toView(c: Cover, [u, v]: Point): Point {
  return [u * c.image.width * c.scale + c.dx, v * c.image.height * c.scale + c.dy];
}

export function toImage(c: Cover, [x, y]: Point): Point {
  return [(x - c.dx) / (c.image.width * c.scale), (y - c.dy) / (c.image.height * c.scale)];
}

const clamp01 = (n: number) => Math.min(Math.max(n, 0), 1);

/** Quadro da ROI na tela (px) convertido para ROI normalizada na foto. */
export function viewRectToRoi(c: Cover, r: { x: number; y: number; w: number; h: number }): Roi {
  const [x0, y0] = toImage(c, [r.x, r.y]).map(clamp01);
  const [x1, y1] = toImage(c, [r.x + r.w, r.y + r.h]).map(clamp01);
  return { x: x0, y: y0, w: Math.max(x1 - x0, 0.03), h: Math.max(y1 - y0, 0.03) };
}

/** Quadro da ROI na tela: largura quase toda, centralizado um pouco acima do meio. */
export function roiViewRect(view: Size) {
  const w = view.width * 0.86;
  const h = Math.min(view.height * 0.52, w * 1.25);
  return { x: (view.width - w) / 2, y: view.height * 0.44 - h / 2, w, h };
}

export function polygonPath(c: Cover, pts: Point[]): string {
  return pts.map((p, i) => `${i ? 'L' : 'M'}${toView(c, p).map((n) => n.toFixed(1)).join(' ')}`).join(' ') + ' Z';
}
