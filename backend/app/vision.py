"""Pipeline de visão: recorte da ROI, segmentação, maior contorno, filtros e features."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

FEATURE_NAMES = [
    "area",
    "perimetro",
    "circularidade",
    "razao_aspecto",
    "extensao",
    "solidez",
    "diametro_equivalente",
    "num_furos",
    "razao_area_furos",
    *[f"hu{i}" for i in range(1, 8)],
]


@dataclass
class Detection:
    status: str  # ok | empty | small | cut
    contour: np.ndarray | None = None  # coordenadas relativas à ROI
    holes: list[np.ndarray] = field(default_factory=list)
    features: np.ndarray | None = None
    area: float = 0.0
    bbox: tuple[int, int, int, int] | None = None  # relativo à ROI


def roi_rect(frame_shape: tuple[int, ...], roi: dict) -> tuple[int, int, int, int]:
    h, w = frame_shape[:2]
    x = int(roi["x"] * w)
    y = int(roi["y"] * h)
    rw = max(2, int(roi["w"] * w))
    rh = max(2, int(roi["h"] * h))
    return x, y, min(rw, w - x), min(rh, h - y)


def crop_roi(frame: np.ndarray, roi: dict) -> np.ndarray:
    x, y, w, h = roi_rect(frame.shape, roi)
    return frame[y : y + h, x : x + w]


def _border(a: np.ndarray) -> np.ndarray:
    return np.concatenate([a[0, :], a[-1, :], a[:, 0], a[:, -1]])


def background_difference(img_bgr: np.ndarray) -> np.ndarray:
    """Máscara pela distância de cor (Lab) até a cor do fundo, estimada pela borda da imagem.

    Pega peças mais claras, mais escuras ou de outra cor que o fundo (ex.: porca prateada
    sobre papel amarelo, que em tons de cinza tem o mesmo brilho do papel).
    """
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    border = _border(lab)
    bg = np.median(border, axis=0)
    dist = np.linalg.norm(lab - bg, axis=2)
    # ruído do fundo por estatística robusta (mediana + MAD): peças tocando a borda não contaminam
    bd = np.linalg.norm(border - bg, axis=1)
    med = float(np.median(bd))
    noise = med + 6.0 * 1.4826 * float(np.median(np.abs(bd - med)))
    peak = float(dist.max())
    if peak <= 0:
        return np.zeros(dist.shape, np.uint8)
    d8 = np.clip(dist * 255.0 / peak, 0, 255).astype(np.uint8)
    otsu, _ = cv2.threshold(d8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # nunca abaixo do ruído do fundo nem de ΔE 12: evita "achar" peças numa ROI vazia
    thr = max(otsu * peak / 255.0, noise, 12.0)
    return (dist > thr).astype(np.uint8) * 255


def segment(img_bgr: np.ndarray, cfg: dict) -> np.ndarray:
    """Retorna máscara binária (peça = 255, fundo = 0)."""
    k = int(cfg.get("blur", 5))
    if k > 1:
        k += (k + 1) % 2  # precisa ser ímpar
        img_bgr = cv2.GaussianBlur(img_bgr, (k, k), 0)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    mode = cfg.get("threshold_mode", "background")
    if mode == "background":
        mask = background_difference(img_bgr)
        return _morph(mask, cfg)
    if mode == "fixed":
        _, mask = cv2.threshold(gray, int(cfg.get("threshold_value", 127)), 255, cv2.THRESH_BINARY)
    elif mode == "adaptive":
        mask = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 5)
    else:
        _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    invert = cfg.get("invert", "auto")
    if invert == "auto":
        # o fundo domina a borda da imagem: se a borda ficou branca, inverte
        if _border(mask).mean() > 127:
            mask = cv2.bitwise_not(mask)
    elif invert == "on":
        mask = cv2.bitwise_not(mask)

    return _morph(mask, cfg)


def _morph(mask: np.ndarray, cfg: dict) -> np.ndarray:
    mk = int(cfg.get("morph_kernel", 5))
    if mk > 1:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (mk, mk))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


def extract_features(contour: np.ndarray, holes: list[np.ndarray]) -> np.ndarray:
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)
    circularity = 4 * math.pi * area / (perimeter**2) if perimeter > 0 else 0.0

    (_, _), (rw, rh), _ = cv2.minAreaRect(contour)  # invariante à rotação
    long_side, short_side = max(rw, rh), min(rw, rh)
    aspect = short_side / long_side if long_side > 0 else 0.0
    extent = area / (rw * rh) if rw * rh > 0 else 0.0

    hull_area = cv2.contourArea(cv2.convexHull(contour))
    solidity = area / hull_area if hull_area > 0 else 0.0
    eq_diam = math.sqrt(4 * area / math.pi)

    holes_area = sum(cv2.contourArea(h) for h in holes)
    hole_ratio = holes_area / area if area > 0 else 0.0

    # Momentos de Hu do contorno externo em escala log. Usa só a magnitude com piso 1e-12:
    # em formas quase simétricas (arruela) os momentos altos ficam ~0 e o log com sinal
    # explode e troca de sinal aleatoriamente, virando ruído para o classificador.
    hu = cv2.HuMoments(cv2.moments(contour)).flatten()
    hu = -np.log10(np.abs(hu) + 1e-12)

    return np.array(
        [area, perimeter, circularity, aspect, extent, solidity, eq_diam, len(holes), hole_ratio, *hu],
        dtype=np.float64,
    )


def _contours(mask: np.ndarray):
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if not contours or hierarchy is None:
        return [], None, []
    hierarchy = hierarchy[0]
    outer = [i for i in range(len(contours)) if hierarchy[i][3] == -1]
    return contours, hierarchy, outer


def _evaluate(idx: int, contours, hierarchy, shape: tuple[int, ...], cfg: dict) -> Detection:
    """Aplica os filtros (pequena / cortada pela borda) e extrai features de um contorno externo."""
    contour = contours[idx]
    area = cv2.contourArea(contour)
    bbox = cv2.boundingRect(contour)
    min_hole = max(20.0, 0.005 * area)
    holes = [
        contours[j]
        for j in range(len(contours))
        if hierarchy[j][3] == idx and cv2.contourArea(contours[j]) >= min_hole
    ]
    det = Detection(status="ok", contour=contour, holes=holes, area=area, bbox=bbox)

    if area < float(cfg.get("min_area", 1500)):
        det.status = "small"
        return det

    m = int(cfg.get("border_margin", 2))
    H, W = shape[:2]
    x, y, w, h = bbox
    if x <= m or y <= m or x + w >= W - m or y + h >= H - m:
        det.status = "cut"
        return det

    det.features = extract_features(contour, holes)
    return det


def find_part(mask: np.ndarray, cfg: dict) -> Detection:
    """Modo da atividade: considera só o maior contorno da ROI."""
    contours, hierarchy, outer = _contours(mask)
    if not outer:
        return Detection(status="empty")
    idx = max(outer, key=lambda i: cv2.contourArea(contours[i]))
    return _evaluate(idx, contours, hierarchy, mask.shape, cfg)


MAX_OBJECTS = 20


def find_parts(mask: np.ndarray, cfg: dict) -> list[Detection]:
    """Modo multi-objeto: avalia cada contorno externo relevante (do maior para o menor).

    Contornos menores que 25% da área mínima são tratados como ruído e ignorados;
    entre 25% e 100% aparecem como "pequena demais".
    """
    contours, hierarchy, outer = _contours(mask)
    noise = 0.25 * float(cfg.get("min_area", 1500))
    outer = [i for i in outer if cv2.contourArea(contours[i]) >= noise]
    outer.sort(key=lambda i: cv2.contourArea(contours[i]), reverse=True)
    return [_evaluate(i, contours, hierarchy, mask.shape, cfg) for i in outer[:MAX_OBJECTS]]


def analyze_image(img_bgr: np.ndarray, cfg: dict) -> tuple[Detection, np.ndarray]:
    """Analisa uma imagem já recortada (ROI ou foto do dataset)."""
    mask = segment(img_bgr, cfg)
    return find_part(mask, cfg), mask
