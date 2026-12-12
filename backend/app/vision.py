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
# Features de aparência, medidas na imagem dentro do contorno (não só na silhueta).
APPEARANCE_FEATURES = [
    "cor_saturacao",       # metal é cinza (baixa); plástico colorido/dourado é alta
    "cor_brilho_relativo",  # brilho da peça / brilho do fundo ao redor
    "cor_contraste",        # variação de brilho interna: reflexos de metal são fortes
    "textura_bordas",       # densidade de bordas (Canny) por área: frisos, faces, rosca
    "textura_gradiente",    # intensidade média do gradiente (Sobel), normalizada pelo brilho
    "textura_lbp",          # entropia do histograma LBP: liso (baixa) x texturizado (alta)
    "frisos_brilho",        # periodicidade do brilho ao longo do eixo maior (rosca)
    "frisos_contorno",      # periodicidade da largura ao longo do eixo maior (borda serrilhada)
]
FEATURE_NAMES += APPEARANCE_FEATURES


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


# Papel amarelo em HSV (OpenCV: H 0–179). A faixa de V começa baixa para a sombra da peça
# sobre o papel continuar sendo fundo; metal (cinza, pouca saturação) e peças escuras saem dela.
# Faixa calibrada no dataset (borda das fotos, percentis 2–98): papel em H 18–25 e S ≥ 107
# (fotos do celular), com 1 de folga no matiz e ~7 na saturação.
YELLOW_HUE = (17, 29)
YELLOW_MIN_SAT = 100
YELLOW_MIN_VAL = 60
# Peça dourada/latão tem quase a cor do papel; o que a separa é ser mais escura que o papel em
# volta (V ~0,6–0,75 do papel) e um matiz um pouco mais alaranjado. A luz não é uniforme, então
# o brilho é comparado com o papel da vizinhança, não com um valor fixo.
YELLOW_GOLD_REL_VAL = 0.8   # dourado: mais escuro que isso (fração do brilho do papel vizinho)...
YELLOW_GOLD_HUE_SHIFT = 1.5  # ...e, em algum ponto da região, matiz ao menos isso abaixo do papel
YELLOW_HUE_TOL = 5          # matiz mais longe que isso do papel nunca é papel


def paper_brightness(v: np.ndarray, paper: np.ndarray) -> np.ndarray:
    """Brilho (V) do papel em cada ponto, estimado só pelos pixels de papel.

    Dilatação (máximo local) atravessa peças mais escuras que o papel e ignora sombras; o
    desfoque em seguida deixa a estimativa suave, acompanhando degradês de iluminação.
    """
    k = max(15, (min(v.shape[:2]) // 4) | 1)
    vp = np.where(paper, v, 0).astype(np.float32)
    bg = cv2.dilate(vp, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    return cv2.GaussianBlur(bg, (0, 0), k / 2)


def yellow_background(img_bgr: np.ndarray) -> np.ndarray:
    """Máscara para fundo amarelo conhecido: peça = tudo que não é papel amarelo.

    Mais estável que estimar o fundo pela borda: não depende do que encosta na borda do
    recorte, e o furo da porca/arruela (papel aparecendo) volta a ser fundo. Além da faixa de
    cor, compara o brilho com o papel vizinho e o matiz com o do papel desta imagem, para
    separar peças douradas.
    """
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    yellow = (h >= YELLOW_HUE[0]) & (h <= YELLOW_HUE[1]) & (s >= YELLOW_MIN_SAT) & (v >= YELLOW_MIN_VAL)
    if not yellow.any():
        return np.full(h.shape, 255, np.uint8)
    rel = v.astype(np.float32) / np.maximum(paper_brightness(v, yellow), 1.0)
    bright = yellow & (rel >= 0.9)
    href = float(np.median(h[bright])) if bright.any() else float(np.median(h[yellow]))
    # Sombra escurece o papel mas mantém o matiz; dourado escurece E puxa para o laranja.
    # Histerese: cada região escura conta inteira como peça se tiver algum trecho alaranjado
    # O matiz é ruidoso pixel a pixel no metal: usa a média da vizinhança, só entre pixels
    # amarelos (metal cinza tem matiz sem sentido e puxaria a média para baixo).
    wy = yellow.astype(np.float32)
    hy = cv2.blur(h.astype(np.float32) * wy, (9, 9)) / np.maximum(cv2.blur(wy, (9, 9)), 1e-3)
    dh = np.where(yellow, hy, h.astype(np.float32)) - href
    dark = (yellow & (rel < YELLOW_GOLD_REL_VAL)).astype(np.uint8)
    n, labels = cv2.connectedComponents(dark)
    gold = np.zeros_like(yellow)
    if n > 1:
        seeds = np.unique(labels[(dark > 0) & (dh <= -YELLOW_GOLD_HUE_SHIFT)])
        gold = np.isin(labels, seeds[seeds > 0])
    paper = yellow & ~gold & (np.abs(dh) <= YELLOW_HUE_TOL)
    return (~paper).astype(np.uint8) * 255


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
    if mode == "yellow":
        return _morph(yellow_background(img_bgr), cfg)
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


def _lbp_entropy(gray: np.ndarray, region: np.ndarray) -> float:
    """Entropia (0–1) do histograma de LBP uniforme (8 vizinhos, raio 1) dentro da região."""
    g = gray.astype(np.int16)
    c = g[1:-1, 1:-1]
    offsets = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]
    bits = np.stack([(g[1 + dy : g.shape[0] - 1 + dy, 1 + dx : g.shape[1] - 1 + dx] >= c) for dy, dx in offsets])
    transitions = (bits != np.roll(bits, 1, axis=0)).sum(axis=0)
    ones = bits.sum(axis=0)
    code = np.where(transitions <= 2, ones, 9)  # 0..8 uniformes, 9 = não uniforme
    vals = code[region[1:-1, 1:-1]]
    if vals.size == 0:
        return 0.0
    hist = np.bincount(vals.ravel(), minlength=10).astype(np.float64)
    p = hist[hist > 0] / hist.sum()
    return float(-(p * np.log(p)).sum() / np.log(10))


def _periodicity(profile: np.ndarray) -> float:
    """Força (0–1) do pico periódico de um perfil 1D, em períodos de 3 px até 1/4 do comprimento.

    Tira a tendência (média móvel) para sobrar só a oscilação curta, como a dos frisos da rosca.
    """
    n = len(profile)
    if n < 16:
        return 0.0
    k = max(5, (n // 8) | 1)
    trend = np.convolve(np.pad(profile, k // 2, mode="edge"), np.ones(k) / k, mode="valid")[:n]
    x = (profile - trend) * np.hanning(n)
    power = np.abs(np.fft.rfft(x)) ** 2
    freqs = np.fft.rfftfreq(n)
    band = (freqs >= 4.0 / n) & (freqs <= 1.0 / 3.0)
    total = power[1:].sum()
    if not band.any() or total <= 1e-9:
        return 0.0
    return float(power[band].max() / total)


def _axis_profiles(gray: np.ndarray, region: np.ndarray, contour: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Perfis de brilho médio e de largura ao longo do eixo maior da peça (alinhado na horizontal)."""
    (cx, cy), (rw, rh), ang = cv2.minAreaRect(contour)
    if rw < rh:
        rw, rh, ang = rh, rw, ang + 90
    M = cv2.getRotationMatrix2D((cx, cy), ang, 1.0)
    L, S = int(rw) + 4, int(rh) + 4
    M[0, 2] += L / 2 - cx
    M[1, 2] += S / 2 - cy
    g = cv2.warpAffine(gray, M, (L, S), flags=cv2.INTER_LINEAR)
    m = cv2.warpAffine(region.astype(np.uint8), M, (L, S), flags=cv2.INTER_NEAREST) > 0
    width = m.sum(axis=0).astype(np.float64)
    cols = width > 0
    bright = np.where(cols, (g * m).sum(axis=0) / np.maximum(width, 1), 0.0)
    return bright[cols], width[cols]


def appearance_features(img_bgr: np.ndarray, contour: np.ndarray, holes: list[np.ndarray]) -> np.ndarray:
    """Cor, textura e frisos medidos na imagem, só nos pixels da peça (sem furos e sem a borda)."""
    x, y, w, h = cv2.boundingRect(contour)
    pad = max(6, int(0.1 * max(w, h)))
    H, W = img_bgr.shape[:2]
    x0, y0, x1, y1 = max(x - pad, 0), max(y - pad, 0), min(x + w + pad, W), min(y + h + pad, H)
    crop = img_bgr[y0:y1, x0:x1]
    off = np.array([[x0, y0]])
    full = np.zeros(crop.shape[:2], np.uint8)
    cv2.drawContours(full, [contour - off], -1, 255, -1)
    for hole in holes:
        cv2.drawContours(full, [hole - off], -1, 0, -1)
    # tira 2 px da borda: ali a cor mistura peça e fundo
    inner = cv2.erode(full, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
    if inner.sum() < 30:
        inner = full > 0
    ring = (cv2.dilate(full, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) == 0)

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    s, v = hsv[..., 1].astype(np.float64), hsv[..., 2].astype(np.float64)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    v_in = v[inner]
    v_bg = float(np.median(v[ring])) if ring.any() else 255.0
    sat = float(s[inner].mean() / 255.0)
    bright_rel = float(v_in.mean() / max(v_bg, 1.0))
    contrast = float(v_in.std() / max(v_in.mean(), 1.0))

    edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 40, 120) > 0
    edge_density = float(edges[inner].mean())
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = float(np.sqrt(gx * gx + gy * gy)[inner].mean() / max(float(gray[inner].mean()), 1.0))
    lbp = _lbp_entropy(gray, inner)

    bright, width = _axis_profiles(gray.astype(np.float32), full > 0, contour - off)
    threads_b = _periodicity(bright) if len(bright) else 0.0
    threads_w = _periodicity(width) if len(width) else 0.0
    return np.array([sat, bright_rel, contrast, edge_density, grad, lbp, threads_b, threads_w], dtype=np.float64)


def _contours(mask: np.ndarray):
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if not contours or hierarchy is None:
        return [], None, []
    hierarchy = hierarchy[0]
    outer = [i for i in range(len(contours)) if hierarchy[i][3] == -1]
    return contours, hierarchy, outer


def _evaluate(idx: int, contours, hierarchy, shape: tuple[int, ...], cfg: dict, img: np.ndarray | None = None) -> Detection:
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

    shape_feats = extract_features(contour, holes)
    look = appearance_features(img, contour, holes) if img is not None else np.zeros(len(APPEARANCE_FEATURES))
    det.features = np.concatenate([shape_feats, look])
    return det


def find_part(mask: np.ndarray, cfg: dict, img: np.ndarray | None = None) -> Detection:
    """Modo da atividade: considera só o maior contorno da ROI."""
    contours, hierarchy, outer = _contours(mask)
    if not outer:
        return Detection(status="empty")
    idx = max(outer, key=lambda i: cv2.contourArea(contours[i]))
    return _evaluate(idx, contours, hierarchy, mask.shape, cfg, img)


MAX_OBJECTS = 20


def find_parts(mask: np.ndarray, cfg: dict, img: np.ndarray | None = None) -> list[Detection]:
    """Modo multi-objeto: avalia cada contorno externo relevante (do maior para o menor).

    Contornos menores que 25% da área mínima são tratados como ruído e ignorados;
    entre 25% e 100% aparecem como "pequena demais".
    """
    contours, hierarchy, outer = _contours(mask)
    noise = 0.25 * float(cfg.get("min_area", 1500))
    outer = [i for i in outer if cv2.contourArea(contours[i]) >= noise]
    outer.sort(key=lambda i: cv2.contourArea(contours[i]), reverse=True)
    return [_evaluate(i, contours, hierarchy, mask.shape, cfg, img) for i in outer[:MAX_OBJECTS]]


def analyze_image(img_bgr: np.ndarray, cfg: dict) -> tuple[Detection, np.ndarray]:
    """Analisa uma imagem já recortada (ROI ou foto do dataset)."""
    mask = segment(img_bgr, cfg)
    return find_part(mask, cfg, img_bgr), mask
