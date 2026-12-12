"""Desenho das anotações no frame: ROI, peça destacada e rótulo com acentos."""
from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# BGR
GREEN = (80, 200, 60)
AMBER = (0, 190, 255)
RED = (60, 60, 230)
ORANGE = (0, 140, 255)
CYAN = (220, 200, 0)
GRAY = (170, 165, 160)
ROI_COLOR = (0, 220, 255)
HOLE_COLOR = (255, 160, 0)

FONT_CANDIDATES = [
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/Library/Fonts/Arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
]


@lru_cache(maxsize=4)
def _font(size: int) -> ImageFont.ImageFont:
    for path in FONT_CANDIDATES:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


@lru_cache(maxsize=256)
def _label_patch(text: str, bg: tuple[int, int, int], size: int) -> np.ndarray:
    """Renderiza o texto (com acentos) numa etiqueta BGR, com cache."""
    font = _font(size)
    l, t, r, b = font.getbbox(text)
    pad_x, pad_y = size // 2, size // 3
    w, h = r - l + 2 * pad_x, b - t + 2 * pad_y
    lum = 0.114 * bg[0] + 0.587 * bg[1] + 0.299 * bg[2]
    fg = (0, 0, 0) if lum > 140 else (255, 255, 255)
    img = Image.new("RGB", (w, h), (bg[2], bg[1], bg[0]))
    ImageDraw.Draw(img).text((pad_x - l, pad_y - t), text, font=font, fill=fg)
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def draw_label(frame: np.ndarray, text: str, anchor: tuple[int, int], color: tuple[int, int, int], size: int = 22) -> None:
    """Desenha a etiqueta acima do ponto `anchor` (canto sup. esquerdo do objeto), sempre dentro do frame."""
    patch = _label_patch(text, color, size)
    ph, pw = patch.shape[:2]
    H, W = frame.shape[:2]
    x = int(min(max(anchor[0], 0), max(W - pw, 0)))
    y = anchor[1] - ph - 4
    if y < 0:  # sem espaço acima: coloca logo abaixo do topo do objeto
        y = anchor[1] + 4
    y = int(min(max(y, 0), max(H - ph, 0)))
    frame[y : y + ph, x : x + pw] = patch[: H - y, : W - x]


def highlight_contour(
    frame: np.ndarray,
    contour: np.ndarray,
    holes: list[np.ndarray],
    offset: tuple[int, int],
    color: tuple[int, int, int],
    alpha: float = 0.3,
) -> None:
    """Preenche a peça com cor translúcida (furos vazados) e reforça o contorno."""
    cnt = contour + np.array(offset)
    hs = [h + np.array(offset) for h in holes]
    x, y, w, h = cv2.boundingRect(cnt)
    H, W = frame.shape[:2]
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
    if x1 <= x0 or y1 <= y0:
        return
    mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.drawContours(mask, [cnt - [x0, y0]], -1, 255, -1)
    for hole in hs:
        cv2.drawContours(mask, [hole - [x0, y0]], -1, 0, -1)
    region = frame[y0:y1, x0:x1]
    tint = np.empty_like(region)
    tint[:] = color
    blended = cv2.addWeighted(region, 1 - alpha, tint, alpha, 0)
    region[mask > 0] = blended[mask > 0]

    cv2.drawContours(frame, [cnt], -1, (0, 0, 0), 5)  # sombra para destacar em qualquer fundo
    cv2.drawContours(frame, [cnt], -1, color, 3)
    for hole in hs:
        cv2.drawContours(frame, [hole], -1, HOLE_COLOR, 2)


def describe_detection(status: str, prediction: dict | None, has_model: bool) -> tuple[str, tuple[int, int, int]]:
    """Texto e cor da etiqueta conforme o estado da peça."""
    if status == "cut":
        return "Descartada: cortada pela borda da ROI", RED
    if status == "small":
        return "Descartada: pequena demais", ORANGE
    if status != "ok":
        return "", ROI_COLOR
    if prediction is None:
        return ("Encontrado" if not has_model else "Encontrado, mas não identificado"), CYAN
    if prediction.get("not_part"):
        return "Não é peça", GRAY
    if prediction.get("accepted"):
        conf = prediction.get("confidence")
        pct = f"  {conf * 100:.0f}%" if conf is not None else ""
        return f"{prediction['label'].capitalize()}{pct}", GREEN
    return "Encontrado, mas não identificado", AMBER
