"""Dataset local: dataset/<classe>/<arquivo>.png"""
from __future__ import annotations

import re
import shutil
import time
import uuid
from pathlib import Path

import cv2
import numpy as np

from .config import DATASET_DIR
from .vision import analyze_image

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}


def slugify(label: str) -> str:
    label = label.strip().lower()
    label = re.sub(r"[^\w\-]+", "_", label, flags=re.UNICODE).strip("_")
    if not label:
        raise ValueError("Classe inválida")
    return label


def class_dir(label: str) -> Path:
    d = DATASET_DIR / slugify(label)
    d.mkdir(parents=True, exist_ok=True)
    return d


def list_images(label: str | None = None) -> list[tuple[str, Path]]:
    if not DATASET_DIR.exists():
        return []
    dirs = [DATASET_DIR / slugify(label)] if label else sorted(p for p in DATASET_DIR.iterdir() if p.is_dir())
    out = []
    for d in dirs:
        if not d.exists():
            continue
        for f in sorted(d.iterdir()):
            if f.suffix.lower() in IMAGE_EXTS:
                out.append((d.name, f))
    return out


def summary() -> dict[str, int]:
    counts: dict[str, int] = {}
    if DATASET_DIR.exists():
        for d in sorted(p for p in DATASET_DIR.iterdir() if p.is_dir()):
            counts[d.name] = sum(1 for f in d.iterdir() if f.suffix.lower() in IMAGE_EXTS)
    return counts


MAX_SIDE = 1280  # fotos de celular são redimensionadas para ficar perto da escala da câmera


def decode_image(data: bytes) -> np.ndarray | None:
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        img = _decode_with_pillow(data)  # HEIC (iPhone) e outros formatos
    if img is None:
        return None
    h, w = img.shape[:2]
    scale = MAX_SIDE / max(h, w)
    if scale < 1:
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return img


def _decode_with_pillow(data: bytes) -> np.ndarray | None:
    try:
        import io

        from PIL import Image, ImageOps
        from pillow_heif import register_heif_opener

        register_heif_opener()
        pil = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
        return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    except Exception:
        return None


def save_image(label: str, img: np.ndarray, prefix: str = "img") -> Path:
    name = f"{prefix}_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}.png"
    path = class_dir(label) / name
    cv2.imwrite(str(path), img)
    return path


def delete_image(label: str, filename: str) -> bool:
    path = DATASET_DIR / slugify(label) / Path(filename).name
    if path.exists() and path.suffix.lower() in IMAGE_EXTS:
        path.unlink()
        return True
    return False


def clear_images(label: str | None = None) -> int:
    """Apaga as imagens (de uma classe ou de todas), mantendo as pastas das classes."""
    removed = 0
    for _, path in list_images(label):
        path.unlink()
        removed += 1
    return removed


def delete_class(label: str) -> None:
    d = DATASET_DIR / slugify(label)
    if d.exists():
        shutil.rmtree(d)


def check_image(img: np.ndarray, cfg: dict) -> str:
    """Status do pipeline nessa imagem (ok | empty | small | cut)."""
    det, _ = analyze_image(img, cfg)
    return det.status


SEGMENTATION_KEYS = ("threshold_mode", "threshold_value", "invert", "blur", "morph_kernel", "min_area", "border_margin")


def segmentation_version(cfg: dict) -> str:
    """Identifica a configuração de segmentação (para o navegador não reaproveitar a imagem antiga)."""
    import hashlib

    raw = "|".join(f"{k}={cfg.get(k)}" for k in SEGMENTATION_KEYS)
    return hashlib.sha1(raw.encode()).hexdigest()[:10]


def render_processed(img: np.ndarray, cfg: dict) -> tuple[np.ndarray, object]:
    """Imagem "processada" de uma amostra: a máscara da segmentação (peça branca, fundo preto)
    com o contorno da peça em verde e os furos em ciano; peça recusada fica em vermelho."""
    det, mask = analyze_image(img, cfg)
    vis = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    vis = (vis * 0.55).astype(np.uint8)  # máscara mais escura, para o contorno aparecer
    if det.contour is not None:
        color = (80, 200, 60) if det.status == "ok" else (60, 60, 230)
        thick = max(2, round(max(img.shape[:2]) / 160))
        cv2.drawContours(vis, [det.contour], -1, color, thick)
        if det.holes:
            cv2.drawContours(vis, det.holes, -1, (230, 200, 40), thick)
    return vis, det


def load_features(cfg: dict) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """Extrai features de todas as imagens do dataset com a config atual."""
    X, y, skipped = [], [], []
    for label, path in list_images():
        img = cv2.imread(str(path))
        if img is None:
            skipped.append({"file": f"{label}/{path.name}", "reason": "ilegível"})
            continue
        det, _ = analyze_image(img, cfg)
        if det.features is None:
            skipped.append({"file": f"{label}/{path.name}", "reason": det.status})
            continue
        X.append(det.features)
        y.append(label)
    return np.array(X), np.array(y), skipped
