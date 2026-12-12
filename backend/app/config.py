"""Configuração persistida em backend/config.json."""
from __future__ import annotations

import json
import threading
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "backend" / "config.json"
DATASET_DIR = ROOT / "dataset"
MODELS_DIR = ROOT / "models"

DEFAULT_CLASSES = ["parafuso", "porca", "arruela"]

DEFAULTS: dict = {
    "camera_index": 0,
    "width": 1280,
    "height": 720,
    # ROI normalizada (0..1) em relação ao frame
    "roi": {"x": 0.25, "y": 0.15, "w": 0.5, "h": 0.7},
    "blur": 5,
    "threshold_mode": "background",  # background | yellow | otsu | fixed | adaptive
    "threshold_value": 127,
    "invert": "auto",  # auto | on | off
    "morph_kernel": 5,
    "min_area": 1500,  # px² dentro da ROI
    "border_margin": 2,  # px de tolerância para considerar "cortada pela borda"
    "min_confidence": 0.8,  # abaixo disso: "objeto detectado, mas não identificado"
    "use_size_features": False,  # área/perímetro/diâmetro dependem da distância da câmera
    "use_appearance_features": True,  # cor, textura e frisos medidos dentro do contorno
    "multi_object": True,  # False = só o maior contorno (como no enunciado)
    "novelty_check": True,  # rejeita formas longe de tudo que há no dataset
    "novelty_tolerance": 2.0,  # 1.0 = rígido; maior = aceita formas mais diferentes
    "active_model": None,
    "classes": DEFAULT_CLASSES,
}


class ConfigStore:
    def __init__(self, path: Path = CONFIG_PATH):
        self.path = path
        self._lock = threading.Lock()
        self._data = deepcopy(DEFAULTS)
        if path.exists():
            try:
                self._data.update(json.loads(path.read_text()))
            except json.JSONDecodeError:
                pass

    def get(self) -> dict:
        with self._lock:
            return deepcopy(self._data)

    def update(self, patch: dict) -> dict:
        with self._lock:
            for key, value in patch.items():
                if key not in DEFAULTS:
                    continue
                if key == "roi" and isinstance(value, dict):
                    roi = {**self._data["roi"], **value}
                    roi = {k: float(min(max(roi[k], 0.0), 1.0)) for k in ("x", "y", "w", "h")}
                    roi["w"] = max(0.02, min(roi["w"], 1.0 - roi["x"]))
                    roi["h"] = max(0.02, min(roi["h"], 1.0 - roi["y"]))
                    self._data["roi"] = roi
                else:
                    self._data[key] = value
            self.path.write_text(json.dumps(self._data, indent=2, ensure_ascii=False))
            return deepcopy(self._data)
