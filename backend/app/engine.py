"""Loop de captura da câmera USB + pipeline por frame."""
from __future__ import annotations

import platform
import threading
import time

import cv2
import numpy as np

from .classifier import ActiveModel, decide
from .config import ConfigStore
from .overlay import ROI_COLOR, describe_detection, draw_label, highlight_contour
from .vision import FEATURE_NAMES, find_part, find_parts, roi_rect, segment

def open_capture(index: int) -> cv2.VideoCapture:
    if platform.system() == "Darwin":
        return cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
    return cv2.VideoCapture(index)


def request_camera_permission(index: int) -> None:
    """Abre/fecha a câmera uma vez na thread principal para disparar o pedido de permissão do macOS."""
    if platform.system() != "Darwin":
        return
    cap = open_capture(index)
    cap.release()


def probe_cameras(max_index: int = 6) -> tuple[list[dict], dict[int, bytes]]:
    """Testa os índices de câmera e devolve (lista, miniaturas JPEG por índice)."""
    found, thumbs = [], {}
    for i in range(max_index):
        cap = open_capture(i)
        if cap.isOpened():
            frame = None
            for _ in range(8):  # descarta os primeiros frames (costumam vir escuros)
                ok, f = cap.read()
                if ok and f is not None:
                    frame = f
            if frame is not None:
                h, w = frame.shape[:2]
                thumb = cv2.resize(frame, (320, int(320 * h / w)), interpolation=cv2.INTER_AREA)
                thumbs[i] = cv2.imencode(".jpg", thumb, [int(cv2.IMWRITE_JPEG_QUALITY), 75])[1].tobytes()
                found.append({"index": i, "width": w, "height": h})
        cap.release()
    return found, thumbs


def detect_objects(frame: np.ndarray, cfg: dict, model: ActiveModel):
    """Passos 2 a 4 num frame: recorta a ROI, segmenta, separa as peças e classifica cada uma.

    Devolve ((x, y, w, h) da ROI em px, recorte da ROI, máscara, objetos), com objetos
    numerados da esquerda para a direita: [{"det": Detection, "id": n, "prediction": {...} | None}].
    Usada pelo loop da webcam e pela rota /api/detect (app mobile).
    """
    x, y, w, h = roi_rect(frame.shape, cfg["roi"])
    roi = frame[y : y + h, x : x + w]
    mask = segment(roi, cfg)
    if cfg.get("multi_object", True):
        dets = find_parts(mask, cfg, roi)
    else:
        single = find_part(mask, cfg, roi)
        dets = [] if single.status == "empty" else [single]
    dets.sort(key=lambda d: (d.bbox[0], d.bbox[1]))  # numeração estável: esquerda → direita

    objects = []
    for i, det in enumerate(dets):
        pred = decide(model.predict(det.features), cfg) if det.features is not None else None
        objects.append({"det": det, "id": i + 1, "prediction": pred})
    return (x, y, w, h), roi, mask, objects


def crop_object(roi: np.ndarray, bbox) -> np.ndarray:
    """Recorte de uma peça com folga (15% do maior lado, no mínimo 12 px), como no dataset."""
    H, W = roi.shape[:2]
    bx, by, bw, bh = bbox
    pad = max(12, int(0.15 * max(bw, bh)))
    x0, y0 = max(bx - pad, 0), max(by - pad, 0)
    x1, y1 = min(bx + bw + pad, W), min(by + bh + pad, H)
    return roi[y0:y1, x0:x1].copy()


def count_labels(objects: list[dict]) -> dict[str, int]:
    """Contagem por classe das peças válidas; as recusadas entram como "nao_identificado".

    O que o modelo reconheceu como "não é peça" (classe outro) fica fora da contagem.
    """
    counts: dict[str, int] = {}
    for o in objects:
        if o["status"] != "ok":
            continue
        p = o["prediction"]
        if p and p.get("not_part"):
            continue
        key = p["label"] if p and p.get("accepted") else "nao_identificado"
        counts[key] = counts.get(key, 0) + 1
    return counts


class Engine:
    def __init__(self, config: ConfigStore, model: ActiveModel):
        self.config = config
        self.model = model
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._reopen = threading.Event()
        self._thread: threading.Thread | None = None
        self._paused = threading.Event()  # usado ao sondar câmeras

        self.frame_id = 0
        self.jpeg: dict[str, bytes | None] = {"annotated": None, "mask": None, "raw": None}
        self.last_roi: np.ndarray | None = None
        self.last_objects: list[dict] = []
        self.result: dict = {"status": "starting"}
        self.camera_error: str | None = None
        self.fps = 0.0
        self.thumbs: dict[int, bytes] = {}

    # ---------- ciclo de vida ----------
    def start(self):
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=3)

    def reopen(self):
        self._reopen.set()

    def probe(self) -> list[dict]:
        """Libera a câmera atual, sonda os índices e retoma."""
        self._paused.set()
        time.sleep(0.4)
        try:
            found, thumbs = probe_cameras()
            with self._lock:
                self.thumbs = thumbs
            return found
        finally:
            self._paused.clear()
            self._reopen.set()

    # ---------- loop ----------
    def _run(self):
        cap: cv2.VideoCapture | None = None
        last = time.perf_counter()
        while not self._stop.is_set():
            if self._paused.is_set():
                if cap is not None:
                    cap.release()
                    cap = None
                time.sleep(0.05)
                continue

            cfg = self.config.get()
            if cap is None or self._reopen.is_set():
                self._reopen.clear()
                if cap is not None:
                    cap.release()
                cap = open_capture(int(cfg["camera_index"]))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(cfg["width"]))
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(cfg["height"]))
                if not cap.isOpened():
                    self._set_error(f"Não foi possível abrir a câmera {cfg['camera_index']}")
                    cap.release()
                    cap = None
                    time.sleep(1.0)
                    continue

            ok, frame = cap.read()
            if not ok or frame is None:
                self._set_error("Falha ao ler frame da câmera")
                cap.release()
                cap = None
                time.sleep(0.5)
                continue

            now = time.perf_counter()
            dt = now - last
            last = now
            self.fps = 0.9 * self.fps + 0.1 * (1.0 / dt) if dt > 0 else self.fps
            self._process(frame, cfg)

        if cap is not None:
            cap.release()

    def _set_error(self, msg: str):
        with self._lock:
            self.camera_error = msg
            self.result = {"status": "camera_error", "error": msg}

    def _process(self, frame: np.ndarray, cfg: dict):
        (x, y, w, h), roi, mask, objects = detect_objects(frame, cfg, self.model)
        has_model = self.model.name is not None

        annotated = frame.copy()  # o retângulo da ROI é desenhado (e editado) pelo front
        mask_vis = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        multi = len(objects) > 1
        for obj in objects:
            det = obj["det"]
            text, color = describe_detection(det.status, obj["prediction"], has_model)
            if multi:
                text = f"#{obj['id']} {text}"
            obj["text"], obj["color"] = text, color
            highlight_contour(annotated, det.contour, det.holes, (x, y), color)
            cv2.drawContours(mask_vis, [det.contour], -1, color, 2)
        for obj in objects:  # rótulos por cima de todos os contornos
            bx, by, _, _ = obj["det"].bbox
            draw_label(annotated, obj["text"], (x + bx, y + by), obj["color"], size=20 if multi else 22)
        if not objects:
            draw_label(annotated, "Nenhuma peça na ROI", (x, y), ROI_COLOR, size=18)

        enc = [int(cv2.IMWRITE_JPEG_QUALITY), 80]
        jpeg_annot = cv2.imencode(".jpg", annotated, enc)[1].tobytes()
        jpeg_mask = cv2.imencode(".jpg", mask_vis, enc)[1].tobytes()
        jpeg_raw = cv2.imencode(".jpg", frame, enc)[1].tobytes()

        def serialize(obj: dict) -> dict:
            det = obj["det"]
            return {
                "id": obj["id"],
                "status": det.status,
                "area": det.area,
                "bbox": det.bbox,
                "holes": len(det.holes),
                "features": dict(zip(FEATURE_NAMES, det.features.tolist())) if det.features is not None else None,
                "prediction": obj["prediction"],
            }

        serialized = [serialize(o) for o in objects]
        valid = [
            o for o in serialized if o["status"] == "ok" and not (o["prediction"] or {}).get("not_part")
        ] or [o for o in serialized if o["status"] == "ok"]
        primary = max(valid or serialized, key=lambda o: o["area"]) if serialized else None
        counts = count_labels(serialized)

        result = {
            # campos do objeto principal (maior peça válida), compatíveis com o modo de um objeto
            "status": primary["status"] if primary else "empty",
            "area": primary["area"] if primary else 0.0,
            "bbox": primary["bbox"] if primary else None,
            "holes": primary["holes"] if primary else 0,
            "features": primary["features"] if primary else None,
            "prediction": primary["prediction"] if primary else None,
            "primary_id": primary["id"] if primary else None,
            "objects": serialized,
            "counts": counts,
            "multi_object": bool(cfg.get("multi_object", True)),
            "roi_px": [x, y, w, h],
            "frame_size": [frame.shape[1], frame.shape[0]],
            "model": self.model.name,
            "fps": round(self.fps, 1),
            "ts": time.time(),
        }

        with self._lock:
            self.camera_error = None
            self.jpeg = {"annotated": jpeg_annot, "mask": jpeg_mask, "raw": jpeg_raw}
            self.last_roi = roi.copy()
            self.last_objects = serialized
            self.result = result
            self.frame_id += 1

    # ---------- leitura ----------
    def snapshot(self) -> tuple[int, dict]:
        with self._lock:
            return self.frame_id, dict(self.result)

    def get_jpeg(self, view: str) -> tuple[int, bytes | None]:
        with self._lock:
            return self.frame_id, self.jpeg.get(view)

    def get_thumb(self, index: int) -> bytes | None:
        with self._lock:
            return self.thumbs.get(index)

    def get_object_crop(self, object_id: int | None = None) -> tuple[np.ndarray | None, str]:
        """Recorte (com folga) de um objeto da ROI atual; sem id, usa o objeto principal.

        Salvar só a peça (e não a ROI inteira) mantém o dataset com um objeto por imagem,
        mesmo quando há várias peças na ROI.
        """
        with self._lock:
            if self.last_roi is None:
                return None, "sem frame"
            objs = self.last_objects
            if object_id is None:
                object_id = self.result.get("primary_id")
            obj = next((o for o in objs if o["id"] == object_id), None)
            if obj is None:
                return None, "empty"
            if obj["status"] != "ok":
                return None, obj["status"]
            return crop_object(self.last_roi, obj["bbox"]), "ok"
