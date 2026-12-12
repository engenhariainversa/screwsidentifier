"""API HTTP: stream MJPEG, WebSocket de detecções, dataset, treino e config."""
from __future__ import annotations

import asyncio
import json
import time
from contextlib import asynccontextmanager

import cv2
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel

from . import classifier, dataset
from .config import DATASET_DIR, ConfigStore
from .engine import Engine, count_labels, crop_object, detect_objects, request_camera_permission
from .overlay import describe_detection
from .vision import analyze_image

config = ConfigStore()
active_model = classifier.ActiveModel()
engine = Engine(config, active_model)


@asynccontextmanager
async def lifespan(_: FastAPI):
    # No macOS a permissão de câmera precisa ser pedida na thread principal.
    request_camera_permission(config.get()["camera_index"])
    active_model.load(config.get().get("active_model"))
    engine.start()
    yield
    engine.stop()


app = FastAPI(title="Screws Identifier", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"http://(localhost|127\.0\.0\.1)(:\d+)?",
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------- câmera / stream ----------------
@app.get("/stream")
async def stream(view: str = "annotated"):
    if view not in ("annotated", "mask", "raw"):
        raise HTTPException(400, "view deve ser annotated | mask | raw")

    async def gen():
        last_id = -1
        while True:
            fid, jpg = engine.get_jpeg(view)
            if jpg is not None and fid != last_id:
                last_id = fid
                yield b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n"
            await asyncio.sleep(1 / 60)

    return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/api/snapshot.jpg")
def snapshot_jpg(view: str = "annotated"):
    _, jpg = engine.get_jpeg(view)
    if jpg is None:
        raise HTTPException(503, "Sem frame disponível")
    return Response(jpg, media_type="image/jpeg")


@app.websocket("/ws")
async def ws(websocket: WebSocket):
    await websocket.accept()
    last_id = -1
    try:
        while True:
            fid, result = engine.snapshot()
            if fid != last_id or result.get("status") == "camera_error":
                last_id = fid
                await websocket.send_json(result)
            await asyncio.sleep(1 / 15)
    except (WebSocketDisconnect, RuntimeError):
        pass


@app.get("/api/state")
def state():
    return engine.snapshot()[1]


@app.get("/api/cameras")
async def cameras():
    found = await asyncio.to_thread(engine.probe)
    stamp = int(time.time())
    return [{**c, "thumb": f"/api/cameras/{c['index']}/thumb.jpg?t={stamp}"} for c in found]


@app.get("/api/cameras/{index}/thumb.jpg")
def camera_thumb(index: int):
    jpg = engine.get_thumb(index)
    if jpg is None:
        raise HTTPException(404, "Sem miniatura: rode a detecção de câmeras")
    return Response(jpg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


# ---------------- config ----------------
@app.get("/api/config")
def get_config():
    return config.get()


@app.put("/api/config")
def put_config(patch: dict):
    before = config.get()
    after = config.update(patch)
    if any(before[k] != after[k] for k in ("camera_index", "width", "height")):
        engine.reopen()
    return after


# ---------------- dataset ----------------
@app.get("/api/dataset")
def get_dataset():
    cfg = config.get()
    counts = dataset.summary()
    classes = sorted(set(cfg.get("classes", [])) | set(counts))
    return {"classes": classes, "counts": {c: counts.get(c, 0) for c in classes}}


class ClassBody(BaseModel):
    name: str


@app.delete("/api/dataset")
def clear_dataset(label: str | None = None):
    """Limpa as imagens do dataset inteiro ou só de `?label=<classe>`."""
    removed = dataset.clear_images(label)
    return {"removed": removed, **get_dataset()}


@app.post("/api/dataset/classes")
def add_class(body: ClassBody):
    try:
        slug = dataset.slugify(body.name)
    except ValueError as e:
        raise HTTPException(400, str(e))
    cfg = config.get()
    classes = cfg.get("classes", [])
    if slug not in classes:
        config.update({"classes": [*classes, slug]})
    dataset.class_dir(slug)
    return get_dataset()


@app.delete("/api/dataset/classes/{label}")
def remove_class(label: str):
    dataset.delete_class(label)
    cfg = config.get()
    config.update({"classes": [c for c in cfg.get("classes", []) if c != label]})
    return get_dataset()


@app.get("/api/dataset/{label}/images")
def list_class_images(label: str):
    """Imagens da classe, com o resultado da segmentação atual (o mesmo que o treino vê)."""
    cfg = config.get()
    version = dataset.segmentation_version(cfg)
    out = []
    for lbl, p in dataset.list_images(label):
        img = cv2.imread(str(p))
        det = analyze_image(img, cfg)[0] if img is not None else None
        out.append({
            "file": p.name,
            "url": f"/dataset/{lbl}/{p.name}",
            "processed_url": f"/api/dataset/{lbl}/images/{p.name}/processed.png?v={version}",
            "status": det.status if det else "ilegível",
            "holes": len(det.holes) if det and det.status == "ok" else None,
        })
    return out


@app.get("/api/dataset/{label}/images/{filename}/processed.png")
def processed_image(label: str, filename: str):
    """A amostra como a segmentação a vê: máscara com o contorno e os furos desenhados."""
    path = (DATASET_DIR / dataset.slugify(label) / filename).resolve()
    if DATASET_DIR.resolve() not in path.parents or not path.exists():
        raise HTTPException(404)
    img = cv2.imread(str(path))
    if img is None:
        raise HTTPException(415, "Imagem ilegível")
    vis, _ = dataset.render_processed(img, config.get())
    ok, png = cv2.imencode(".png", vis)
    return Response(png.tobytes(), media_type="image/png", headers={"Cache-Control": "public, max-age=3600"})


@app.get("/dataset/{label}/{filename}")
def dataset_file(label: str, filename: str):
    path = (DATASET_DIR / dataset.slugify(label) / filename).resolve()
    if DATASET_DIR.resolve() not in path.parents or not path.exists():
        raise HTTPException(404)
    return FileResponse(path)


@app.delete("/api/dataset/{label}/images/{filename}")
def delete_class_image(label: str, filename: str):
    if not dataset.delete_image(label, filename):
        raise HTTPException(404)
    return {"ok": True}


@app.post("/api/dataset/upload")
async def upload(label: str = Form(...), files: list[UploadFile] = File(...)):
    try:
        slug = dataset.slugify(label)
    except ValueError as e:
        raise HTTPException(400, str(e))
    cfg = config.get()
    results = []
    for f in files:
        data = await f.read()
        img = dataset.decode_image(data)
        if img is None:
            results.append({"file": f.filename, "saved": False, "status": "formato não suportado"})
            continue
        status = dataset.check_image(img, cfg)
        path = dataset.save_image(slug, img, prefix="up")
        results.append({"file": f.filename, "saved": True, "stored_as": path.name, "status": status})
    if slug not in cfg.get("classes", []):
        config.update({"classes": [*cfg.get("classes", []), slug]})
    return {"label": slug, "results": results, "counts": dataset.summary()}


class CaptureBody(BaseModel):
    name: str
    object_id: int | None = None  # id do objeto na ROI (multi-objeto); vazio = objeto principal


@app.post("/api/dataset/capture")
def capture(body: CaptureBody):
    """Salva o recorte de uma peça da ROI atual na classe informada."""
    crop, status = engine.get_object_crop(body.object_id)
    if crop is None:
        raise HTTPException(409, f"Peça não está válida na ROI ({status})")
    path = dataset.save_image(body.name, crop, prefix="cam")
    cfg = config.get()
    slug = dataset.slugify(body.name)
    if slug not in cfg.get("classes", []):
        config.update({"classes": [*cfg.get("classes", []), slug]})
    return {"saved": path.name, "label": slug, "counts": dataset.summary()}


@app.post("/api/analyze")
async def analyze(file: UploadFile = File(...)):
    """Roda o pipeline numa imagem enviada (útil para testar segmentação)."""
    img = dataset.decode_image(await file.read())
    if img is None:
        raise HTTPException(400, "Imagem inválida")
    det, mask = analyze_image(img, config.get())
    pred = classifier.decide(active_model.predict(det.features) if det.features is not None else None, config.get())
    return {"status": det.status, "holes": len(det.holes), "area": det.area, "prediction": pred}


# ---------------- app mobile ----------------
def _parse_roi(raw: str | None) -> dict:
    """ROI normalizada (0..1) enviada pelo app; inválida ou ausente = imagem inteira."""
    try:
        r = json.loads(raw) if raw else {}
        x, y = min(max(float(r["x"]), 0.0), 0.97), min(max(float(r["y"]), 0.0), 0.97)
        w, h = min(max(float(r["w"]), 0.03), 1.0 - x), min(max(float(r["h"]), 0.03), 1.0 - y)
        return {"x": x, "y": y, "w": w, "h": h}
    except (ValueError, KeyError, TypeError):
        return {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0}


def _polygon(contour, offset: tuple[int, int], size: tuple[int, int]) -> list[list[float]]:
    """Contorno simplificado e normalizado (0..1) na imagem inteira, para o app desenhar."""
    eps = 0.004 * cv2.arcLength(contour, True)
    pts = cv2.approxPolyDP(contour, eps, True).reshape(-1, 2)
    W, H = size
    return [[round((px + offset[0]) / W, 4), round((py + offset[1]) / H, 4)] for px, py in pts.tolist()]


def _hex(bgr: tuple[int, int, int]) -> str:
    b, g, r = bgr
    return f"#{r:02x}{g:02x}{b:02x}"


@app.post("/api/detect")
async def detect(file: UploadFile = File(...), roi: str | None = Form(None)):
    """Detecta e classifica as peças de uma foto (app mobile), com o modelo ativo treinado na web.

    A segmentação e os limites (confiança, rejeição) são os mesmos do Setup da web; só a ROI
    vem do app. Os contornos voltam normalizados (0..1) na imagem já redimensionada.
    """
    return await _detect_bytes(await file.read(), roi)


@app.post("/api/detect/raw")
async def detect_raw(request: Request, roi: str | None = None):
    """Mesma detecção, com o JPEG cru no corpo e a ROI (JSON) na query.

    É o formato que o app usa: o fetch do Expo não envia arquivo local em multipart.
    """
    return await _detect_bytes(await request.body(), roi)


async def _detect_bytes(data: bytes, roi: str | None):
    started = time.perf_counter()
    img = dataset.decode_image(data)
    if img is None:
        raise HTTPException(400, "Imagem inválida")
    cfg = {**config.get(), "roi": _parse_roi(roi)}

    (x, y, w, h), _, _, objects = await asyncio.to_thread(detect_objects, img, cfg, active_model)
    size = (img.shape[1], img.shape[0])
    has_model = active_model.name is not None
    out = []
    for obj in objects:
        det, pred = obj["det"], obj["prediction"]
        text, color = describe_detection(det.status, pred, has_model)
        bx, by, bw, bh = det.bbox
        out.append({
            "id": obj["id"],
            "status": det.status,
            "text": text,
            "color": _hex(color),
            "label": pred["label"] if pred else None,
            "confidence": pred.get("confidence") if pred else None,
            "accepted": bool(pred and pred.get("accepted")),
            "holes": len(det.holes),
            "bbox": [round((bx + x) / size[0], 4), round((by + y) / size[1], 4), round(bw / size[0], 4), round(bh / size[1], 4)],
            "contour": _polygon(det.contour, (x, y), size),
            "hole_contours": [_polygon(hc, (x, y), size) for hc in det.holes],
            "prediction": pred,
        })
    return {
        "image_size": list(size),
        "roi": cfg["roi"],
        "objects": out,
        "counts": count_labels(out),
        "model": active_model.name,
        "min_confidence": cfg.get("min_confidence"),
        "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
    }


def _parse_bbox(raw: str | None) -> list[float] | None:
    try:
        box = [float(v) for v in json.loads(raw or "")]
        return box if len(box) == 4 else None
    except (TypeError, ValueError):
        return None


def _iou(a, b) -> float:
    ax1, ay1, bx1, by1 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0.0, min(ax1, bx1) - max(a[0], b[0]))
    ih = max(0.0, min(ay1, by1) - max(a[1], b[1]))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


@app.post("/api/dataset/capture/raw")
async def capture_from_photo(
    request: Request,
    label: str,
    roi: str | None = None,
    bbox: str | None = None,
    object_id: int | None = None,
):
    """Salva no dataset o recorte de uma peça de uma foto do app (JPEG cru no corpo).

    O app manda a mesma foto e a mesma ROI do frame em que a peça foi tocada; a peça é
    reencontrada pela bbox normalizada (maior sobreposição) ou, sem ela, pelo id.
    """
    try:
        slug = dataset.slugify(label)
    except ValueError as e:
        raise HTTPException(400, str(e))
    img = dataset.decode_image(await request.body())
    if img is None:
        raise HTTPException(400, "Imagem inválida")
    cfg = {**config.get(), "roi": _parse_roi(roi)}
    (x, y, _, _), roi_img, _, objects = await asyncio.to_thread(detect_objects, img, cfg, active_model)
    W, H = img.shape[1], img.shape[0]

    target = _parse_bbox(bbox)
    obj = None
    if target:
        def norm(o):
            bx, by, bw, bh = o["det"].bbox
            return [(bx + x) / W, (by + y) / H, bw / W, bh / H]
        scored = [(o, _iou(norm(o), target)) for o in objects]
        best = max(scored, key=lambda t: t[1], default=(None, 0.0))
        obj = best[0] if best[1] >= 0.3 else None
    elif object_id is not None:
        obj = next((o for o in objects if o["id"] == object_id), None)
    if obj is None:
        raise HTTPException(409, "Peça não encontrada na foto")
    if obj["det"].status != "ok":
        raise HTTPException(409, f"Peça não está válida na ROI ({obj['det'].status})")

    path = dataset.save_image(slug, crop_object(roi_img, obj["det"].bbox), prefix="app")
    classes = config.get().get("classes", [])
    if slug not in classes:
        config.update({"classes": [*classes, slug]})
    return {"saved": path.name, "label": slug, "counts": dataset.summary()}


# ---------------- modelos ----------------
@app.get("/api/models")
def models():
    return {
        "available": classifier.MODEL_LABELS,
        "trained": classifier.list_models(),
        "active": active_model.name,
    }


class TrainBody(BaseModel):
    model: str
    activate: bool = True


@app.post("/api/train")
async def train(body: TrainBody):
    if body.model not in classifier.MODEL_LABELS:
        raise HTTPException(400, "Modelo desconhecido")
    cfg = config.get()

    def run():
        X, y, skipped = dataset.load_features(cfg)
        if len(X) == 0:
            raise ValueError("Nenhuma imagem válida no dataset (verifique a segmentação).")
        info = classifier.train(
            body.model,
            X,
            y,
            use_size=bool(cfg.get("use_size_features", False)),
            use_appearance=bool(cfg.get("use_appearance_features", True)),
        )
        return info, skipped

    try:
        info, skipped = await asyncio.to_thread(run)
    except ValueError as e:
        raise HTTPException(400, str(e))
    if body.activate:
        active_model.load(body.model)
        config.update({"active_model": body.model})
    return {**info, "skipped": skipped}


class SelectBody(BaseModel):
    model: str | None


@app.post("/api/models/select")
def select_model(body: SelectBody):
    info = active_model.load(body.model)
    if body.model and info is None:
        raise HTTPException(404, "Modelo não treinado")
    config.update({"active_model": body.model})
    return {"active": active_model.name}
