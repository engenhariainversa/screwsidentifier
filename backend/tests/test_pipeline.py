"""Testes do pipeline com peças sintéticas (sem câmera)."""
import cv2
import numpy as np
import pytest

from app.classifier import MODEL_LABELS, make_estimator
from app.config import DEFAULTS
from app.vision import analyze_image

CFG = {**DEFAULTS, "min_area": 500}


def canvas():
    img = np.full((400, 400, 3), 40, np.uint8)  # fundo escuro
    return img


def washer(cx=200, cy=200, r=80):
    img = canvas()
    cv2.circle(img, (cx, cy), r, (230, 230, 230), -1)
    cv2.circle(img, (cx, cy), r // 2, (40, 40, 40), -1)
    return img


def nut(cx=200, cy=200, r=80, angle=0.0):
    img = canvas()
    pts = np.array([[cx + r * np.cos(angle + k * np.pi / 3), cy + r * np.sin(angle + k * np.pi / 3)] for k in range(6)], np.int32)
    cv2.fillPoly(img, [pts], (230, 230, 230))
    cv2.circle(img, (cx, cy), r // 2, (40, 40, 40), -1)
    return img


def screw(angle=0.0):
    img = canvas()
    cv2.rectangle(img, (190, 110), (210, 300), (230, 230, 230), -1)  # corpo
    cv2.rectangle(img, (170, 95), (230, 115), (230, 230, 230), -1)  # cabeça
    M = cv2.getRotationMatrix2D((200, 200), np.degrees(angle), 1.0)
    return cv2.warpAffine(img, M, (400, 400), borderValue=(40, 40, 40))


def test_valid_washer_has_one_hole():
    det, _ = analyze_image(washer(), CFG)
    assert det.status == "ok"
    assert len(det.holes) == 1
    assert det.features is not None


def test_light_background_is_inverted_automatically():
    det, _ = analyze_image(255 - washer(), CFG)
    assert det.status == "ok" and len(det.holes) == 1


def test_part_cut_by_roi_border_is_discarded():
    det, _ = analyze_image(washer(cx=370), CFG)
    assert det.status == "cut"


def test_small_part_is_discarded():
    det, _ = analyze_image(washer(r=10), CFG)
    assert det.status == "small"


def test_empty_roi():
    det, _ = analyze_image(canvas(), CFG)
    assert det.status == "empty"


@pytest.mark.parametrize("name", list(MODEL_LABELS))
def test_models_separate_synthetic_classes(name):
    from sklearn.model_selection import cross_val_score
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    rng = np.random.default_rng(0)
    X, y = [], []
    for i in range(12):
        a = rng.uniform(0, np.pi)
        r = int(rng.integers(70, 90))
        for label, img in (("arruela", washer(r=r)), ("porca", nut(r=r, angle=a)), ("parafuso", screw(a))):
            det, _ = analyze_image(img, CFG)
            assert det.features is not None, label
            X.append(det.features)
            y.append(label)
    pipe = Pipeline([("s", StandardScaler()), ("c", make_estimator(name, 12))])
    assert cross_val_score(pipe, np.array(X), np.array(y), cv=4).mean() > 0.9


def test_novelty_rejects_unknown_shape(tmp_path, monkeypatch):
    from app import classifier

    monkeypatch.setattr(classifier, "MODELS_DIR", tmp_path)
    rng = np.random.default_rng(0)
    X, y = [], []
    for _ in range(12):
        a = rng.uniform(0, np.pi)
        r = int(rng.integers(70, 90))
        for label, img in (("arruela", washer(r=r)), ("porca", nut(r=r, angle=a)), ("parafuso", screw(a))):
            X.append(analyze_image(img, CFG)[0].features)
            y.append(label)
    # só forma: nas imagens sintéticas (cores chapadas) cor/textura não têm o que medir
    classifier.train("knn", np.array(X), np.array(y), use_appearance=False)
    model = classifier.ActiveModel()
    model.load("knn")

    known = model.predict(analyze_image(washer(r=80), CFG)[0].features)
    assert known["label"] == "arruela" and not known["novel"]

    tri = canvas()
    cv2.fillPoly(tri, [np.array([[200, 80], [320, 300], [80, 300]], np.int32)], (230, 230, 230))
    unknown = model.predict(analyze_image(tri, CFG)[0].features)
    assert unknown["novel"], unknown


def test_clear_images_keeps_classes(tmp_path, monkeypatch):
    from app import dataset

    monkeypatch.setattr(dataset, "DATASET_DIR", tmp_path)
    for label in ("arruela", "porca"):
        for _ in range(3):
            dataset.save_image(label, washer())
    assert dataset.clear_images("arruela") == 3
    assert dataset.summary() == {"arruela": 0, "porca": 3}
    assert dataset.clear_images() == 3
    assert dataset.summary() == {"arruela": 0, "porca": 0}


def multi_scene():
    """Arruela à esquerda, porca à direita e uma arruela cortada pela borda inferior."""
    img = np.full((400, 700, 3), 40, np.uint8)
    cv2.circle(img, (150, 150), 70, (230, 230, 230), -1)
    cv2.circle(img, (150, 150), 35, (40, 40, 40), -1)
    pts = np.array([[480 + 70 * np.cos(k * np.pi / 3), 160 + 70 * np.sin(k * np.pi / 3)] for k in range(6)], np.int32)
    cv2.fillPoly(img, [pts], (230, 230, 230))
    cv2.circle(img, (480, 160), 30, (40, 40, 40), -1)
    cv2.circle(img, (330, 390), 50, (230, 230, 230), -1)
    return img


def test_find_parts_returns_every_object():
    from app.vision import find_parts, segment

    dets = find_parts(segment(multi_scene(), CFG), CFG)
    assert sorted(d.status for d in dets) == ["cut", "ok", "ok"]
    assert all(len(d.holes) == 1 for d in dets if d.status == "ok")


def test_engine_reports_all_objects_and_crops_each(tmp_path):
    from app.classifier import ActiveModel
    from app.config import ConfigStore
    from app.engine import Engine

    store = ConfigStore(tmp_path / "config.json")
    store.update({"roi": {"x": 0, "y": 0, "w": 1, "h": 1}, "min_area": 500, "multi_object": True})
    eng = Engine(store, ActiveModel())
    eng._process(multi_scene(), store.get())
    _, res = eng.snapshot()
    assert [o["status"] for o in res["objects"]] == ["ok", "cut", "ok"]  # ordenado da esquerda p/ direita
    assert res["status"] == "ok" and res["primary_id"] in (1, 3)
    for oid in (1, 3):
        crop, status = eng.get_object_crop(oid)
        assert status == "ok"
        det, _ = analyze_image(crop, store.get())
        assert det.status == "ok"  # o recorte salvo para o dataset contém a peça inteira
    assert eng.get_object_crop(2) == (None, "cut")

    store.update({"multi_object": False})
    eng._process(multi_scene(), store.get())
    assert len(eng.snapshot()[1]["objects"]) == 1


def yellow_scene_with_grey_nut(noise=True):
    """Porca cinza com o MESMO brilho do fundo amarelo (caso real que falhava no Otsu em cinza)."""
    bg_bgr = np.array([40, 180, 200], np.uint8)  # amarelo
    lum = int(round(0.114 * 40 + 0.587 * 180 + 0.299 * 200))
    img = np.empty((300, 400, 3), np.uint8)
    img[:] = bg_bgr
    pts = np.array([[200 + 60 * np.cos(k * np.pi / 3), 150 + 60 * np.sin(k * np.pi / 3)] for k in range(6)], np.int32)
    cv2.fillPoly(img, [pts], (lum, lum, lum))
    cv2.circle(img, (200, 150), 25, tuple(int(v) for v in bg_bgr), -1)
    if noise:
        img = np.clip(img.astype(np.int16) + np.random.default_rng(0).normal(0, 3, img.shape), 0, 255).astype(np.uint8)
    return img


def test_background_mode_finds_part_with_same_brightness_as_background():
    det, _ = analyze_image(yellow_scene_with_grey_nut(), {**CFG, "threshold_mode": "background"})
    assert det.status == "ok" and len(det.holes) == 1
    det_gray, _ = analyze_image(yellow_scene_with_grey_nut(), {**CFG, "threshold_mode": "otsu"})
    assert not (det_gray.status == "ok" and len(det_gray.holes) == 1)  # em cinza a porca se perde


def test_background_mode_on_empty_noisy_roi_finds_nothing():
    img = np.full((300, 400, 3), (40, 180, 200), np.uint8)
    img = np.clip(img.astype(np.int16) + np.random.default_rng(1).normal(0, 4, img.shape), 0, 255).astype(np.uint8)
    det, _ = analyze_image(img, {**CFG, "threshold_mode": "background"})
    assert det.status in ("empty", "small") and det.area < CFG["min_area"]


def test_shape_only_model_is_scale_invariant(tmp_path, monkeypatch):
    """Treina com peças de um tamanho e reconhece a mesma peça bem maior (câmera mais perto)."""
    from app import classifier

    monkeypatch.setattr(classifier, "MODELS_DIR", tmp_path)
    rng = np.random.default_rng(0)
    X, y = [], []
    for _ in range(10):
        a = rng.uniform(0, np.pi)
        r = int(rng.integers(45, 55))
        for label, img in (("arruela", washer(r=r)), ("porca", nut(r=r, angle=a)), ("parafuso", screw(a))):
            X.append(analyze_image(img, CFG)[0].features)
            y.append(label)
    classifier.train("svm", np.array(X), np.array(y), use_size=False)
    model = classifier.ActiveModel()
    model.load("svm")

    big = cv2.resize(screw(0.7), None, fx=1.6, fy=1.6)[100:540, 100:540]  # parafuso 60% maior
    assert model.predict(analyze_image(big, CFG)[0].features)["label"] == "parafuso"
    assert model.predict(analyze_image(washer(r=110), CFG)[0].features)["label"] == "arruela"


def test_detect_route_returns_normalized_contours_for_the_app(monkeypatch):
    import asyncio
    import io
    import json

    from fastapi import UploadFile

    from app import server

    monkeypatch.setattr(server.config, "get", lambda: {**DEFAULTS, "min_area": 500})
    jpg = cv2.imencode(".jpg", multi_scene())[1].tobytes()
    upload = UploadFile(file=io.BytesIO(jpg), filename="frame.jpg")
    roi = json.dumps({"x": 0, "y": 0, "w": 1, "h": 1})
    res = asyncio.run(server.detect(file=upload, roi=roi))

    assert res["image_size"] == [700, 400]
    assert [o["status"] for o in res["objects"]] == ["ok", "cut", "ok"]
    for o in res["objects"]:
        assert all(0 <= px <= 1 and 0 <= py <= 1 for px, py in o["contour"])
        assert o["color"].startswith("#") and o["text"]
    washer = res["objects"][0]
    assert len(washer["hole_contours"]) == 1
    assert abs(washer["bbox"][0] - 80 / 700) < 0.01  # bbox na imagem inteira, normalizada
    assert res["counts"] == {"nao_identificado": 2}  # sem modelo ativo nas peças válidas
    assert server._parse_roi("lixo") == {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0}


def test_capture_route_saves_the_tapped_part_from_the_app_photo(monkeypatch, tmp_path):
    import asyncio
    import json

    from app import dataset, server

    monkeypatch.setattr(dataset, "DATASET_DIR", tmp_path)
    monkeypatch.setattr(server.config, "get", lambda: {**DEFAULTS, "min_area": 500, "classes": ["arruela"]})
    monkeypatch.setattr(server.config, "update", lambda patch: None)
    jpg = cv2.imencode(".jpg", multi_scene())[1].tobytes()

    class FakeRequest:
        async def body(self):
            return jpg

    roi = json.dumps({"x": 0, "y": 0, "w": 1, "h": 1})
    detected = asyncio.run(server._detect_bytes(jpg, roi))["objects"]
    washer, cut = detected[0], detected[1]

    res = asyncio.run(server.capture_from_photo(FakeRequest(), label="Arruela", roi=roi, bbox=json.dumps(washer["bbox"])))
    saved = cv2.imread(str(tmp_path / "arruela" / res["saved"]))
    assert res["label"] == "arruela" and res["counts"] == {"arruela": 1}
    # o recorte é só a peça tocada (com folga), e o pipeline acha uma arruela válida nele
    assert saved.shape[1] < 700 and saved.shape[0] < 400
    assert analyze_image(saved, {**DEFAULTS, "min_area": 500})[0].status == "ok"

    with pytest.raises(server.HTTPException) as err:
        asyncio.run(server.capture_from_photo(FakeRequest(), label="Arruela", roi=roi, bbox=json.dumps(cut["bbox"])))
    assert err.value.status_code == 409  # peça cortada pela borda não entra no dataset
    with pytest.raises(server.HTTPException):
        asyncio.run(server.capture_from_photo(FakeRequest(), label="Arruela", roi=roi, bbox=json.dumps([0.9, 0.9, 0.05, 0.05])))


def test_yellow_background_mode_keeps_washer_hole_and_ignores_paper_shadow():
    # arruela cinza sobre papel amarelo, com sombra (amarelo escuro) ao lado
    img = np.full((300, 300, 3), (30, 200, 230), np.uint8)  # BGR amarelo
    cv2.ellipse(img, (170, 160), (80, 60), 0, 0, 360, (20, 110, 125), -1)  # sombra no papel
    cv2.circle(img, (150, 150), 70, (150, 150, 150), -1)
    cv2.circle(img, (150, 150), 25, (30, 200, 230), -1)  # furo: papel aparecendo
    cfg = {**DEFAULTS, "threshold_mode": "yellow", "min_area": 500}
    det, _ = analyze_image(img, cfg)
    assert det.status == "ok"
    assert len(det.holes) == 1
    x, y, w, h = det.bbox
    assert abs(w - 140) <= 6 and abs(h - 140) <= 6  # só a arruela, sem a sombra


def test_yellow_background_mode_finds_gold_screw_under_uneven_light():
    # parafuso dourado: quase a cor do papel, só mais escuro e alaranjado; luz em degradê
    hsv = np.zeros((300, 300, 3), np.uint8)
    hsv[..., 0], hsv[..., 1] = 25, 220
    hsv[..., 2] = np.linspace(150, 235, 300, dtype=np.uint8)[None, :]  # papel mais escuro à esquerda
    cv2.line(hsv, (60, 60), (220, 240), (20, 200, 120), 16)  # haste dourada
    cv2.circle(hsv, (225, 245), 14, (19, 190, 135), -1)  # cabeça
    img = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    cfg = {**DEFAULTS, "threshold_mode": "yellow", "min_area": 500}
    det, _ = analyze_image(img, cfg)
    assert det.status == "ok"
    x, y, w, h = det.bbox
    assert abs(x - 52) <= 8 and abs(y - 52) <= 8 and abs(w - 187) <= 10 and abs(h - 207) <= 10


def test_dataset_gallery_lists_segmentation_status_and_serves_processed_image(monkeypatch, tmp_path):
    from app import dataset, server

    monkeypatch.setattr(dataset, "DATASET_DIR", tmp_path)
    monkeypatch.setattr(server, "DATASET_DIR", tmp_path)
    monkeypatch.setattr(server.config, "get", lambda: {**DEFAULTS, "min_area": 500})
    dataset.save_image("arruela", washer(r=90), prefix="cam")

    items = server.list_class_images("arruela")
    assert len(items) == 1
    assert items[0]["status"] == "ok" and items[0]["holes"] == 1
    assert items[0]["processed_url"].endswith(f"?v={dataset.segmentation_version(server.config.get())}")

    res = server.processed_image("arruela", items[0]["file"])
    vis = cv2.imdecode(np.frombuffer(res.body, np.uint8), cv2.IMREAD_COLOR)
    assert res.media_type == "image/png" and vis.shape[:2] == washer(r=90).shape[:2]
    assert (vis[..., 1] > 150).any()  # contorno verde desenhado
    with pytest.raises(server.HTTPException):
        server.processed_image("arruela", "../../config.json")


def test_outro_class_means_not_a_part_and_is_left_out_of_counts():
    from app.classifier import NOT_PART, decide
    from app.engine import count_labels
    from app.overlay import describe_detection

    cfg = {**DEFAULTS, "min_confidence": 0.5}
    other = decide({"label": NOT_PART, "confidence": 0.95, "probabilities": {}}, cfg)
    nut = decide({"label": "porca", "confidence": 0.95, "probabilities": {}}, cfg)
    assert other["not_part"] and not other["accepted"]
    assert nut["accepted"] and not nut["not_part"]
    assert describe_detection("ok", other, True)[0] == "Não é peça"
    objs = [{"status": "ok", "prediction": other}, {"status": "ok", "prediction": nut}]
    assert count_labels(objs) == {"porca": 1}


def test_appearance_features_see_threads_and_material():
    from app.vision import APPEARANCE_FEATURES, FEATURE_NAMES, appearance_features

    def rod(threaded: bool, color=(150, 150, 150)):
        img = np.full((200, 400, 3), (30, 200, 230), np.uint8)
        cv2.rectangle(img, (50, 85), (350, 115), color, -1)
        if threaded:  # frisos: faixas escuras a cada 6 px, e a borda serrilhada
            for x in range(50, 350, 6):
                cv2.line(img, (x, 83), (x, 117), (70, 70, 70), 2)
        mask = cv2.inRange(img, (31, 0, 0), (255, 255, 255))
        contour = max(cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)
        return dict(zip(APPEARANCE_FEATURES, appearance_features(img, contour, [])))

    screw, pin = rod(True), rod(False)
    assert screw["frisos_brilho"] > 2 * pin["frisos_brilho"]
    assert screw["textura_bordas"] > pin["textura_bordas"]
    plastic = rod(False, color=(250, 250, 250))
    assert plastic["cor_brilho_relativo"] > pin["cor_brilho_relativo"]
    assert len(FEATURE_NAMES) == 16 + len(APPEARANCE_FEATURES)


def test_old_model_feature_indices_still_valid_and_appearance_toggle():
    from app.classifier import feature_indices
    from app.vision import APPEARANCE_FEATURES, FEATURE_NAMES

    shape_only = feature_indices(False, use_appearance=False)
    assert all(FEATURE_NAMES[i] not in APPEARANCE_FEATURES for i in shape_only)
    assert max(shape_only) < 16  # modelos antigos (16 features) continuam indexando certo
    assert len(feature_indices(False, True)) == len(shape_only) + len(APPEARANCE_FEATURES)
