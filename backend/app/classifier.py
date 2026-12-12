"""Treino e inferência: StandardScaler (padronizar) + modelo escolhido."""
from __future__ import annotations

import threading
import time

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from .config import MODELS_DIR
from .vision import APPEARANCE_FEATURES, FEATURE_NAMES

MODEL_LABELS = {
    "knn": "k-NN",
    "svm": "SVM (RBF)",
    "rf": "Random Forest",
    "tree": "Árvore de Decisão",
    "logreg": "Regressão Logística",
    "mlp": "MLP (rede neural)",
}


def make_estimator(name: str, min_class_count: int):
    if name == "knn":
        return KNeighborsClassifier(n_neighbors=max(1, min(5, min_class_count - 1)))
    if name == "svm":
        # calibração fornece probabilidades (substitui o depreciado probability=True)
        return CalibratedClassifierCV(SVC(kernel="rbf", C=10, gamma="scale"), cv=max(2, min(3, min_class_count)), ensemble=False)
    if name == "rf":
        return RandomForestClassifier(n_estimators=200, random_state=42)
    if name == "tree":
        return DecisionTreeClassifier(random_state=42)
    if name == "logreg":
        return LogisticRegression(max_iter=2000)
    if name == "mlp":
        return MLPClassifier(hidden_layer_sizes=(32, 16), solver="lbfgs", max_iter=5000, random_state=42)
    raise ValueError(f"Modelo desconhecido: {name}")


SIZE_FEATURES = {"area", "perimetro", "diametro_equivalente"}


def feature_indices(use_size: bool, use_appearance: bool = True) -> list[int]:
    """Índices das features usadas. Sem tamanho, a classificação só olha a forma
    e fica invariante à distância da câmera (parafuso curto ou longo = parafuso).
    Sem aparência, ignora cor/textura/frisos e usa só a silhueta."""
    return [
        i
        for i, n in enumerate(FEATURE_NAMES)
        if (use_size or n not in SIZE_FEATURES) and (use_appearance or n not in APPEARANCE_FEATURES)
    ]


def train(name: str, X: np.ndarray, y: np.ndarray, use_size: bool = False, use_appearance: bool = True) -> dict:
    idx = feature_indices(use_size, use_appearance)
    X = X[:, idx]
    classes, counts = np.unique(y, return_counts=True)
    if len(classes) < 2:
        raise ValueError("São necessárias pelo menos 2 classes com imagens válidas.")
    min_count = int(counts.min())
    if min_count < 2:
        raise ValueError("Cada classe precisa de pelo menos 2 imagens válidas.")

    pipe = Pipeline([("scaler", StandardScaler()), ("clf", make_estimator(name, min_count))])

    folds = min(5, min_count)
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)
    y_pred = cross_val_predict(pipe, X, y, cv=cv)
    metrics = {
        "accuracy": float(accuracy_score(y, y_pred)),
        "folds": folds,
        "labels": classes.tolist(),
        "confusion_matrix": confusion_matrix(y, y_pred, labels=classes).tolist(),
        "report": classification_report(y, y_pred, labels=classes, output_dict=True, zero_division=0),
        "samples": int(len(y)),
        "per_class": {str(c): int(n) for c, n in zip(classes, counts)},
    }

    pipe.fit(X, y)
    bundle = {
        "novelty": fit_novelty(pipe.named_steps["scaler"].transform(X)),
        "name": name,
        "label": MODEL_LABELS[name],
        "pipeline": pipe,
        "classes": classes.tolist(),
        "feature_names": [FEATURE_NAMES[i] for i in idx],
        "feature_idx": idx,
        "use_size": use_size,
        "use_appearance": use_appearance,
        "metrics": metrics,
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, MODELS_DIR / f"{name}.joblib")
    return describe(bundle)


NOVELTY_FACTOR = 1.25

# Classe reservada para exemplos negativos (case de fone, caneta, dedo...): treina como as outras,
# mas a resposta "outro" significa "não é peça" e não entra na contagem.
NOT_PART = "outro"


def fit_novelty(X_scaled: np.ndarray) -> dict:
    """Guarda as amostras de treino padronizadas e um limiar de distância.

    O limiar é 1.25x o percentil 99 da distância de cada amostra até a vizinha mais próxima
    (leave-one-out), ou seja, o "raio de cobertura" do dataset. Um objeto bem mais longe que isso de tudo o que foi treinado é tratado
    como desconhecido, mesmo que o classificador "chute" uma classe com confiança.
    """
    d = np.linalg.norm(X_scaled[:, None, :] - X_scaled[None, :, :], axis=2)
    np.fill_diagonal(d, np.inf)
    nn = d.min(axis=1)
    threshold = float(max(np.percentile(nn, 99) * NOVELTY_FACTOR, 1e-6))
    return {"X": X_scaled, "threshold": threshold}


def describe(bundle: dict) -> dict:
    out = {k: bundle[k] for k in ("name", "label", "classes", "metrics", "trained_at")}
    out["use_size"] = bundle.get("use_size", True)
    return out


def list_models() -> list[dict]:
    out = []
    for path in sorted(MODELS_DIR.glob("*.joblib")):
        try:
            out.append(describe(joblib.load(path)))
        except Exception:  # arquivo corrompido/incompatível
            continue
    return out


def decide(prediction: dict | None, cfg: dict) -> dict | None:
    """Aplica as regras de aceitação da config: confiança mínima e tolerância a formas novas."""
    if prediction is None:
        return None
    score = prediction.get("novelty_score")
    tol = float(cfg.get("novelty_tolerance", 2.0))
    prediction["novelty_limit"] = tol
    prediction["novel"] = bool(cfg.get("novelty_check", True)) and score is not None and score > tol
    conf = prediction.get("confidence")
    min_conf = float(cfg.get("min_confidence", 0.8))
    prediction["not_part"] = prediction.get("label") == NOT_PART
    prediction["accepted"] = (
        not prediction["novel"] and not prediction["not_part"] and (conf is None or conf >= min_conf)
    )
    return prediction


class ActiveModel:
    """Modelo carregado para inferência em tempo real (thread-safe)."""

    def __init__(self):
        self._lock = threading.Lock()
        self._bundle: dict | None = None

    def load(self, name: str | None) -> dict | None:
        with self._lock:
            if not name:
                self._bundle = None
                return None
            path = MODELS_DIR / f"{name}.joblib"
            if not path.exists():
                self._bundle = None
                return None
            self._bundle = joblib.load(path)
            return describe(self._bundle)

    @property
    def name(self) -> str | None:
        with self._lock:
            return self._bundle["name"] if self._bundle else None

    def predict(self, features: np.ndarray) -> dict | None:
        with self._lock:
            if self._bundle is None:
                return None
            pipe = self._bundle["pipeline"]
            idx = self._bundle.get("feature_idx")
            x = (features[idx] if idx is not None else features).reshape(1, -1)
            label = str(pipe.predict(x)[0])
            probs = {}
            if hasattr(pipe, "predict_proba"):
                try:
                    p = pipe.predict_proba(x)[0]
                    probs = {str(c): float(v) for c, v in zip(pipe.classes_, p)}
                except Exception:
                    probs = {}
            out = {"label": label, "confidence": probs.get(label), "probabilities": probs, "novel": False}
            nov = self._bundle.get("novelty")
            if nov is not None:
                xs = pipe.named_steps["scaler"].transform(x)
                dist = float(np.linalg.norm(nov["X"] - xs, axis=1).min())
                out["novelty_score"] = dist / nov["threshold"]  # > 1 = fora do que foi treinado
                out["novel"] = out["novelty_score"] > 1.0
            return out
