"""Prediction service: load the saved model once, then classify single images or batches."""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np

if __package__:
    from .model import MODELS_DIR, load_artifacts
    from .preprocessing import IMG_SIZE, load_image_for_prediction
else:
    from model import MODELS_DIR, load_artifacts
    from preprocessing import IMG_SIZE, load_image_for_prediction

_CACHE: dict = {}


def get_model(models_dir=MODELS_DIR, reload: bool = False):
    """Lazy-load and cache (model, class_names). Call with reload=True after retraining."""
    key = str(models_dir)
    if reload or key not in _CACHE:
        _CACHE[key] = load_artifacts(models_dir)
    return _CACHE[key]


def pretty_label(raw: str) -> dict:
    crop, _, condition = raw.partition("___")
    clean = lambda s: re.sub(r"\s+", " ", s.replace("_", " ")).strip(" ,")
    condition = clean(condition)
    return {"crop": clean(crop), "condition": condition, "is_healthy": condition.lower() == "healthy"}


def predict(image_source, top_k: int = 3, models_dir=MODELS_DIR) -> dict:
    """Classify ONE image (path, bytes, file-like or PIL image)."""
    model, class_names = get_model(models_dir)
    batch = load_image_for_prediction(image_source, IMG_SIZE)
    probs = model.predict(batch, verbose=0)[0]
    order = np.argsort(probs)[::-1][:top_k]
    best = class_names[int(order[0])]
    return {
        "predicted_class": best,
        **pretty_label(best),
        "confidence": float(probs[order[0]]),
        "top_k": [{"class": class_names[int(i)], "confidence": float(probs[i])} for i in order],
    }


def predict_batch(image_sources: list, models_dir=MODELS_DIR) -> list[dict]:
    model, class_names = get_model(models_dir)
    batch = np.concatenate([load_image_for_prediction(s, IMG_SIZE) for s in image_sources])
    probs = model.predict(batch, verbose=0)
    return [{"predicted_class": class_names[int(p.argmax())], "confidence": float(p.max())} for p in probs]


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python src/prediction.py path/to/leaf.jpg")
    print(predict(Path(sys.argv[1])))
