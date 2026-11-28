"""Model loading and batch classification, used inside Spark pandas UDFs.

The model is cached at module level, so each Spark Python worker loads the
.joblib file once and reuses it for every micro-batch (no reload per batch).
"""
from __future__ import annotations

import os
import threading

import joblib
import pandas as pd

from ytsent.labels import LABELS, normalize_label
from ytsent.text import clean_text, is_usable

_lock = threading.Lock()
_cache: dict[str, object] = {}


def get_model(path: str | None = None):
    path = path or os.getenv("MODEL_PATH", "/models/sentiment_pipeline.joblib")
    if path not in _cache:
        with _lock:
            if path not in _cache:
                model = joblib.load(path)
                classes = [normalize_label(c) for c in model.classes_]
                if sorted(classes) != sorted(LABELS):
                    raise RuntimeError(f"Model classes {classes} do not match {LABELS}")
                _cache[path] = model
    return _cache[path]


def classify_texts(texts: pd.Series, model=None) -> pd.DataFrame:
    """Return clean_text, sentiment and confidence for each raw comment."""
    model = model if model is not None else get_model()
    cleaned = texts.fillna("").map(clean_text)
    out = pd.DataFrame({
        "clean_text": cleaned,
        "sentiment": pd.Series([None] * len(cleaned), dtype="object", index=cleaned.index),
        "confidence": pd.Series([float("nan")] * len(cleaned), dtype="float64", index=cleaned.index),
    })
    mask = cleaned.map(is_usable)
    if mask.any():
        proba = model.predict_proba(cleaned[mask])
        classes = [normalize_label(c) for c in model.classes_]
        best = proba.argmax(axis=1)
        out.loc[mask, "sentiment"] = [classes[i] for i in best]
        out.loc[mask, "confidence"] = proba.max(axis=1)
    return out
