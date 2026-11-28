"""One place that defines the sentiment classes.

Teacher models such as `cardiffnlp/twitter-roberta-base-sentiment` return
LABEL_0 / LABEL_1 / LABEL_2 rather than names, and a classifier's raw output
must never be assumed to be 0/1. Every place that touches labels goes through
`normalize_label`, which fails loudly on anything unknown.
"""
from __future__ import annotations

LABELS = ("negative", "neutral", "positive")

# Documented order for both cardiffnlp twitter-roberta sentiment models.
_CARDIFF_IDS = {"label_0": "negative", "label_1": "neutral", "label_2": "positive"}
_ALIASES = {"neg": "negative", "neu": "neutral", "pos": "positive",
            "0": "negative", "1": "neutral", "2": "positive"}


def normalize_label(raw: object) -> str:
    key = str(raw).strip().lower()
    if key in LABELS:
        return key
    if key in _CARDIFF_IDS:
        return _CARDIFF_IDS[key]
    if key in _ALIASES:
        return _ALIASES[key]
    raise ValueError(f"Unknown sentiment label: {raw!r}")
