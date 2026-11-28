"""Weak-label the collected comments with a pretrained transformer (teacher).

The label id -> name mapping is read from the model config and checked by
`normalize_label`, instead of being assumed.

    python scripts/label_comments.py --limit 20000
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ytsent.labels import normalize_label  # noqa: E402

DEFAULT_MODEL = "cardiffnlp/twitter-roberta-base-sentiment-latest"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", default=ROOT / "data" / "comments_raw.csv", type=Path)
    ap.add_argument("--out", default=ROOT / "data" / "comments_labeled.csv", type=Path)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0, help="label only the first N rows (0 = all)")
    args = ap.parse_args()

    df = pd.read_csv(args.inp, dtype=str).dropna(subset=["text"]).drop_duplicates("comment_id")
    if args.limit:
        df = df.head(args.limit)
    texts = df["text"].tolist()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model).to(device).eval()
    id2label = {i: normalize_label(n) for i, n in model.config.id2label.items()}
    print(f"Teacher {args.model} on {device}; id2label = {id2label}")

    torch.set_num_threads(max(1, os.cpu_count() or 1))
    # Sort by length so each batch pads to a similar size (big CPU speed-up),
    # then restore the original order at the end.
    order = sorted(range(len(texts)), key=lambda k: len(texts[k]))
    sorted_texts = [texts[k] for k in order]
    labels_sorted, confs_sorted = [], []
    start = time.time()
    with torch.inference_mode():
        for i in range(0, len(sorted_texts), args.batch_size):
            batch = sorted_texts[i:i + args.batch_size]
            enc = tok(batch, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
            probs = torch.softmax(model(**enc).logits, dim=-1).cpu()
            conf, idx = probs.max(dim=-1)
            labels_sorted += [id2label[int(j)] for j in idx]
            confs_sorted += conf.tolist()
            if (i // args.batch_size) % 20 == 0:
                rate = (i + len(batch)) / (time.time() - start)
                print(f"  {i + len(batch):>7}/{len(texts)}  {rate:6.1f} comments/s")

    labels, confs = [None] * len(texts), [0.0] * len(texts)
    for pos, k in enumerate(order):
        labels[k], confs[k] = labels_sorted[pos], confs_sorted[pos]

    df["label"] = labels
    df["label_confidence"] = [round(c, 4) for c in confs]
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df)} rows -> {args.out}")
    print(df["label"].value_counts(normalize=True).round(3).to_string())


if __name__ == "__main__":
    main()
