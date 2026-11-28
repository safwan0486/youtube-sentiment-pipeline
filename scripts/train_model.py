"""Train and compare sentiment classifiers on the weak-labelled corpus (batch layer).

Design notes:
  * the TF-IDF vectorizer and classifier are saved as ONE sklearn Pipeline, so
    streaming can't pair a model with the wrong vectorizer;
  * cleaning comes from ytsent.text, the same function Spark uses;
  * models are selected by 5-fold CV macro-F1 (fair to the minority class;
    the 20% test set is only used for the final report) and
    trained with class_weight="balanced";
  * a sanity gate refuses to save a model whose predictions collapse onto one
    class.

    python scripts/train_model.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.calibration import CalibratedClassifierCV  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,  # noqa: E402
                             classification_report, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split  # noqa: E402
from sklearn.naive_bayes import ComplementNB, MultinomialNB  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.svm import LinearSVC  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ytsent.labels import LABELS, normalize_label  # noqa: E402
from ytsent.text import clean_text, is_usable  # noqa: E402

SANITY = [
    ("this video is amazing, thank you so much!", "positive"),
    ("i love malaysia, beautiful country 😍", "positive"),
    ("worst video ever, full of lies", "negative"),
    ("this is disgusting and embarrassing", "negative"),
    ("what year was this filmed?", "neutral"),
]


def tfidf() -> TfidfVectorizer:
    return TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.9,
                           max_features=200_000, sublinear_tf=True,
                           token_pattern=r"(?u)\b[\w']+\b")


def candidates() -> dict[str, Pipeline]:
    return {
        "logistic_regression": Pipeline([("tfidf", tfidf()), ("clf", LogisticRegression(
            C=4.0, max_iter=2000, class_weight="balanced"))]),
        "multinomial_nb": Pipeline([("tfidf", tfidf()), ("clf", MultinomialNB(alpha=0.3))]),
        "complement_nb": Pipeline([("tfidf", tfidf()), ("clf", ComplementNB(alpha=0.3))]),
        "linear_svm": Pipeline([("tfidf", tfidf()), ("clf", CalibratedClassifierCV(
            LinearSVC(C=0.5, class_weight="balanced"), cv=3))]),
    }


def load(path: Path, min_conf: float) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"text": str})
    df = df.dropna(subset=["text", "label"])
    df["label"] = df["label"].map(normalize_label)
    if "label_confidence" in df and min_conf > 0:
        df = df[df["label_confidence"].astype(float) >= min_conf]
    df["clean"] = df["text"].map(clean_text)
    df = df[df["clean"].map(is_usable)].drop_duplicates("clean")
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=ROOT / "data" / "comments_labeled.csv", type=Path)
    ap.add_argument("--out", default=ROOT / "models", type=Path)
    ap.add_argument("--min-confidence", type=float, default=0.0,
                    help="drop teacher labels below this confidence")
    ap.add_argument("--cv", type=int, default=5)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    df = load(args.data, args.min_confidence)
    dist = df["label"].value_counts(normalize=True).reindex(LABELS).round(4)
    print(f"{len(df)} usable comments; label distribution:\n{dist.to_string()}\n")

    X_tr, X_te, y_tr, y_te = train_test_split(
        df["clean"], df["label"], test_size=0.2, stratify=df["label"], random_state=42)

    results, fitted = [], {}
    skf = StratifiedKFold(n_splits=args.cv, shuffle=True, random_state=42)
    for name, pipe in candidates().items():
        cv = cross_val_score(pipe, X_tr, y_tr, cv=skf, scoring="f1_macro", n_jobs=-1)
        t0 = time.perf_counter()
        pipe.fit(X_tr, y_tr)
        train_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        pred = pipe.predict(X_te)
        infer_s = time.perf_counter() - t0
        p, r, f, _ = precision_recall_fscore_support(y_te, pred, average="macro", zero_division=0)
        res = {
            "model": name, "accuracy": accuracy_score(y_te, pred),
            "precision_macro": p, "recall_macro": r, "f1_macro": f,
            "f1_weighted": precision_recall_fscore_support(y_te, pred, average="weighted", zero_division=0)[2],
            "cv_f1_macro_mean": cv.mean(), "cv_f1_macro_std": cv.std(),
            "train_seconds": train_s, "inference_comments_per_sec": len(X_te) / infer_s,
        }
        results.append(res)
        fitted[name] = (pipe, pred)
        print(f"{name:20} acc={res['accuracy']:.3f} macroF1={f:.3f} "
              f"cv={cv.mean():.3f}±{cv.std():.3f} train={train_s:.1f}s "
              f"infer={res['inference_comments_per_sec']:,.0f}/s")

    table = pd.DataFrame(results).sort_values("cv_f1_macro_mean", ascending=False)  # select on CV, report on test
    best_name = table.iloc[0]["model"]
    best, best_pred = fitted[best_name]
    print(f"\nBest: {best_name}\n")
    print(classification_report(y_te, best_pred, digits=3))

    # ---- sanity gate -------------------------------------------------------
    pred_dist = pd.Series(best_pred).value_counts(normalize=True).reindex(LABELS).fillna(0)
    if pred_dist.max() > 0.9:
        raise SystemExit(f"Refusing to save: predictions collapse onto one class\n{pred_dist}")
    sanity = [(t, exp, best.predict([clean_text(t)])[0]) for t, exp in SANITY]
    for t, exp, got in sanity:
        print(f"  [{'ok' if exp == got else '!!'}] {got:8} <- {t}")
    if sum(exp == got for _, exp, got in sanity) < 4:
        raise SystemExit("Refusing to save: model fails the sanity sentences")

    # ---- artefacts ---------------------------------------------------------
    joblib.dump(best, args.out / "sentiment_pipeline.joblib", compress=3)
    table.round(4).to_csv(args.out / "model_comparison.csv", index=False)
    meta = {
        "best_model": best_name, "n_train": len(X_tr), "n_test": len(X_te),
        "label_distribution": dist.to_dict(),
        "test_prediction_distribution": pred_dist.round(4).to_dict(),
        "results": table.round(4).to_dict(orient="records"),
        "trained_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    (args.out / "metrics.json").write_text(json.dumps(meta, indent=2))

    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay(confusion_matrix(y_te, best_pred, labels=list(LABELS)),
                           display_labels=LABELS).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Confusion matrix: {best_name}")
    fig.tight_layout()
    fig.savefig(args.out / "confusion_matrix.png", dpi=150)

    metrics = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(metrics))
    w = 0.8 / len(table)
    for i, row in enumerate(table.itertuples()):
        ax.bar(x + i * w, [getattr(row, m) for m in metrics], w, label=row.model)
    ax.set_xticks(x + w * (len(table) - 1) / 2, [m.replace("_", " ") for m in metrics])
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8)
    ax.set_title("Model comparison (held-out 20%)")
    fig.tight_layout()
    fig.savefig(args.out / "model_comparison.png", dpi=150)
    print(f"\nSaved model + metrics to {args.out}")


if __name__ == "__main__":
    main()
