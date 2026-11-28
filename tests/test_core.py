import sys
from pathlib import Path

import pandas as pd
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ytsent.inference import classify_texts  # noqa: E402
from ytsent.labels import normalize_label  # noqa: E402
from ytsent.text import clean_text  # noqa: E402


@pytest.mark.parametrize("raw,expected", [
    ("Check https://youtu.be/abc NOW!!!", "check now!!"),
    ("@someone you're right", "you're right"),
    ("at 12:34 he says #Merdeka", "at he says merdeka"),
    ("Soooooo good &amp; nice", "soo good nice"),
    ("   lots   of   space  ", "lots of space"),
    (None, ""),
])
def test_clean_text(raw, expected):
    assert clean_text(raw) == expected


def test_emoji_kept_as_token():
    assert "emoji_face_with_tears_of_joy" in clean_text("lol 😂")


@pytest.mark.parametrize("raw,expected", [
    ("LABEL_0", "negative"), ("LABEL_1", "neutral"), ("LABEL_2", "positive"),
    ("Positive", "positive"), ("neg", "negative"), (2, "positive"),
])
def test_normalize_label(raw, expected):
    assert normalize_label(raw) == expected


def test_normalize_label_rejects_unknown():
    with pytest.raises(ValueError):
        normalize_label("LABEL_3")


def test_classify_texts_uses_model_classes_not_index_order():
    """Predicted names must come from model.classes_, never from assuming 0/1 output."""
    texts = ["i love it great", "great awesome love", "terrible awful hate",
             "hate this awful", "what time is it", "where is this place"]
    labels = ["positive", "positive", "negative", "negative", "neutral", "neutral"]
    model = Pipeline([("tfidf", TfidfVectorizer()), ("clf", LogisticRegression(C=100))])
    model.fit([clean_text(t) for t in texts], labels)
    out = classify_texts(pd.Series(["love it, great!", "awful, i hate it", "ok", None]), model=model)
    assert list(out["sentiment"][:2]) == ["positive", "negative"]
    assert out["sentiment"].iloc[2] is None  # too short to classify
    assert out["sentiment"].iloc[3] is None
    assert out["confidence"].iloc[0] > 0.33
