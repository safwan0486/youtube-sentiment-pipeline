"""Text cleaning shared by training and streaming inference."""
from __future__ import annotations

import html
import re

try:
    import emoji  # turns 😂 into ":face_with_tears_of_joy:" so the signal survives
except ImportError:  # pragma: no cover - optional dependency
    emoji = None

MIN_CLEAN_LENGTH = 3

_URL = re.compile(r"https?://\S+|www\.\S+")
_MENTION = re.compile(r"@[\w.\-]+")
_TIMESTAMP = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\b")  # "12:34" video timestamps
_HASHTAG = re.compile(r"#(\w+)")
_EMOJI_NAME = re.compile(r":([a-z0-9_&\-]+):")
_REPEAT = re.compile(r"(.)\1{2,}")  # "sooooo" -> "soo"
_NON_TEXT = re.compile(r"[^a-z0-9_\s.,!?']")
_SPACES = re.compile(r"\s+")


def clean_text(text: object) -> str:
    """Normalise a raw YouTube comment.

    Emojis are converted to word tokens instead of being deleted, because
    they carry a lot of the sentiment in comments.
    """
    if text is None:
        return ""
    s = html.unescape(str(text))
    if emoji is not None:
        s = emoji.demojize(s, delimiters=(" :", ": "))
    s = s.lower()
    s = _URL.sub(" ", s)
    s = _MENTION.sub(" ", s)
    s = _TIMESTAMP.sub(" ", s)
    s = _HASHTAG.sub(r"\1", s)
    s = _EMOJI_NAME.sub(lambda m: " emoji_" + m.group(1).replace("-", "_") + " ", s)
    s = _REPEAT.sub(r"\1\1", s)
    s = _NON_TEXT.sub(" ", s)
    s = _SPACES.sub(" ", s).strip()
    return s


def is_usable(cleaned: str) -> bool:
    return len(cleaned) >= MIN_CLEAN_LENGTH
