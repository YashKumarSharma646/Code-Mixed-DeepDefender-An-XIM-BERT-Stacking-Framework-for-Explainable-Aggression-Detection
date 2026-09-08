"""Hinglish text normalization used across the Code-Mixed DeepDefender notebooks.

Code-mixed social-media text is noisy: inconsistent spelling, transliteration,
user mentions, hashtags, URLs and elongated words ("nahiiiii"). This module
provides the single normalization function applied before tokenization in every
notebook, so the behaviour is defined in one place.
"""

from __future__ import annotations

import re

__all__ = ["normalize_hinglish"]

_URL_RE = re.compile(r"http\S+|www\S+")
_MENTION_RE = re.compile(r"@\w+")
_REPEAT_RE = re.compile(r"(.)\1{2,}")
_WS_RE = re.compile(r"\s+")


def normalize_hinglish(text: str) -> str:
    """Normalize a single Hinglish comment.

    Steps (in order):
        1. cast to ``str`` and lowercase
        2. strip URLs (``http...`` / ``www...``)
        3. strip ``@mentions``
        4. drop the ``#`` character (the hashtag word is kept)
        5. collapse any character repeated 3+ times down to 2
           (``"bakwaaaas" -> "bakwaas"``)
        6. collapse runs of whitespace and strip the ends

    Args:
        text: raw comment text.

    Returns:
        The normalized comment.
    """
    text = str(text).lower()
    text = _URL_RE.sub("", text)
    text = _MENTION_RE.sub("", text)
    text = text.replace("#", "")
    text = _REPEAT_RE.sub(r"\1\1", text)
    text = _WS_RE.sub(" ", text).strip()
    return text


if __name__ == "__main__":
    samples = [
        "@user TU BAHUT BAKWAS HAI!!! #hate http://t.co/xyz",
        "nahiiiii yrr yeh galat baat haiiii",
        "  Bhai   ye  kya   ho  raha  hai   ",
    ]
    for s in samples:
        print(repr(s), "->", repr(normalize_hinglish(s)))
