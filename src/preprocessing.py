"""Hinglish text normalization used by CodeMix DeepDefender (notebook 08).

Code-mixed social-media text is noisy: inconsistent spelling, transliteration,
user mentions, hashtags, URLs. This module mirrors the ``normalize_hinglish``
cell in ``notebooks/08_CodeMix_DeepDefender_Final.ipynb`` exactly, so the
final pipeline and any offline inference use the same normalization.
"""

from __future__ import annotations

import re

__all__ = ["normalize_hinglish"]

_URL_RE = re.compile(r"http\S+|www\.\S+")
_MENTION_RE = re.compile(r"@\w+")
_WS_RE = re.compile(r"\s+")


def normalize_hinglish(text: str) -> str:
    """Normalize a single Hinglish comment.

    Steps (in order):
        1. cast to ``str`` and lowercase
        2. replace URLs (``http...`` / ``www...``) with a space
        3. replace ``@mentions`` with a space
        4. drop the ``#`` character (the hashtag word is kept)
        5. collapse runs of whitespace and strip the ends

    Args:
        text: raw comment text.

    Returns:
        The normalized comment.
    """
    text = str(text).lower()
    text = _URL_RE.sub(" ", text)
    text = _MENTION_RE.sub(" ", text)
    text = text.replace("#", "")
    return _WS_RE.sub(" ", text).strip()


DEVA_RE = re.compile(r"[ऀ-ॿ]")


def script_of(text: str) -> str:
    """Classify a comment's script by share of Devanagari alphabetic characters.

    Mirrors notebook 08's ``script_of``: >80% Devanagari characters -> "Devanagari",
    <20% -> "Roman", otherwise "mixed". Used for the script-conditioned accuracy
    breakdown in docs/RESULTS.md.
    """
    letters = [c for c in str(text) if c.isalpha()]
    if not letters:
        return "other"
    share = len(DEVA_RE.findall(str(text))) / len(letters)
    if share > 0.8:
        return "Devanagari"
    if share < 0.2:
        return "Roman"
    return "mixed"


if __name__ == "__main__":
    import sys

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    samples = [
        "@user TU BAHUT BAKWAS HAI!!! #hate http://t.co/xyz",
        "  Bhai   ye  kya   ho  raha  hai   ",
        "जय मोदीराज",
    ]
    for s in samples:
        n = normalize_hinglish(s)
        print(repr(s), "->", repr(n), f"[{script_of(n)}]")
