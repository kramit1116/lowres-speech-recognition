"""Text normaliser for Devanagari transcripts (version-stamped).

The same function is applied to references and hypotheses before any WER/CER.
Raw (unnormalised) scores are reported next to normalised ones.
"""

from __future__ import annotations

import re
import unicodedata

NORMALIZER_VERSION = "1"

# Devanagari digits -> ASCII digits.
_DIGITS = {ord(c): str(i) for i, c in enumerate("०१२३४५६७८९")}

# Nukta forms: decomposed (base + U+093C) are composed to NFC by unicodedata,
# but the precomposed nukta letters are excluded from composition, so we map
# them explicitly to the base letter (nukta is not written consistently).
_NUKTA = {
    "क़": "क",  # क़ -> क
    "ख़": "ख",  # ख़ -> ख
    "ग़": "ग",  # ग़ -> ग
    "ज़": "ज",  # ज़ -> ज
    "ड़": "ड",  # ड़ -> ड
    "ढ़": "ढ",  # ढ़ -> ढ
    "फ़": "फ",  # फ़ -> फ
    "य़": "य",  # य़ -> य
}

_NUKTA_SIGN = "़"
_CHANDRABINDU = "ँ"
_ANUSVARA = "ं"
_ZWJ_ZWNJ = dict.fromkeys(map(ord, "​‌‍﻿"))
_DANDA = "।॥"
_SPACE_RE = re.compile(r"\s+")
_LATIN_RE = re.compile(r"[A-Za-z]")


def _keep(ch: str) -> bool:
    # Python's \w drops Devanagari vowel signs (category M), so test categories directly.
    return ch.isspace() or unicodedata.category(ch)[0] in "LMN"


def normalize(text: str) -> str:
    """Return the scoring form of `text`.

    Steps: NFC; drop zero-width characters; nukta letters to base letters; chandrabindu to
    anusvara; Devanagari digits to ASCII; danda and punctuation removed; lower-case Latin;
    whitespace collapsed.
    """
    text = unicodedata.normalize("NFC", text)
    text = text.translate(_ZWJ_ZWNJ)
    for src, dst in _NUKTA.items():
        text = text.replace(src, dst)
    text = text.replace(_NUKTA_SIGN, "")
    text = text.replace(_CHANDRABINDU, _ANUSVARA)
    text = text.translate(_DIGITS)
    for d in _DANDA:
        text = text.replace(d, " ")
    text = "".join(c if _keep(c) else " " for c in text)
    text = text.lower()
    return _SPACE_RE.sub(" ", text).strip()


def has_latin(text: str) -> bool:
    """True if the text contains Latin letters (code-mixed words are flagged, not removed)."""
    return _LATIN_RE.search(text) is not None
