"""Rule-based quality filters for utterances; each rule is named so counts reach the data card.

Model-based filtering is deliberately absent: dropping what a model transcribes badly removes
exactly the hard cases we want to measure.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from .normalize import normalize

_DEVANAGARI = re.compile(r"[ऀ-ॿ]")
_LETTER = re.compile(r"[^\W\d_]", re.UNICODE)


@dataclass(frozen=True)
class Limits:
    min_dur: float = 1.0
    max_dur: float = 30.0
    min_cps: float = 3.0  # characters per second, after normalisation, spaces excluded
    max_cps: float = 25.0
    min_devanagari_share: float = 0.8  # of letters; the rest may be Latin (code-mixing)
    clip_frac: float = 0.01  # share of samples at or beyond 0.999 full scale
    min_rms: float = 0.005


DEFAULT = Limits()


def text_reason(text: str, duration: float, lim: Limits = DEFAULT) -> str | None:
    """Name of the first rule the transcript or duration breaks, or None."""
    if not (lim.min_dur <= duration <= lim.max_dur):
        return "duration"
    norm = normalize(text)
    if not norm:
        return "empty_text"
    letters = _LETTER.findall(norm)
    if letters:
        dev = sum(1 for c in letters if _DEVANAGARI.match(c))
        if dev / len(letters) < lim.min_devanagari_share:
            return "non_devanagari"
    else:
        return "no_letters"
    cps = len(norm.replace(" ", "")) / duration
    if not (lim.min_cps <= cps <= lim.max_cps):
        return "chars_per_second"
    return None


def audio_reason(audio: np.ndarray, lim: Limits = DEFAULT) -> str | None:
    """Clipped or near-silent audio, by peak and RMS checks on float samples in [-1, 1]."""
    if audio.size == 0:
        return "silent"
    if float(np.sqrt(np.mean(np.square(audio)))) < lim.min_rms:
        return "silent"
    if float(np.mean(np.abs(audio) >= 0.999)) > lim.clip_frac:
        return "clipped"
    return None


def fingerprint(audio: np.ndarray) -> bytes:
    """Coarse content hash: sign pattern of 64 block energies. Equal for identical clips, and
    for the same clip at a different gain; not a strong audio fingerprint."""
    import hashlib

    blocks = np.array_split(np.abs(audio.astype(np.float64)), 64)
    e = np.array([b.mean() if b.size else 0.0 for b in blocks])
    bits = (e[1:] > e[:-1]).astype(np.uint8)
    return hashlib.sha1(bits.tobytes() + str(len(audio) // 160).encode()).digest()


def drop_duplicates(prints: Sequence[bytes]) -> list[bool]:
    """True for each item to keep (first occurrence of a fingerprint)."""
    seen: set[bytes] = set()
    keep = []
    for p in prints:
        keep.append(p not in seen)
        seen.add(p)
    return keep


def count_reasons(reasons: Iterable[str | None]) -> dict[str, int]:
    c = Counter(r for r in reasons if r)
    return dict(sorted(c.items()))
