"""Score a system's hypotheses: raw and normalised WER/CER with speaker-clustered intervals,
plus the same by speaker group (dialect, gender, age band).

Groups with fewer than `MIN_SPEAKERS` speakers get their point estimate only and are marked
`too_small`: an interval from a handful of speakers is not worth quoting.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from . import metrics, normalize

MIN_SPEAKERS = 10


@dataclass(frozen=True)
class Utterance:
    speaker: str
    ref: str
    hyp: str
    groups: Mapping[str, str]


def _raw(s: str) -> str:
    return " ".join(s.split())


def _rates(
    refs: Sequence[str],
    hyps: Sequence[str],
    speakers: Sequence[str],
    fix: Callable[[str], str],
    n_boot: int,
) -> dict[str, dict[str, float]]:
    r, h = [fix(x) for x in refs], [fix(x) for x in hyps]
    out: dict[str, dict[str, float]] = {}
    for unit, fn in (("wer", metrics.word_counts), ("cer", metrics.char_counts)):
        counts = [fn(a, b) for a, b in zip(r, h, strict=True)]
        iv = metrics.clustered_bootstrap(list(speakers), counts, n_boot=n_boot)
        out[unit] = {
            "point": round(iv.point, 4),
            "low": round(iv.low, 4),
            "high": round(iv.high, 4),
        }
    return out


def score(items: Sequence[Utterance], n_boot: int = 1000) -> dict[str, Any]:
    refs = [u.ref for u in items]
    hyps = [u.hyp for u in items]
    spk = [u.speaker for u in items]
    return {
        "n_utterances": len(items),
        "n_speakers": len(set(spk)),
        "normalised": _rates(refs, hyps, spk, normalize.normalize, n_boot),
        "raw": _rates(refs, hyps, spk, _raw, n_boot),
    }


def score_by_group(
    items: Sequence[Utterance], keys: Sequence[str], n_boot: int = 1000
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for key in keys:
        values = sorted({u.groups.get(key, "") for u in items} - {""})
        for v in values:
            sub = [u for u in items if u.groups.get(key) == v]
            n_spk = len({u.speaker for u in sub})
            if n_spk < MIN_SPEAKERS:
                refs = [normalize.normalize(u.ref) for u in sub]
                hyps = [normalize.normalize(u.hyp) for u in sub]
                out[f"{key}={v}"] = {
                    "n_utterances": len(sub),
                    "n_speakers": n_spk,
                    "too_small": True,
                    "wer_point": round(metrics.corpus_wer(refs, hyps), 4),
                }
            else:
                out[f"{key}={v}"] = score(sub, n_boot)
    return out


def hypotheses_record(items: Sequence[Utterance]) -> list[dict[str, Any]]:
    """What is saved next to the scores, so the error analysis can be redone without the model."""
    return [
        {
            "speaker": u.speaker,
            "ref": u.ref,
            "hyp": u.hyp,
            **{f"g_{k}": v for k, v in u.groups.items()},
        }
        for u in items
    ]
