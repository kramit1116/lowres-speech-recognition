"""Paired comparison of two systems scored on the same utterances.

`python -m lowres_asr.paired A_hypotheses.json B_hypotheses.json --out paired.json` gives WER(A)
- WER(B) and CER(A) - CER(B) with a speaker-clustered paired bootstrap interval. Marginal
intervals of the two systems overlap far more than the paired interval does, so this, not
overlap, is what decides whether a gap is distinguishable from noise. It does not include
training-seed variance: with one training run each, a difference may still come from the seed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from . import metrics, normalize


def compare(
    a: list[dict[str, Any]], b: list[dict[str, Any]], n_boot: int = 2000, seed: int = 0
) -> dict[str, Any]:
    if [x["ref"] for x in a] != [x["ref"] for x in b] or [x["speaker"] for x in a] != [
        x["speaker"] for x in b
    ]:
        raise ValueError("the two files are not the same utterances in the same order")
    speakers = [x["speaker"] for x in a]
    refs = [normalize.normalize(x["ref"]) for x in a]
    out: dict[str, Any] = {
        "n_utterances": len(a),
        "n_speakers": len(set(speakers)),
        "n_boot": n_boot,
        "seed": seed,
    }
    for unit, fn in (("wer", metrics.word_counts), ("cer", metrics.char_counts)):
        ca = [fn(r, normalize.normalize(x["hyp"])) for r, x in zip(refs, a, strict=True)]
        cb = [fn(r, normalize.normalize(x["hyp"])) for r, x in zip(refs, b, strict=True)]
        iv = metrics.paired_bootstrap_diff(speakers, ca, cb, n_boot=n_boot, seed=seed)
        out[unit] = {
            "a_minus_b": round(iv.point, 4),
            "low": round(iv.low, 4),
            "high": round(iv.high, 4),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("a", type=Path)
    ap.add_argument("b", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    n = ap.parse_args()
    res = compare(
        json.loads(n.a.read_text(encoding="utf-8")), json.loads(n.b.read_text(encoding="utf-8"))
    ) | {"a": str(n.a), "b": str(n.b)}
    n.out.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(res))


if __name__ == "__main__":
    main()
