"""Data plan: which utterances go to train, dev and test, decided from metadata only.

The corpus is far larger than a Kaggle disk can hold (Magahi `train_clean` is about 1,066 h), so
the plan is computed from the metadata columns (no audio), then audio is streamed once to apply
the audio filters. The plan is a list of stream positions, so a later kernel can re-stream the
same pinned revision and take exactly those utterances.

Order of operations (each step's count goes into the data card):
1. text and duration filters (`filters.text_reason`) on every row of every split;
2. leak removal: train rows whose speaker or normalised sentence is in the test split are dropped,
   so the official test split stays frozen and shares nothing with dev or train;
3. dev is whole held-out speakers (`splits.make_speaker_splits`); other rows with a dev sentence are
   dropped (a shared prompt pool makes the speaker-sentence graph one component);
4. train is the rest, thinned to a budget with a per-speaker cap so that no few speakers dominate.
"""

from __future__ import annotations

import hashlib
import random
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from .filters import DEFAULT, Limits, count_reasons, text_reason
from .normalize import normalize
from .splits import Utt, leaks, make_speaker_splits


@dataclass(frozen=True)
class Row:
    idx: int  # position in the source split's stream
    speaker: str
    text: str
    duration: float
    gender: str = ""
    dialect: str = ""
    age_group: str = ""


@dataclass
class Plan:
    test: list[Row]
    dev: list[Row]
    train: list[Row]
    dropped: dict[str, dict[str, int]] = field(default_factory=dict)

    def stats(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for name in ("train", "dev", "test"):
            rows: list[Row] = getattr(self, name)
            out[name] = {
                "utterances": len(rows),
                "hours": round(sum(r.duration for r in rows) / 3600, 3),
                "speakers": len({r.speaker for r in rows}),
                "sentences": len({normalize(r.text) for r in rows}),
                "gender": dict(sorted(Counter(r.gender for r in rows).items())),
                "dialect": dict(sorted(Counter(r.dialect for r in rows).items())),
                "age_group": dict(sorted(Counter(r.age_group for r in rows).items())),
            }
        return out


def _utts(rows: Sequence[Row], tag: str) -> list[Utt]:
    return [Utt(f"{tag}:{r.idx}", r.speaker, r.text, r.duration) for r in rows]


def build_plan(
    test_rows: Sequence[Row],
    train_rows: Sequence[Row],
    *,
    dev_hours: float = 2.0,
    train_hours: float = 60.0,
    per_speaker_hours: float = 0.5,
    seed: int = 0,
    limits: Limits = DEFAULT,
) -> Plan:
    dropped: dict[str, dict[str, int]] = {}

    def keep_text(rows: Sequence[Row], name: str) -> list[Row]:
        reasons = [text_reason(r.text, r.duration, limits) for r in rows]
        dropped[name] = count_reasons(reasons)
        return [r for r, why in zip(rows, reasons, strict=True) if why is None]

    test = keep_text(test_rows, "test")
    pool = keep_text(train_rows, "train_clean")

    test_spk = {r.speaker for r in test}
    test_txt = {normalize(r.text) for r in test}
    n_spk = n_txt = 0
    kept: list[Row] = []
    for r in pool:
        if r.speaker in test_spk:
            n_spk += 1
        elif normalize(r.text) in test_txt:
            n_txt += 1
        else:
            kept.append(r)
    dropped["train_clean"]["shares_speaker_with_test"] = n_spk
    dropped["train_clean"]["shares_sentence_with_test"] = n_txt

    by_uid = {f"t:{r.idx}": r for r in kept}
    dev_u, rest_u, n_dev_txt = make_speaker_splits(_utts(kept, "t"), dev_hours, seed=seed)
    dev = [by_uid[u.uid] for u in dev_u]
    rest = [by_uid[u.uid] for u in rest_u]
    dropped["train_clean"]["shares_sentence_with_dev"] = n_dev_txt

    # Thin the training pool: shuffle speakers, cap hours per speaker, stop at the budget.
    rng = random.Random(seed)
    per_spk: dict[str, list[Row]] = {}
    for r in rest:
        per_spk.setdefault(r.speaker, []).append(r)
    speakers = sorted(per_spk)
    rng.shuffle(speakers)
    train: list[Row] = []
    total = 0.0
    for s in speakers:
        rows = per_spk[s]
        rng.shuffle(rows)
        got = 0.0
        for r in rows:
            if got >= per_speaker_hours * 3600 or total >= train_hours * 3600:
                break
            train.append(r)
            got += r.duration
            total += r.duration
        if total >= train_hours * 3600:
            break
    dropped["train_clean"]["over_budget_or_speaker_cap"] = len(rest) - len(train)

    plan = Plan(
        test=sorted(test, key=lambda r: r.idx),
        dev=sorted(dev, key=lambda r: r.idx),
        train=sorted(train, key=lambda r: r.idx),
        dropped=dropped,
    )
    bad = leaks(
        {
            "train": _utts(plan.train, "a"),
            "dev": _utts(plan.dev, "b"),
            "test": _utts(plan.test, "c"),
        }
    )
    if bad["speakers"] or bad["sentences"]:
        raise AssertionError(
            f"leak between splits: {len(bad['speakers'])} speakers, "
            f"{len(bad['sentences'])} sentences"
        )
    return plan


def apply_audio_filters(plan: Plan, bad: dict[str, dict[int, str]]) -> Plan:
    """Remove rows whose audio failed (`bad[split][idx]` = reason) and count them per reason."""
    out = Plan([], [], [], dict(plan.dropped))
    for name in ("test", "dev", "train"):
        rows: list[Row] = getattr(plan, name)
        why = bad.get(name, {})
        setattr(out, name, [r for r in rows if r.idx not in why])
        out.dropped[f"audio_{name}"] = count_reasons(why.values())
    return out


def manifest(plan: Plan, dataset: str, revision: str, config: str) -> dict[str, Any]:
    """Indices only (no text, no audio) plus a checksum of every split's index list."""
    m: dict[str, Any] = {
        "dataset": dataset,
        "revision": revision,
        "config": config,
        "source_split": {"train": "train_clean", "dev": "train_clean", "test": "test"},
    }
    for name in ("train", "dev", "test"):
        idx = [r.idx for r in getattr(plan, name)]
        m[name] = idx
        m[f"{name}_sha256"] = hashlib.sha256(",".join(map(str, idx)).encode()).hexdigest()
    return m
