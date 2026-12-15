"""WER/CER with edit-operation counts and speaker-clustered bootstrap intervals."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class EditCounts:
    """Edit operations between a reference and a hypothesis (token lists)."""

    substitutions: int
    deletions: int
    insertions: int
    ref_len: int

    @property
    def errors(self) -> int:
        return self.substitutions + self.deletions + self.insertions

    def __add__(self, other: EditCounts) -> EditCounts:
        return EditCounts(
            self.substitutions + other.substitutions,
            self.deletions + other.deletions,
            self.insertions + other.insertions,
            self.ref_len + other.ref_len,
        )


ZERO = EditCounts(0, 0, 0, 0)


def edit_counts(ref: Sequence[str], hyp: Sequence[str]) -> EditCounts:
    """Levenshtein alignment with S/D/I counts. Ties prefer substitution, then deletion."""
    n, m = len(ref), len(hyp)
    # cost[i][j]: distance between ref[:i] and hyp[:j]
    cost = np.zeros((n + 1, m + 1), dtype=np.int64)
    cost[:, 0] = np.arange(n + 1)
    cost[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            sub = cost[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1])
            cost[i, j] = min(sub, cost[i - 1, j] + 1, cost[i, j - 1] + 1)
    s = d = ins = 0
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and cost[i, j] == cost[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            s += int(ref[i - 1] != hyp[j - 1])
            i, j = i - 1, j - 1
        elif i > 0 and cost[i, j] == cost[i - 1, j] + 1:
            d += 1
            i -= 1
        else:
            ins += 1
            j -= 1
    return EditCounts(s, d, ins, n)


def word_counts(ref: str, hyp: str) -> EditCounts:
    return edit_counts(ref.split(), hyp.split())


def char_counts(ref: str, hyp: str) -> EditCounts:
    """Characters with spaces removed (CER over the written symbols)."""
    return edit_counts(list(ref.replace(" ", "")), list(hyp.replace(" ", "")))


def rate(counts: EditCounts) -> float:
    """Error rate; an empty reference gives nan so it cannot silently look perfect."""
    if counts.ref_len == 0:
        return float("nan")
    return counts.errors / counts.ref_len


def corpus_wer(refs: Sequence[str], hyps: Sequence[str]) -> float:
    if len(refs) != len(hyps):
        raise ValueError("refs and hyps differ in length")
    total = ZERO
    for r, h in zip(refs, hyps, strict=True):
        total = total + word_counts(r, h)
    return rate(total)


def corpus_cer(refs: Sequence[str], hyps: Sequence[str]) -> float:
    if len(refs) != len(hyps):
        raise ValueError("refs and hyps differ in length")
    total = ZERO
    for r, h in zip(refs, hyps, strict=True):
        total = total + char_counts(r, h)
    return rate(total)


@dataclass(frozen=True)
class Interval:
    point: float
    low: float
    high: float


def _speaker_tables(
    speakers: Sequence[str], counts: Sequence[EditCounts]
) -> tuple[np.ndarray, np.ndarray]:
    ids = sorted(set(speakers))
    index = {s: k for k, s in enumerate(ids)}
    errs = np.zeros(len(ids))
    lens = np.zeros(len(ids))
    for s, c in zip(speakers, counts, strict=True):
        errs[index[s]] += c.errors
        lens[index[s]] += c.ref_len
    return errs, lens


def clustered_bootstrap(
    speakers: Sequence[str],
    counts: Sequence[EditCounts],
    *,
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> Interval:
    """Percentile interval for corpus error rate, resampling speakers (not utterances)."""
    errs, lens = _speaker_tables(speakers, counts)
    return _boot(errs, lens, n_boot, seed, alpha)


def _boot(errs: np.ndarray, lens: np.ndarray, n_boot: int, seed: int, alpha: float) -> Interval:
    rng = np.random.default_rng(seed)
    k = len(errs)
    point = float(errs.sum() / lens.sum())
    idx = rng.integers(0, k, size=(n_boot, k))
    num = errs[idx].sum(axis=1)
    den = lens[idx].sum(axis=1)
    ok = den > 0
    stats = num[ok] / den[ok]
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return Interval(point, float(lo), float(hi))


def paired_bootstrap_diff(
    speakers: Sequence[str],
    counts_a: Sequence[EditCounts],
    counts_b: Sequence[EditCounts],
    *,
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> Interval:
    """Interval for rate(A) - rate(B) on the same utterances, resampling speakers jointly."""
    ea, la = _speaker_tables(speakers, counts_a)
    eb, lb = _speaker_tables(speakers, counts_b)
    if not np.array_equal(la, lb):
        raise ValueError("systems must be scored on the same references")
    rng = np.random.default_rng(seed)
    k = len(ea)
    point = float(ea.sum() / la.sum() - eb.sum() / lb.sum())
    idx = rng.integers(0, k, size=(n_boot, k))
    den = la[idx].sum(axis=1)
    ok = den > 0
    diff = (ea[idx].sum(axis=1)[ok] - eb[idx].sum(axis=1)[ok]) / den[ok]
    lo, hi = np.quantile(diff, [alpha / 2, 1 - alpha / 2])
    return Interval(point, float(lo), float(hi))
