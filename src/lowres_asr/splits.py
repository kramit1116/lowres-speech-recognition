"""Speaker-and-sentence separated splits.

Read-speech corpora repeat the same prompt sentence across many speakers. Splitting by speaker
alone would put one sentence in train and test. We build a graph whose nodes are speakers and
normalised sentences, with an edge for every utterance, and assign each connected component to
exactly one split. Then no speaker and no sentence is shared between splits.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass

from .normalize import normalize


@dataclass(frozen=True)
class Utt:
    uid: str
    speaker: str
    text: str
    duration: float


class _DSU:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        self.parent.setdefault(x, x)
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[ra] = rb


def components(utts: Sequence[Utt]) -> list[list[Utt]]:
    """Group utterances into connected components of the speaker-sentence graph."""
    dsu = _DSU()
    for u in utts:
        dsu.union("spk:" + u.speaker, "txt:" + normalize(u.text))
    groups: dict[str, list[Utt]] = {}
    for u in utts:
        groups.setdefault(dsu.find("spk:" + u.speaker), []).append(u)
    return list(groups.values())


def make_splits(
    utts: Sequence[Utt],
    hours: dict[str, float],
    seed: int = 0,
) -> dict[str, list[Utt]]:
    """Assign components to splits so that dev/test reach their target hours (``hours``).

    ``hours`` maps a split name to a target size in hours for every split except ``train``,
    which receives the rest. Components are shuffled with ``seed`` and handed to the split
    that is furthest below its target. A component is never divided, so a target can be
    overshot by at most one component; this is reported by the caller from the real totals.
    """
    comps = components(utts)
    random.Random(seed).shuffle(comps)
    out: dict[str, list[Utt]] = {name: [] for name in hours}
    out["train"] = []
    got = {name: 0.0 for name in hours}
    for comp in comps:
        length = sum(u.duration for u in comp) / 3600
        open_names = [n for n in hours if got[n] < hours[n]]
        if open_names:
            name = max(open_names, key=lambda n: (hours[n] - got[n]) / hours[n])
            got[name] += length
            out[name].extend(comp)
        else:
            out["train"].extend(comp)
    return out


def leaks(splits: dict[str, list[Utt]]) -> dict[str, set[str]]:
    """Speakers and normalised sentences found in more than one split (empty means clean)."""
    seen_spk: dict[str, str] = {}
    seen_txt: dict[str, str] = {}
    bad: dict[str, set[str]] = {"speakers": set(), "sentences": set()}
    for name, items in splits.items():
        for u in items:
            if seen_spk.setdefault(u.speaker, name) != name:
                bad["speakers"].add(u.speaker)
            t = normalize(u.text)
            if seen_txt.setdefault(t, name) != name:
                bad["sentences"].add(t)
    return bad
