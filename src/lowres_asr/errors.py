"""Error analysis: S/D/I split, most frequent word confusions, worst utterances."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import Any

from .metrics import EditCounts, edit_counts
from .normalize import normalize


def align_pairs(ref: Sequence[str], hyp: Sequence[str]) -> list[tuple[str | None, str | None]]:
    """Word alignment as (ref, hyp) pairs; None marks an insertion or deletion."""
    n, m = len(ref), len(hyp)
    cost = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        cost[i][0] = i
    for j in range(m + 1):
        cost[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost[i][j] = min(
                cost[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]),
                cost[i - 1][j] + 1,
                cost[i][j - 1] + 1,
            )
    out: list[tuple[str | None, str | None]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and cost[i][j] == cost[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            out.append((ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and cost[i][j] == cost[i - 1][j] + 1:
            out.append((ref[i - 1], None))
            i -= 1
        else:
            out.append((None, hyp[j - 1]))
            j -= 1
    out.reverse()
    return out


def analyse(rows: Sequence[dict[str, Any]], top: int = 15, worst: int = 8) -> dict[str, Any]:
    """Summarise errors in hypotheses records, after the same normalisation the scores use."""
    total = EditCounts(0, 0, 0, 0)
    subs: Counter[tuple[str, str]] = Counter()
    dels: Counter[str] = Counter()
    ins: Counter[str] = Counter()
    per_dialect: dict[str, EditCounts] = {}
    scored: list[tuple[float, int, dict[str, Any]]] = []
    for idx, row in enumerate(rows):
        r, h = normalize(row["ref"]).split(), normalize(row["hyp"]).split()
        c = edit_counts(r, h)
        total = total + c
        d = row.get("g_dialect")
        if d is not None:
            per_dialect[d] = per_dialect.get(d, EditCounts(0, 0, 0, 0)) + c
        for a, b in align_pairs(r, h):
            if a is not None and b is not None and a != b:
                subs[(a, b)] += 1
            elif a is not None and b is None:
                dels[a] += 1
            elif a is None and b is not None:
                ins[b] += 1
        if len(r) >= 3:
            scored.append((c.errors / len(r), idx, row))
    scored.sort(key=lambda t: (-t[0], t[1]))
    n = max(total.ref_len, 1)
    return {
        "ref_words": total.ref_len,
        "substitution_share": total.substitutions / n,
        "deletion_share": total.deletions / n,
        "insertion_share": total.insertions / n,
        "by_dialect": {
            k: {
                "substitution_share": v.substitutions / max(v.ref_len, 1),
                "deletion_share": v.deletions / max(v.ref_len, 1),
                "insertion_share": v.insertions / max(v.ref_len, 1),
            }
            for k, v in sorted(per_dialect.items())
        },
        "top_substitutions": [[a, b, c] for (a, b), c in subs.most_common(top)],
        "top_deletions": [[w, c] for w, c in dels.most_common(top)],
        "top_insertions": [[w, c] for w, c in ins.most_common(top)],
        "worst_utterances": [
            {"wer": round(w, 3), "ref": r["ref"], "hyp": r["hyp"], "dialect": r.get("g_dialect")}
            for w, _, r in scored[:worst]
        ],
    }
