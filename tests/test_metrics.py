import random

import jiwer
import pytest

from lowres_asr.metrics import (
    EditCounts,
    char_counts,
    clustered_bootstrap,
    corpus_cer,
    corpus_wer,
    edit_counts,
    paired_bootstrap_diff,
    rate,
    word_counts,
)


def test_known_counts() -> None:
    c = edit_counts(["a", "b", "c", "d"], ["a", "x", "c"])
    assert (c.substitutions, c.deletions, c.insertions, c.ref_len) == (1, 1, 0, 4)
    c = edit_counts(["a"], ["a", "b", "c"])
    assert (c.substitutions, c.deletions, c.insertions) == (0, 0, 2)


def test_empty_reference_is_nan_not_zero() -> None:
    assert rate(word_counts("", "")) != rate(word_counts("", ""))  # nan
    assert word_counts("", "x y").insertions == 2


def test_cer_ignores_spaces() -> None:
    assert char_counts("का हाल", "काहाल").errors == 0


def _rand_sentence(rng: random.Random, vocab: list[str]) -> str:
    return " ".join(rng.choice(vocab) for _ in range(rng.randint(1, 12)))


def test_matches_jiwer_on_random_data() -> None:
    rng = random.Random(1)
    vocab = ["का", "हाल", "बा", "तू", "कहाँ", "जात", "हउवs", "घर", "आव", "ना"]
    refs = [_rand_sentence(rng, vocab) for _ in range(200)]
    hyps = [_rand_sentence(rng, vocab) for _ in range(200)]
    assert corpus_wer(refs, hyps) == pytest.approx(jiwer.wer(refs, hyps))
    assert corpus_cer(refs, hyps) == pytest.approx(
        jiwer.cer([r.replace(" ", "") for r in refs], [h.replace(" ", "") for h in hyps])
    )
    # The split between S/D/I depends on tie-breaking among optimal alignments, so only the
    # total and the length identity (D - I = ref - hyp) are compared.
    out = jiwer.process_words(refs, hyps)
    total = sum(
        (word_counts(r, h) for r, h in zip(refs, hyps, strict=True)), EditCounts(0, 0, 0, 0)
    )
    assert total.errors == out.substitutions + out.deletions + out.insertions
    assert total.deletions - total.insertions == sum(
        len(r.split()) - len(h.split()) for r, h in zip(refs, hyps, strict=True)
    )


def test_length_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        corpus_wer(["a"], [])


def _counts(errs: list[int], n: int = 10) -> list[EditCounts]:
    return [EditCounts(e, 0, 0, n) for e in errs]


def test_bootstrap_resamples_speakers_and_contains_point() -> None:
    spk = ["a", "a", "b", "b", "c", "c", "d", "d"]
    iv = clustered_bootstrap(spk, _counts([1, 2, 5, 4, 0, 1, 3, 3]), n_boot=500)
    assert iv.low <= iv.point <= iv.high
    assert iv.point == pytest.approx(19 / 80)


def test_cluster_interval_wider_than_naive_when_speakers_differ() -> None:
    # Each speaker has a very different rate; resampling utterances would hide that.
    spk = [f"s{i // 5}" for i in range(40)]
    counts = _counts([0] * 5 * 4 + [8] * 5 * 4)
    iv = clustered_bootstrap(spk, [c for c in counts], n_boot=1000)
    assert iv.high - iv.low > 0.3


def test_bootstrap_is_deterministic_for_a_seed() -> None:
    spk = ["a", "b", "c", "d"]
    c = _counts([1, 2, 3, 4])
    assert clustered_bootstrap(spk, c, seed=3) == clustered_bootstrap(spk, c, seed=3)


def test_paired_diff_detects_consistent_improvement() -> None:
    spk = [f"s{i}" for i in range(20)]
    a = _counts([5] * 20)
    b = _counts([3] * 20)
    iv = paired_bootstrap_diff(spk, a, b, n_boot=500)
    assert iv.point == pytest.approx(0.2)
    assert iv.low > 0


def test_paired_requires_same_references() -> None:
    with pytest.raises(ValueError):
        paired_bootstrap_diff(["a"], [EditCounts(1, 0, 0, 5)], [EditCounts(1, 0, 0, 6)])
