import pytest

from lowres_asr.evaluation import MIN_SPEAKERS, Utterance, hypotheses_record, score, score_by_group


def utt(spk: str, ref: str, hyp: str, **g: str) -> Utterance:
    return Utterance(spk, ref, hyp, g)


def test_perfect_and_total_error() -> None:
    perfect = [utt(str(i), "एक दो तीन", "एक दो तीन") for i in range(5)]
    assert score(perfect)["normalised"]["wer"]["point"] == 0.0
    wrong = [utt(str(i), "एक दो तीन", "चार पांच छह") for i in range(5)]
    assert score(wrong)["normalised"]["wer"]["point"] == 1.0


def test_raw_and_normalised_can_differ() -> None:
    items = [utt(str(i), "घर, में।", "घर में") for i in range(4)]
    res = score(items)
    assert res["normalised"]["wer"]["point"] == 0.0
    assert res["raw"]["wer"]["point"] > 0.0


def test_interval_brackets_point() -> None:
    items = [utt(str(i), "एक दो तीन चार", "एक दो" if i % 2 else "एक दो तीन चार") for i in range(20)]
    w = score(items)["normalised"]["wer"]
    assert w["low"] <= w["point"] <= w["high"]


def test_small_group_gets_no_interval() -> None:
    big = [utt(f"b{i}", "क ख", "क ख", dialect="D1") for i in range(MIN_SPEAKERS)]
    small = [utt(f"s{i}", "क ख", "क", dialect="D2") for i in range(MIN_SPEAKERS - 1)]
    out = score_by_group(big + small, ["dialect"])
    assert out["dialect=D1"]["n_speakers"] == MIN_SPEAKERS
    assert "normalised" in out["dialect=D1"]
    assert out["dialect=D2"]["too_small"] is True
    assert out["dialect=D2"]["wer_point"] == pytest.approx(0.5)
    assert "normalised" not in out["dialect=D2"]


def test_missing_group_label_is_not_a_group() -> None:
    items = [utt(str(i), "क", "क") for i in range(12)]
    assert score_by_group(items, ["gender"]) == {}


def test_hypotheses_record_keeps_groups() -> None:
    rec = hypotheses_record([utt("s", "क", "ख", dialect="D3")])
    assert rec == [{"speaker": "s", "ref": "क", "hyp": "ख", "g_dialect": "D3"}]
