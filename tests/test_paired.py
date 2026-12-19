import pytest

from lowres_asr.paired import compare


def utt(spk: str, ref: str, hyp: str) -> dict[str, str]:
    return {"speaker": spk, "ref": ref, "hyp": hyp}


def test_paired_difference_is_negative_when_a_is_better_and_files_must_match() -> None:
    refs = [("s1", "एक दो तीन"), ("s2", "चार पाँच छह"), ("s3", "सात आठ नौ"), ("s4", "दस ग्यारह बारह")]
    a = [utt(s, r, r) for s, r in refs]
    b = [utt(s, r, "x " + r) for s, r in refs]
    out = compare(a, b, n_boot=200)
    assert out["wer"]["a_minus_b"] < 0 and out["wer"]["high"] < 0
    assert out["n_speakers"] == 4
    with pytest.raises(ValueError):
        compare(a, b[:3])
