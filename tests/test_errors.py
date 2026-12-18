from lowres_asr.errors import align_pairs, analyse


def test_align_marks_insertion_and_deletion() -> None:
    assert align_pairs(["a", "b"], ["a", "x", "b"]) == [("a", "a"), (None, "x"), ("b", "b")]
    assert align_pairs(["a", "b", "c"], ["a", "c"]) == [("a", "a"), ("b", None), ("c", "c")]


def test_analyse_counts_and_shares() -> None:
    rows = [
        {"ref": "a b c d", "hyp": "a x c", "g_dialect": "D1"},
        {"ref": "a b c d", "hyp": "a b c d e", "g_dialect": "D2"},
    ]
    out = analyse(rows)
    assert out["ref_words"] == 8
    assert out["substitution_share"] == 1 / 8
    assert out["deletion_share"] == 1 / 8
    assert out["insertion_share"] == 1 / 8
    assert out["top_substitutions"] == [["b", "x", 1]]
    assert out["by_dialect"]["D2"]["insertion_share"] == 0.25
    assert out["worst_utterances"][0]["dialect"] == "D1"
