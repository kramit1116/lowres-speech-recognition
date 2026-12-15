import numpy as np

from lowres_asr.filters import (
    audio_reason,
    count_reasons,
    drop_duplicates,
    fingerprint,
    text_reason,
)


def test_good_utterance_passes() -> None:
    assert text_reason("हमनी के गाँव में खेती होला", 4.0) is None


def test_duration_bounds() -> None:
    assert text_reason("हमनी के गाँव में खेती होला", 0.5) == "duration"
    assert text_reason("हमनी के गाँव में खेती होला", 31) == "duration"


def test_empty_after_normalisation() -> None:
    assert text_reason("।।, ?", 3.0) == "empty_text"


def test_latin_transcript_dropped_but_light_code_mixing_kept() -> None:
    assert text_reason("this is english only text", 3.0) == "non_devanagari"
    assert text_reason("हमनी के मोबाइल में UPI चलेला आ खाता में पइसा आवेला", 5.0) is None


def test_characters_per_second_catches_mismatched_pairs() -> None:
    assert text_reason("हमनी के गाँव में खेती होला " * 8, 2.0) == "chars_per_second"
    assert text_reason("हाँ", 20.0) == "chars_per_second"


def test_audio_silent_and_clipped() -> None:
    rng = np.random.default_rng(0)
    assert audio_reason(np.zeros(16000, dtype=np.float32)) == "silent"
    assert audio_reason(np.clip(rng.normal(0, 2, 16000), -1, 1).astype(np.float32)) == "clipped"
    assert audio_reason((0.1 * rng.normal(size=16000)).astype(np.float32)) is None


def test_duplicate_audio_by_fingerprint() -> None:
    rng = np.random.default_rng(1)
    a = rng.normal(size=16000).astype(np.float32)
    b = rng.normal(size=16000).astype(np.float32)
    fps = [fingerprint(a), fingerprint(b), fingerprint(a * 0.5)]
    assert drop_duplicates(fps) == [True, True, False]


def test_counts() -> None:
    assert count_reasons(["duration", None, "duration", "silent"]) == {"duration": 2, "silent": 1}
