import numpy as np
import pytest

from lowres_asr.streaming import SAMPLE_RATE, real_time_factor, stream, windows


def audio(seconds: float) -> np.ndarray:
    return np.ones(int(seconds * SAMPLE_RATE), dtype=np.float32)


def test_windows_regroup_small_chunks() -> None:
    chunks = [audio(1.5)] * 7  # 10.5 s
    out = list(windows(chunks, window_s=4.0))
    assert [round(s, 2) for s, _ in out] == [0.0, 4.0, 8.0]
    assert [len(a) / SAMPLE_RATE for _, a in out] == [4.0, 4.0, 2.5]


def test_windows_reject_bad_size() -> None:
    with pytest.raises(ValueError):
        list(windows([audio(1)], window_s=0))


def test_stream_yields_text_and_times() -> None:
    ticks = iter(range(0, 100, 2))
    segs = list(
        stream([audio(5)], lambda a: " word ", window_s=2.0, clock=lambda: float(next(ticks)))
    )
    assert [s.text for s in segs] == ["word"] * 3
    assert all(s.decode_s == 2.0 for s in segs)
    assert segs[-1].end_s == 5.0
    assert real_time_factor(segs) == pytest.approx(6.0 / 5.0)


def test_rtf_needs_audio() -> None:
    with pytest.raises(ValueError):
        real_time_factor([])
