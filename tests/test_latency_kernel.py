import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "lat", Path(__file__).resolve().parents[1] / "kaggle/latency/run.py"
)
assert spec and spec.loader
lat = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lat)


def test_summarise_rtf_and_percentiles() -> None:
    out = lat.summarise([1.0, 2.0, 3.0, 4.0], [4.0, 4.0, 4.0, 4.0])
    assert out["rtf"] == pytest.approx(0.625)
    assert out["decode_p50_s"] == pytest.approx(2.5)
    assert out["decode_p95_s"] == pytest.approx(4.0)
    assert out["audio_seconds"] == pytest.approx(16.0)


def test_summarise_rejects_mismatched_input() -> None:
    with pytest.raises(ValueError):
        lat.summarise([1.0], [1.0, 2.0])
    with pytest.raises(ValueError):
        lat.summarise([], [])
