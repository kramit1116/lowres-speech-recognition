import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location(
    "dk", Path(__file__).resolve().parents[1] / "kaggle/data/run.py"
)
assert spec and spec.loader
dk = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dk)


def test_read_rows_stops_at_pool_hours() -> None:
    stream = ({"speaker_id": i, "text": "क ख", "duration": 3600.0} for i in range(10))
    rows = dk.read_rows(stream, pool_hours=3)
    assert [r.idx for r in rows] == [0, 1, 2]
    assert rows[0].speaker == "0"


def test_audio_pass_decodes_only_wanted_and_flags_bad() -> None:
    rng = np.random.default_rng(0)
    clips = {
        0: rng.normal(0, 0.1, 16000),
        1: np.zeros(16000),
        2: np.clip(rng.normal(0, 2, 16000), -1, 1),
        3: rng.normal(0, 0.1, 16000),
    }
    clips[4] = clips[0].copy()
    stream = [{"audio": i} for i in range(6)]
    decoded: list[int] = []

    def decode(i: int) -> dict[str, np.ndarray]:
        decoded.append(i)
        return {"array": clips[i]}

    wanted = {i: "train" for i in (0, 1, 2, 4)}
    bad = dk.audio_pass(stream, wanted, decode, {})
    assert bad == {1: "silent", 2: "clipped", 4: "duplicate_audio"}
    assert decoded == [0, 1, 2, 4]  # 3 and 5 never decoded; stops after the last wanted
