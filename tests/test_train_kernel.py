import hashlib
import importlib.util
from pathlib import Path
from typing import Any

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location(
    "tk", Path(__file__).resolve().parents[1] / "kaggle/train/run.py"
)
assert spec and spec.loader
tk = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tk)


def manifest(**over: list[int]) -> dict[str, Any]:
    m: dict[str, Any] = {}
    for name, idx in {"train": [1, 3], "dev": [2], "test": [0, 4]}.items():
        m[name] = over.get(name, idx)
        m[f"{name}_sha256"] = hashlib.sha256(",".join(map(str, idx)).encode()).hexdigest()
    return m


def test_manifest_checksum_accepts_untouched() -> None:
    tk.check_manifest(manifest())


def test_manifest_checksum_rejects_edited_split() -> None:
    with pytest.raises(ValueError, match="train"):
        tk.check_manifest(manifest(train=[1, 3, 5]))


def test_collect_keeps_only_wanted_and_stops_early() -> None:
    seen: list[int] = []
    stream = (
        {"audio": i, "text": f"t{i}", "speaker_id": i % 2, "dialect": "D1", "gender": "F"}
        for i in range(10)
    )

    def decode(i: int) -> dict[str, np.ndarray]:
        seen.append(i)
        return {"array": np.full(4, i / 10)}

    out = tk.collect(stream, {1, 4}, decode)
    assert sorted(out) == [1, 4]
    assert out[4]["text"] == "t4" and out[4]["speaker"] == "0"
    assert out[1]["groups"] == {"dialect": "D1", "gender": "F", "age_group": ""}
    assert out[1]["audio"].dtype == np.float16
    assert seen == [1, 4]
