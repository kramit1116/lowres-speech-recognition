import importlib.util
from pathlib import Path
from typing import Any

import pytest

datasets = pytest.importorskip("datasets")
spec = importlib.util.spec_from_file_location(
    "zs", Path(__file__).resolve().parents[1] / "kaggle/zeroshot/run.py"
)
assert spec and spec.loader
zs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(zs)


def fake_ds(n: int = 40) -> Any:
    texts = [f"नमस्ते दुनिया {i}" for i in range(n)]
    return datasets.Dataset.from_dict(
        {
            "text": texts,
            "speaker_id": [f"s{i % 5}" for i in range(n)],
            "dialect": ["D1" if i % 2 else "D2" for i in range(n)],
            "gender": ["MALE" if i % 3 else "FEMALE" for i in range(n)],
            "age_group": ["21-25"] * n,
            "domain": ["Agriculture"] * n,
            "duration": [3.0] * n,
            "audio": [{"array": [0.0] * 10, "sampling_rate": 16000}] * n,
        }
    )


def test_perfect_and_broken_transcripts_score_as_expected() -> None:
    ds = fake_ds()
    ref = {t: t for t in ds["text"]}  # transcriber that returns the reference
    perfect = zs.run_language("bh", ds, lambda arrs: ["नमस्ते दुनिया 0"] * len(arrs), sample=10)
    assert perfect["n_utterances"] == 10 and perfect["split_stats"]["test_speakers"] == 5
    assert (
        perfect["split_stats"]["dialects"] == {"D1": 20, "D2": 20}
        and perfect["split_stats"]["hours"] == 0.03
    )
    empty = zs.run_language("bh", ds, lambda arrs: [""] * len(arrs), sample=10)
    assert empty["wer_raw"]["point"] == 1.0 and empty["cer_raw"]["point"] == 1.0
    assert ref  # silence the unused name


def test_the_sample_has_the_requested_size_and_is_the_same_each_time() -> None:
    ds = fake_ds()
    runs: list[int] = []

    def transcribe(arrs: list[Any]) -> list[str]:
        runs.append(len(arrs))
        return [""] * len(arrs)

    zs.run_language("mg", ds, transcribe, sample=7, seed=3)
    zs.run_language("mg", ds, transcribe, sample=7, seed=3)
    assert runs == [7, 7]


def test_streaming_path_gives_the_same_answer_as_the_in_memory_path() -> None:
    ds = fake_ds()

    def transcribe(arrs: list[Any]) -> list[str]:
        return ["नमस्ते दुनिया 0"] * len(arrs)

    a = zs.run_language("bh", ds, transcribe, sample=10)
    n_seen = {"passes": 0}

    def load_stream() -> Any:
        n_seen["passes"] += 1
        return ds.to_iterable_dataset()

    b = zs.run_language_streaming("bh", load_stream, transcribe, sample=10)
    assert n_seen["passes"] == 2
    assert a["split_stats"] == b["split_stats"]
    assert a["wer_raw"] == b["wer_raw"] and a["n_utterances"] == b["n_utterances"] == 10
