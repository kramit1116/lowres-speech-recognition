"""Kaggle kernel (CPU, internet): build the Magahi data plan from RESPIN-S1.0 metadata, apply the
audio filters, write `data_report.json` and `manifest.json`.

Streaming only: nothing is saved but the report and the index manifest (no audio, no text).
The pool is the first POOL_HOURS of `train_clean` in stream order, because audio can only be
reached by reading the stream and the whole split is about 1,066 hours. The report says how many
speakers that prefix holds so the limit is visible. The plan logic is `lowres_asr.datapipe`.
"""

from __future__ import annotations

import glob
import hashlib
import json
import subprocess
import sys
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

DATASET = "rimrafadii/respin-iisc"
CONFIG = "mg"
POOL_HOURS = 120.0
DEV_HOURS = 2.0
TRAIN_HOURS = 40.0
PER_SPEAKER_HOURS = 0.4
SEED = 0


def read_rows(stream: Iterable[dict[str, Any]], pool_hours: float | None = None) -> list[Any]:
    """Metadata rows in stream order; stop once `pool_hours` of audio are collected."""
    from lowres_asr.datapipe import Row

    rows: list[Any] = []
    total = 0.0
    for i, ex in enumerate(stream):
        rows.append(
            Row(
                i,
                str(ex["speaker_id"]),
                str(ex["text"]),
                float(ex["duration"]),
                str(ex.get("gender", "")),
                str(ex.get("dialect", "")),
                str(ex.get("age_group", "")),
            )
        )
        total += float(ex["duration"])
        if pool_hours is not None and total >= pool_hours * 3600:
            break
    return rows


def audio_pass(
    stream: Iterable[dict[str, Any]],
    wanted: dict[int, str],
    decode: Callable[[Any], Any],
    fingerprints: dict[bytes, int],
) -> dict[int, str]:
    """Reasons (by stream index) for the wanted utterances whose audio fails a filter.

    Only wanted rows are decoded. `fingerprints` is shared across splits so a clip that occurs
    twice is dropped the second time, wherever it is."""
    import numpy as np

    from lowres_asr.filters import audio_reason, fingerprint

    bad: dict[int, str] = {}
    last = max(wanted, default=-1)
    for i, ex in enumerate(stream):
        if i > last:
            break
        if i not in wanted:
            continue
        arr = np.asarray(decode(ex["audio"])["array"], dtype=np.float32)
        why = audio_reason(arr)
        if why is None:
            fp = fingerprint(arr)
            if fp in fingerprints:
                why = "duplicate_audio"
            else:
                fingerprints[fp] = i
        if why:
            bad[i] = why
    return bad


def main() -> int:
    import os

    os.chdir("/kaggle/working")
    bundle = glob.glob("/kaggle/input/**/repo.bundle", recursive=True)[0]
    subprocess.run(["git", "clone", "-q", bundle, "/kaggle/working/src"], check=True)
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "-e", "/kaggle/working/src"], check=True
    )
    sys.path.insert(0, "/kaggle/working/src/src")
    from datasets import Audio, load_dataset
    from huggingface_hub import HfApi

    from lowres_asr import datapipe

    revision = HfApi().dataset_info(DATASET).sha or ""
    cols = ["speaker_id", "text", "duration", "gender", "dialect", "age_group"]

    def meta(split: str) -> Any:
        ds = load_dataset(DATASET, CONFIG, split=split, streaming=True, revision=revision)
        return ds.select_columns([c for c in cols if c in (ds.column_names or cols)])

    def audio(split: str) -> Any:
        ds = load_dataset(DATASET, CONFIG, split=split, streaming=True, revision=revision)
        return ds.cast_column("audio", Audio(decode=False))

    t0 = time.time()
    test_rows = read_rows(meta("test"))
    train_rows = read_rows(meta("train_clean"), POOL_HOURS)
    print("metadata", len(test_rows), len(train_rows), round(time.time() - t0), "s", flush=True)

    plan = datapipe.build_plan(
        test_rows,
        train_rows,
        dev_hours=DEV_HOURS,
        train_hours=TRAIN_HOURS,
        per_speaker_hours=PER_SPEAKER_HOURS,
        seed=SEED,
    )
    before = plan.stats()
    decoder = Audio(sampling_rate=16000)
    prints: dict[bytes, int] = {}
    bad: dict[str, dict[int, str]] = {}
    bad["test"] = audio_pass(
        audio("test"), {r.idx: "test" for r in plan.test}, decoder.decode_example, prints
    )
    print("test audio checked", len(bad["test"]), "bad", flush=True)
    wanted = {r.idx: "train" for r in plan.train} | {r.idx: "dev" for r in plan.dev}
    both = audio_pass(audio("train_clean"), wanted, decoder.decode_example, prints)
    bad["train"] = {i: w for i, w in both.items() if wanted[i] == "train"}
    bad["dev"] = {i: w for i, w in both.items() if wanted[i] == "dev"}
    final = datapipe.apply_audio_filters(plan, bad)

    man = datapipe.manifest(final, DATASET, revision, CONFIG)
    Path("manifest.json").write_text(json.dumps(man))
    report = {
        "date": time.strftime("%Y-%m-%d"),
        "dataset": DATASET,
        "revision": revision,
        "config": CONFIG,
        "pool_hours": POOL_HOURS,
        "pool_utterances": len(train_rows),
        "pool_speakers": len({r.speaker for r in train_rows}),
        "settings": {
            "dev_hours": DEV_HOURS,
            "train_hours": TRAIN_HOURS,
            "per_speaker_hours": PER_SPEAKER_HOURS,
            "seed": SEED,
        },
        "dropped": final.dropped,
        "before_audio_filters": before,
        "final": final.stats(),
        "manifest_sha256": hashlib.sha256(Path("manifest.json").read_bytes()).hexdigest(),
    }
    Path("data_report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print(json.dumps(report["final"])[:600], flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
