"""Kaggle kernel (GPU): zero-shot Whisper on the RESPIN test split of the candidate languages.

For each language a fixed random sample of test utterances is transcribed with the Hindi language
token (Whisper has no token for Bhojpuri, Magahi or Maithili). WER and CER come with
speaker-clustered intervals, raw and normalised. Speakers, dialects and genders are counted over
the whole test split. Output: /kaggle/working/zero_shot_candidates.json. Scoring uses the
repository's own `lowres_asr` package.
"""

from __future__ import annotations

import glob
import json
import random
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

DATASET = "rimrafadii/respin-iisc"  # a Hub mirror of IISc RESPIN-S1.0 (CC BY 4.0 per its card)
LANGS = {"bh": "Bhojpuri", "mg": "Magahi", "mt": "Maithili", "hi": "Hindi (reference)"}
SAMPLE = 300
MODEL = "openai/whisper-small"


def score(refs: Sequence[str], hyps: Sequence[str], speakers: Sequence[str]) -> dict[str, Any]:
    """Raw and normalised WER/CER, each with a speaker-clustered 95 % interval."""
    from lowres_asr import metrics, normalize

    out: dict[str, Any] = {"n_utterances": len(refs), "n_speakers": len(set(speakers))}
    for tag, fix in (("raw", lambda s: " ".join(s.split())), ("normalised", normalize.normalize)):
        r, h = [fix(x) for x in refs], [fix(x) for x in hyps]
        for unit, fn in (("wer", metrics.word_counts), ("cer", metrics.char_counts)):
            counts = [fn(a, b) for a, b in zip(r, h, strict=True)]
            iv = metrics.clustered_bootstrap(list(speakers), counts, n_boot=1000)
            out[f"{unit}_{tag}"] = {
                "point": round(iv.point, 4),
                "low": round(iv.low, 4),
                "high": round(iv.high, 4),
            }
    return out


META = ("speaker_id", "dialect", "gender", "age_group", "domain", "duration")


def split_stats(meta: dict[str, list[Any]], n: int) -> dict[str, Any]:
    return {
        "test_utterances": n,
        "test_speakers": len(set(meta["speaker_id"])),
        "dialects": dict(Counter(meta["dialect"])),
        "gender": dict(Counter(meta["gender"])),
        "hours": round(sum(meta["duration"]) / 3600, 2) if "duration" in meta else None,
    }


def sample_indices(n: int, sample: int = SAMPLE, seed: int = 0) -> list[int]:
    return sorted(random.Random(seed).sample(range(n), min(sample, n)))


def evaluate(
    code: str,
    stats: dict[str, Any],
    arrays: list[Any],
    refs: list[str],
    speakers: list[str],
    transcribe: Callable[[list[Any]], list[str]],
) -> dict[str, Any]:
    hyps: list[str] = []
    for s in range(0, len(arrays), 16):
        hyps += transcribe(arrays[s : s + 16])
    res = score(refs, hyps, speakers)
    res["examples"] = [{"ref": r, "hyp": h} for r, h in list(zip(refs, hyps, strict=True))[:8]]
    return {"language": LANGS.get(code, code), "split_stats": stats, **res}


def run_language(
    code: str,
    ds: Any,
    transcribe: Callable[[list[Any]], list[str]],
    sample: int = SAMPLE,
    seed: int = 0,
) -> dict[str, Any]:
    """`ds` is an in-memory dataset with the whole test split (used by the tests)."""
    meta = ds.remove_columns([c for c in ds.column_names if c not in META])
    stats = split_stats({c: meta[c] for c in meta.column_names}, len(ds))
    rows = ds.select(sample_indices(len(ds), sample, seed))
    arrays = [a["array"] for a in rows["audio"]]
    return evaluate(
        code, stats, arrays, list(rows["text"]), [str(x) for x in rows["speaker_id"]], transcribe
    )


def run_language_streaming(
    code: str,
    load_stream: Callable[[], Any],
    transcribe: Callable[[list[Any]], list[str]],
    sample: int = SAMPLE,
) -> dict[str, Any]:
    """Only the test shards are downloaded (the train splits are hundreds of hours and filled the
    kernel's disk in the second run). Pass 1 reads the metadata columns for the counts, pass 2
    keeps the audio of the sampled utterances only."""
    meta_stream = load_stream()
    cols = [c for c in META if c in (meta_stream.column_names or META)]
    meta: dict[str, list[Any]] = {c: [] for c in cols}
    for ex in meta_stream.select_columns(cols):
        for c in cols:
            meta[c].append(ex[c])
    n = len(meta["speaker_id"])
    keep = set(sample_indices(n, sample))
    arrays: list[Any] = []
    refs: list[str] = []
    speakers: list[str] = []
    for i, ex in enumerate(load_stream()):
        if i in keep:
            arrays.append(ex["audio"]["array"])
            refs.append(ex["text"])
            speakers.append(str(ex["speaker_id"]))
    return evaluate(code, split_stats(meta, n), arrays, refs, speakers, transcribe)


def _writable(d: str) -> bool:
    import os
    import tempfile

    try:
        if not os.path.isdir(d):
            return False
        with tempfile.NamedTemporaryFile(dir=d):
            return True
    except OSError:
        return False


def main() -> int:
    import os

    # Writable scratch space outside the kernel output. /tmp was read-only in the first run
    # (OSError 30 on every language) and /kaggle/working would fill the output with the cache.
    scratch = next((d for d in ("/kaggle/temp", "/dev/shm", "/tmp") if _writable(d)), "/tmp")
    for k, v in (("HF_HOME", f"{scratch}/hf"), ("HF_DATASETS_CACHE", f"{scratch}/hf/datasets")):
        os.environ[k] = v
    os.makedirs(f"{scratch}/hf", exist_ok=True)
    os.chdir("/kaggle/working")
    bundle = glob.glob("/kaggle/input/**/repo.bundle", recursive=True)[0]
    subprocess.run(["git", "clone", "-q", bundle, "/kaggle/working/src"], check=True)
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "-e", "/kaggle/working/src"], check=True
    )
    # An editable install is not visible to this running process: the first three runs failed with
    # "No module named lowres_asr" only after the audio was transcribed. Put the source on the path
    # and fail now.
    sys.path.insert(0, "/kaggle/working/src/src")
    import torch
    from datasets import Audio, load_dataset
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    from lowres_asr import metrics, normalize  # noqa: F401

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    proc = WhisperProcessor.from_pretrained(MODEL)
    model = WhisperForConditionalGeneration.from_pretrained(MODEL).to(dev).eval()

    def transcribe(arrays: list[Any]) -> list[str]:
        feats = proc(arrays, sampling_rate=16000, return_tensors="pt").input_features.to(dev)
        with torch.no_grad():
            ids = model.generate(feats, language="hi", task="transcribe", max_new_tokens=200)
        return list(proc.batch_decode(ids, skip_special_tokens=True))

    results: dict[str, Any] = {
        "date": time.strftime("%Y-%m-%d"),
        "model": MODEL,
        "dataset": DATASET,
        "sample": SAMPLE,
        "device": dev,
        "language_token": "hi",
        "scratch": scratch,
        "languages": {},
    }
    for code in LANGS:
        try:

            def load_stream(code: str = code) -> Any:
                return load_dataset(DATASET, code, split="test", streaming=True).cast_column(
                    "audio", Audio(sampling_rate=16000)
                )

            results["languages"][code] = run_language_streaming(code, load_stream, transcribe)
        except Exception as e:  # noqa: BLE001  one failing language must not lose the others
            import traceback

            results["languages"][code] = {
                "error": repr(e)[:500],
                "trace": traceback.format_exc()[-1500:],
            }
        Path("/kaggle/working/zero_shot_candidates.json").write_text(
            json.dumps(results, indent=1, ensure_ascii=False)
        )
        print(code, str(results["languages"][code])[:300], flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
