"""Kaggle kernel (CPU): decode speed of the trained adapter, fp32 and int8, on real test audio.

The adapter comes from the output of the `lowres-asr-train` kernel (`kernel_sources`). Each of the
first `N_UTT` test utterances (sorted manifest order) is decoded alone on the CPU, which is how the
streaming demo calls the model. Writes `cpu_latency.json`: per-utterance decode time, real-time
factor (decode seconds divided by audio seconds), WER/CER on this small sample (a sanity check that
int8 did not break the model, not a headline result), and the CPU the numbers were measured on.
"""

from __future__ import annotations

import glob
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

N_UTT = 60


def summarise(times: list[float], durations: list[float]) -> dict[str, float]:
    """Latency and real-time factor summary for one decoding mode."""
    if not times or len(times) != len(durations):
        raise ValueError("need one duration per decode time")
    ordered = sorted(times)
    p95 = ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))]
    return {
        "n": len(times),
        "audio_seconds": round(sum(durations), 2),
        "decode_p50_s": round(statistics.median(times), 3),
        "decode_p95_s": round(p95, 3),
        "rtf": round(sum(times) / sum(durations), 3),
    }


def main() -> int:
    os.chdir("/kaggle/working")
    bundle = glob.glob("/kaggle/input/**/repo.bundle", recursive=True)[0]
    subprocess.run(["git", "clone", "-q", bundle, "/kaggle/working/src"], check=True)
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)
    sys.path.insert(0, "/kaggle/working/src/src")
    import numpy as np
    import torch
    from datasets import Audio, load_dataset
    from peft import PeftModel
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    from lowres_asr import evaluation

    cfg_path = glob.glob("/kaggle/input/**/result.json", recursive=True)
    adapter_cfg = glob.glob("/kaggle/input/**/ckpt/adapter/adapter_config.json", recursive=True)
    if not cfg_path or not adapter_cfg:
        raise FileNotFoundError("adapter or result.json missing from the train kernel output")
    train_cfg = json.loads(Path(cfg_path[0]).read_text())["config"]
    adapter_dir = str(Path(adapter_cfg[0]).parent)
    language = train_cfg["language"]
    man = json.loads(Path("/kaggle/working/src/results/manifest.json").read_text())
    wanted = sorted(man["test"])[:N_UTT]
    last = max(wanted)
    ds = load_dataset(
        man["dataset"], man["config"], split="test", streaming=True, revision=man["revision"]
    ).cast_column("audio", Audio(decode=False))
    decode = Audio(sampling_rate=16000).decode_example
    rows: dict[int, Any] = {}
    for i, ex in enumerate(ds):
        if i > last:
            break
        if i in set(wanted):
            rows[i] = ex
    audio = {i: np.asarray(decode(rows[i]["audio"])["array"], dtype=np.float32) for i in wanted}

    proc = WhisperProcessor.from_pretrained(train_cfg["init"])
    torch.set_num_threads(os.cpu_count() or 1)
    base = WhisperForConditionalGeneration.from_pretrained(train_cfg["init"])
    base.config.forced_decoder_ids = None
    base.generation_config.forced_decoder_ids = None
    fp32 = PeftModel.from_pretrained(base, adapter_dir).merge_and_unload().eval()
    int8 = torch.quantization.quantize_dynamic(fp32, {torch.nn.Linear}, dtype=torch.qint8).eval()

    def run(model: Any) -> dict[str, Any]:
        times: list[float] = []
        durs: list[float] = []
        items = []
        for i in wanted:
            a = audio[i]
            feats = proc.feature_extractor(a, sampling_rate=16000, return_tensors="pt")
            t0 = time.perf_counter()
            with torch.no_grad():
                ids = model.generate(
                    input_features=feats.input_features,
                    language=language,
                    task="transcribe",
                    num_beams=1,
                    max_new_tokens=225,
                )
            times.append(time.perf_counter() - t0)
            durs.append(len(a) / 16000)
            hyp = proc.batch_decode(ids, skip_special_tokens=True)[0]
            r = rows[i]
            groups = {k: str(r.get(k, "")) for k in ("dialect", "gender", "age_group")}
            items.append(evaluation.Utterance(str(r["speaker_id"]), str(r["text"]), hyp, groups))
        score = evaluation.score(items)["normalised"]
        return {"timing": summarise(times, durs), "score_on_sample": score}

    run(fp32)  # warm-up pass, discarded
    out = {
        "adapter_run": train_cfg["name"],
        "language_token": language,
        "n_utterances": len(wanted),
        "cpu": platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count(),
        "torch": torch.__version__,
        "date": time.strftime("%Y-%m-%d"),
        "fp32": run(fp32),
        "int8_dynamic": run(int8),
    }
    Path("/kaggle/working/cpu_latency.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out)[:1500], flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
