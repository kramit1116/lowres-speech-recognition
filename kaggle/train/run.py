"""Kaggle kernel (GPU): LoRA fine-tune Whisper on the Magahi train split, score dev and test.

Settings are read from `kaggle/train/config.json` in the repository bundle, so each run is
described by a committed file. `max_steps: 0` skips training and scores the starting model
(the zero-shot row of the comparison). For each seed the kernel writes
`<name>_s<seed>/result.json` (scores with speaker-clustered intervals, by dialect, gender, age
band) and `hypotheses_test.json` (so error analysis needs no GPU). The adapter is kept too.

Audio comes from the data kernel's manifest: stream indices into `train_clean` (train and dev)
and `test`. The manifest checksum is verified before use.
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

POOL_SPLIT = "train_clean"
GROUP_KEYS = ("dialect", "gender", "age_group")


def check_manifest(man: dict[str, Any]) -> None:
    for name in ("train", "dev", "test"):
        want = man[f"{name}_sha256"]
        got = hashlib.sha256(",".join(map(str, man[name])).encode()).hexdigest()
        if got != want:
            raise ValueError(f"manifest split {name} does not match its checksum")


def collect(
    stream: Iterable[dict[str, Any]],
    wanted: set[int],
    decode: Callable[[Any], Any],
) -> dict[int, dict[str, Any]]:
    """Decode audio and keep the metadata of the wanted stream positions only."""
    import numpy as np

    out: dict[int, dict[str, Any]] = {}
    last = max(wanted, default=-1)
    for i, ex in enumerate(stream):
        if i > last:
            break
        if i not in wanted:
            continue
        arr = np.asarray(decode(ex["audio"])["array"], dtype=np.float32)
        out[i] = {
            "audio": arr.astype(np.float16),
            "text": str(ex["text"]),
            "speaker": str(ex["speaker_id"]),
            "groups": {k: str(ex.get(k, "")) for k in GROUP_KEYS},
        }
    return out


def to_examples(rows: dict[int, dict[str, Any]], order: list[int]) -> list[Any]:
    from lowres_asr.train import Example

    return [Example(rows[i]["audio"], rows[i]["text"]) for i in order]


def main() -> int:
    import os

    os.chdir("/kaggle/working")
    bundle = glob.glob("/kaggle/input/**/repo.bundle", recursive=True)[0]
    subprocess.run(["git", "clone", "-q", bundle, "/kaggle/working/src"], check=True)
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "-e", "/kaggle/working/src"], check=True
    )
    # The image ships torchao 0.10, which peft (needs >= 0.16) refuses to import next to LoRA layers.
    # We do not use torchao, so remove it before peft is imported.
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)
    sys.path.insert(0, "/kaggle/working/src/src")
    import numpy as np
    import torch
    from datasets import Audio, load_dataset
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    from lowres_asr import evaluation, train

    t_start = time.time()
    cfg = json.loads(Path("/kaggle/working/src/kaggle/train/config.json").read_text())
    man = json.loads(Path("/kaggle/working/src/results/manifest.json").read_text())
    check_manifest(man)
    dev_n = cfg["dev_sample"]
    rng = np.random.default_rng(0)
    dev_idx = sorted(int(i) for i in rng.choice(man["dev"], min(dev_n, len(man["dev"])), False))

    def stream(split: str) -> Any:
        ds = load_dataset(
            man["dataset"], man["config"], split=split, streaming=True, revision=man["revision"]
        )
        return ds.cast_column("audio", Audio(decode=False))

    decode = Audio(sampling_rate=16000).decode_example
    need_train = cfg["max_steps"] > 0
    pool_wanted = set(dev_idx) | (set(man["train"]) if need_train else set())
    pool = collect(stream(POOL_SPLIT), pool_wanted, decode)
    print("pool collected", len(pool), round(time.time() - t_start), "s", flush=True)
    test = collect(stream("test"), set(man["test"]), decode) if cfg["eval_test"] else {}
    print("test collected", len(test), round(time.time() - t_start), "s", flush=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu").type
    proc = WhisperProcessor.from_pretrained(cfg["init"])
    tok = proc.tokenizer
    tok.set_prefix_tokens(language=cfg["language"], task="transcribe")
    sot = tok.convert_tokens_to_ids("<|startoftranscript|>")

    def features(a: Any) -> Any:
        return proc.feature_extractor(
            np.asarray(a, dtype=np.float32), sampling_rate=16000
        ).input_features[0]

    def transcribe(model: Any, arrays: list[Any]) -> list[str]:
        feats = proc.feature_extractor(
            [np.asarray(a, dtype=np.float32) for a in arrays],
            sampling_rate=16000,
            return_tensors="pt",
        ).input_features.to(dev)
        with (
            torch.no_grad(),
            torch.autocast(device_type=dev, dtype=torch.float16, enabled=dev == "cuda"),
        ):
            ids = model.generate(
                input_features=feats,
                language=cfg["language"],
                task="transcribe",
                num_beams=1,
                max_new_tokens=225,
            )
        return list(proc.batch_decode(ids, skip_special_tokens=True))

    def score_set(model: Any, rows: dict[int, dict[str, Any]], order: list[int]) -> Any:
        hyps: list[str] = []
        for s in range(0, len(order), 16):
            hyps += transcribe(model, [rows[i]["audio"] for i in order[s : s + 16]])
        items = [
            evaluation.Utterance(rows[i]["speaker"], rows[i]["text"], h, rows[i]["groups"])
            for i, h in zip(order, hyps, strict=True)
        ]
        res = evaluation.score(items)
        res["by_group"] = evaluation.score_by_group(items, list(GROUP_KEYS))
        return res, evaluation.hypotheses_record(items)

    for seed in cfg["seeds"]:
        out = Path(f"/kaggle/working/{cfg['name']}_s{seed}")
        out.mkdir(parents=True, exist_ok=True)
        model = WhisperForConditionalGeneration.from_pretrained(cfg["init"])
        model.config.forced_decoder_ids = None
        model.generation_config.forced_decoder_ids = None
        model.config.apply_spec_augment = True
        model.config.mask_time_prob = 0.05
        model.config.mask_feature_prob = 0.0
        history: list[dict[str, float]] = []
        if need_train:
            lora = train.LoraSettings(r=cfg["lora_r"], alpha=2 * cfg["lora_r"])
            settings = train.TrainSettings(
                seed=seed,
                max_steps=cfg["max_steps"],
                batch_size=cfg["batch_size"],
                grad_accum=cfg["grad_accum"],
                lr=cfg["lr"],
                warmup=cfg["warmup"],
                lora=lora,
                augment=train.AugmentConfig(enabled=cfg["augment"]),
            )
            model = train.apply_lora(model, lora)
            order = sorted(man["train"])
            data = to_examples(pool, order)
            col = train.Collator(
                features, lambda t: list(tok(t).input_ids), sot, settings.augment, seed
            )
            history = train.train(
                model,
                data,
                col,
                settings,
                out,
                dev,
                on_log=print,
                max_seconds=cfg["train_minutes"] * 60,
            )
            model = model.merge_and_unload()
        model.to(dev).eval()
        result: dict[str, Any] = {
            "name": cfg["name"],
            "seed": seed,
            "config": cfg,
            "device": dev,
            "date": time.strftime("%Y-%m-%d"),
            "manifest": {k: man[f"{k}_sha256"] for k in ("train", "dev", "test")},
            "history": history,
        }
        dev_order = dev_idx
        result["dev"], _ = score_set(model, pool, dev_order)
        if test:
            result["test"], hyps = score_set(model, test, sorted(man["test"]))
            (out / "hypotheses_test.json").write_text(json.dumps(hyps, ensure_ascii=False))
        result["wall_seconds"] = round(time.time() - t_start)
        (out / "result.json").write_text(json.dumps(result, indent=1, ensure_ascii=False))
        print(seed, json.dumps(result.get("dev", {}).get("normalised", {}))[:300], flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
