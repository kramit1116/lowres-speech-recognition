"""LoRA fine-tuning loop for a Whisper-style seq2seq model, written for resumable Kaggle runs.

The loop is plain PyTorch (no Trainer) so that resume, seeding and the schedule are all visible.
Tokenisation and feature extraction are injected as callables, so the loop is tested with a tiny
random Whisper and no downloads. Nothing here touches the network.
"""

from __future__ import annotations

import json
import random
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from lowres_asr.augment import Audio, AugmentConfig, augment

IGNORE = -100


@dataclass(frozen=True)
class LoraSettings:
    r: int = 32
    alpha: int = 64
    dropout: float = 0.05
    targets: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2")


@dataclass(frozen=True)
class TrainSettings:
    seed: int = 0
    max_steps: int = 2000
    batch_size: int = 16
    grad_accum: int = 2
    lr: float = 1e-3
    warmup: int = 100
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    save_every: int = 250
    fp16: bool = True
    lora: LoraSettings = field(default_factory=LoraSettings)
    augment: AugmentConfig = field(default_factory=AugmentConfig)

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def lr_at(step: int, max_steps: int, warmup: int, peak: float) -> float:
    """Linear warm-up to `peak`, then linear decay to zero at `max_steps`."""
    if step < warmup:
        return peak * (step + 1) / max(1, warmup)
    return peak * max(0.0, (max_steps - step) / max(1, max_steps - warmup))


def label_batch(token_ids: Sequence[Sequence[int]], sot: int) -> torch.Tensor:
    """Pad labels with -100. A leading start token is dropped: the model prepends it itself when it
    shifts the labels right to build the decoder input (Whisper convention)."""
    rows = [list(t[1:]) if t and t[0] == sot else list(t) for t in token_ids]
    width = max((len(r) for r in rows), default=0)
    out = torch.full((len(rows), width), IGNORE, dtype=torch.long)
    for i, r in enumerate(rows):
        out[i, : len(r)] = torch.tensor(r, dtype=torch.long)
    return out


@dataclass
class Example:
    audio: Audio
    text: str


class Collator:
    def __init__(
        self,
        features: Callable[[Audio], np.ndarray],
        encode: Callable[[str], list[int]],
        sot: int,
        aug: AugmentConfig,
        seed: int,
    ) -> None:
        self.features, self.encode, self.sot = features, encode, sot
        self.aug = aug
        self.rng = np.random.default_rng(seed)

    def reseed(self, seed: int) -> None:
        self.rng = np.random.default_rng(seed)

    def __call__(self, batch: Sequence[Example]) -> dict[str, torch.Tensor]:
        feats = [self.features(augment(b.audio, self.aug, self.rng)) for b in batch]
        return {
            "input_features": torch.tensor(np.stack(feats), dtype=torch.float32),
            "labels": label_batch([self.encode(b.text) for b in batch], self.sot),
        }


def batches(n: int, batch_size: int, seed: int, start_step: int = 0) -> Any:
    """Infinite stream of index lists; epoch `e` is shuffled with `seed + e`, so a resumed run
    sees exactly the batches an uninterrupted run would have seen from `start_step` on."""
    per_epoch = max(1, n // batch_size)
    step = start_step
    while True:
        epoch, within = divmod(step, per_epoch)
        order = np.random.default_rng(seed + epoch).permutation(n)
        yield [int(i) for i in order[within * batch_size : (within + 1) * batch_size]]
        step += 1


def apply_lora(model: Any, s: LoraSettings) -> Any:
    from peft import LoraConfig, get_peft_model

    cfg = LoraConfig(
        r=s.r,
        lora_alpha=s.alpha,
        lora_dropout=s.dropout,
        target_modules=list(s.targets),
        bias="none",
    )
    return get_peft_model(model, cfg)


def save_checkpoint(
    path: Path,
    model: Any,
    opt: torch.optim.Optimizer,
    step: int,
    history: list[dict[str, float]],
    scaler: Any = None,
) -> None:
    path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(path / "adapter")
    torch.save(opt.state_dict(), path / "optimizer.pt")
    if (
        scaler is not None and scaler.is_enabled()
    ):  # the fp16 loss scale decides which steps are skipped
        torch.save(scaler.state_dict(), path / "scaler.pt")
    (path / "state.json").write_text(json.dumps({"step": step, "history": history}))


def load_checkpoint(
    path: Path, model: Any, opt: torch.optim.Optimizer, scaler: Any = None
) -> tuple[int, list[Any]]:
    """Restore adapter weights and optimiser; returns (step, history), or (0, []) if none."""
    state = path / "state.json"
    if not state.exists():
        return 0, []
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    weights = load_file(str(path / "adapter" / "adapter_model.safetensors"))
    set_peft_model_state_dict(model, weights)
    opt.load_state_dict(torch.load(path / "optimizer.pt", map_location="cpu"))
    if scaler is not None and scaler.is_enabled() and (path / "scaler.pt").exists():
        scaler.load_state_dict(torch.load(path / "scaler.pt", map_location="cpu"))
    meta = json.loads(state.read_text())
    return int(meta["step"]), list(meta["history"])


def train(
    model: Any,
    data: Sequence[Example],
    collate: Callable[[Sequence[Example]], dict[str, torch.Tensor]],
    s: TrainSettings,
    out_dir: Path,
    device: str,
    on_log: Callable[[dict[str, float]], None] | None = None,
    stop_after: int | None = None,
    max_seconds: float | None = None,
) -> list[dict[str, float]]:
    """Train the LoRA parameters of `model` (already wrapped by `apply_lora`) up to `s.max_steps`.

    Resumes from `out_dir/ckpt` if it exists. `stop_after` ends the call after that many optimiser
    steps in this call (used by the resume test). `max_seconds` stops cleanly when a kernel's time
    budget is spent; the result then records fewer steps than planned."""
    seed_everything(s.seed)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=s.lr, weight_decay=s.weight_decay)
    ckpt = out_dir / "ckpt"
    use_amp = s.fp16 and device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    step, history = load_checkpoint(ckpt, model, opt, scaler)
    model.to(device).train()
    stream = batches(len(data), s.batch_size, s.seed, start_step=step * s.grad_accum)
    done_here = 0
    t0 = time.monotonic()
    while step < s.max_steps and (stop_after is None or done_here < stop_after):
        if max_seconds is not None and time.monotonic() - t0 > max_seconds:
            break
        for g in opt.param_groups:
            g["lr"] = lr_at(step, s.max_steps, s.warmup, s.lr)
        # Dropout and augmentation draw from the global RNGs; reseeding per step makes a resumed run
        # draw what an uninterrupted run would have drawn.
        seed_everything(s.seed * 1_000_003 + step)
        collate_reseed = getattr(collate, "reseed", None)
        if collate_reseed:
            collate_reseed(s.seed * 1_000_003 + step)
        total = 0.0
        for _ in range(s.grad_accum):
            batch = collate([data[i] for i in next(stream)])
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=use_amp):
                loss = model(**batch).loss / s.grad_accum
            scaler.scale(loss).backward()
            total += float(loss.detach())
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, s.max_grad_norm)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        step += 1
        done_here += 1
        rec = {"step": float(step), "loss": total, "lr": opt.param_groups[0]["lr"]}
        history.append(rec)
        if on_log and (step % 25 == 0 or step == s.max_steps):
            on_log(rec)
        if step % s.save_every == 0 or step == s.max_steps:
            save_checkpoint(ckpt, model, opt, step, history, scaler)
    save_checkpoint(ckpt, model, opt, step, history, scaler)
    return history
