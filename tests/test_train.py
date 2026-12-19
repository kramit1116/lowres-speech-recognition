# ruff: noqa: E402
from pathlib import Path

import numpy as np
import pytest

for _m in ("torch", "peft", "transformers"):
    pytest.importorskip(_m)

import torch
from transformers import WhisperConfig, WhisperForConditionalGeneration

from lowres_asr.augment import AugmentConfig
from lowres_asr.train import (
    IGNORE,
    Collator,
    Example,
    LoraSettings,
    TrainSettings,
    apply_lora,
    batches,
    label_batch,
    lr_at,
    train,
)

SOT, EOT, VOCAB = 1, 2, 40


def tiny_model(seed: int = 0) -> torch.nn.Module:
    torch.manual_seed(seed)
    cfg = WhisperConfig(
        vocab_size=VOCAB,
        num_mel_bins=8,
        d_model=16,
        encoder_layers=1,
        decoder_layers=1,
        encoder_attention_heads=2,
        decoder_attention_heads=2,
        encoder_ffn_dim=32,
        decoder_ffn_dim=32,
        max_source_positions=20,
        max_target_positions=16,
        decoder_start_token_id=SOT,
        pad_token_id=0,
        eos_token_id=EOT,
        bos_token_id=SOT,
    )
    return WhisperForConditionalGeneration(cfg)


def fake_features(a: np.ndarray) -> np.ndarray:
    out = np.zeros((8, 40), dtype=np.float32)
    n = min(len(a), 40)
    out[:, :n] = a[:n]
    return out


def fake_encode(text: str) -> list[int]:
    return [SOT] + [3 + (ord(c) % 30) for c in text] + [EOT]


def data() -> list[Example]:
    rng = np.random.default_rng(0)
    return [
        Example(rng.normal(0, 0.1, 400).astype(np.float32), "ab" * (i % 3 + 1)) for i in range(12)
    ]


def settings(**kw: object) -> TrainSettings:
    base = dict(
        max_steps=6,
        batch_size=4,
        grad_accum=2,
        lr=1e-2,
        warmup=1,
        save_every=2,
        fp16=False,
        lora=LoraSettings(r=4, alpha=8, targets=("q_proj", "v_proj")),
        augment=AugmentConfig(enabled=False),
    )
    base.update(kw)
    return TrainSettings(**base)  # type: ignore[arg-type]


def test_label_batch_drops_leading_sot_and_pads_with_ignore() -> None:
    out = label_batch([[SOT, 5, 6, EOT], [SOT, 7, EOT]], SOT)
    assert out.tolist() == [[5, 6, EOT], [7, EOT, IGNORE]]


def test_lr_schedule_warms_up_then_decays_to_zero() -> None:
    assert lr_at(0, 100, 10, 1.0) == pytest.approx(0.1)
    assert lr_at(9, 100, 10, 1.0) == pytest.approx(1.0)
    assert lr_at(55, 100, 10, 1.0) == pytest.approx(0.5)
    assert lr_at(100, 100, 10, 1.0) == 0.0


def test_batches_resume_sees_same_sequence() -> None:
    full = batches(12, 4, seed=3)
    seq = [next(full) for _ in range(8)]
    resumed = batches(12, 4, seed=3, start_step=5)
    assert [next(resumed) for _ in range(3)] == seq[5:]


def test_epoch_covers_every_example_once() -> None:
    g = batches(12, 4, seed=0)
    seen = sorted(i for _ in range(3) for i in next(g))
    assert seen == list(range(12))


def test_only_lora_parameters_train_and_loss_falls(tmp_path: Path) -> None:
    model = apply_lora(tiny_model(), settings().lora)
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert trainable and all("lora_" in n for n in trainable)
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    col = Collator(fake_features, fake_encode, SOT, AugmentConfig(enabled=False), 0)
    hist = train(model, data(), col, settings(max_steps=30, save_every=30), tmp_path, "cpu")
    assert np.mean([h["loss"] for h in hist[-5:]]) < np.mean([h["loss"] for h in hist[:5]])
    for n, p in model.named_parameters():
        if n not in trainable:
            assert torch.equal(p, before[n]), n
    assert any(not torch.equal(p, before[n]) for n in trainable)


def test_resume_matches_uninterrupted_run(tmp_path: Path) -> None:
    def run(out: Path, stop_after: int | None) -> torch.nn.Module:
        model = apply_lora(tiny_model(), settings().lora)
        col = Collator(fake_features, fake_encode, SOT, AugmentConfig(enabled=False), 0)
        train(model, data(), col, settings(), out, "cpu", stop_after=stop_after)
        return model

    straight = run(tmp_path / "a", None)
    run(tmp_path / "b", 3)  # killed after 3 of 6 steps
    resumed = run(tmp_path / "b", None)
    for (n, p), (_, q) in zip(straight.named_parameters(), resumed.named_parameters(), strict=True):
        if p.requires_grad:
            assert torch.allclose(p, q, atol=1e-6), n


def test_checkpoint_round_trips_the_grad_scaler_state(tmp_path: Path) -> None:
    """The fp16 loss scale must survive a resume, or a resumed run can skip steps an uninterrupted one would not.
    GradScaler only holds state when enabled (CUDA), so a stand-in with the same state_dict interface is used."""
    import torch

    from lowres_asr.train import load_checkpoint, save_checkpoint

    class FakeScaler:
        def __init__(self, scale: float) -> None:
            self.scale = scale

        def is_enabled(self) -> bool:
            return True

        def state_dict(self) -> dict[str, float]:
            return {"scale": self.scale}

        def load_state_dict(self, d: dict[str, float]) -> None:
            self.scale = d["scale"]

    class FakeModel:
        def save_pretrained(self, path: Path) -> None:
            path.mkdir(parents=True)
            (path / "adapter_model.safetensors").write_bytes(b"")

    lin = torch.nn.Linear(1, 1)
    opt = torch.optim.AdamW(lin.parameters())
    save_checkpoint(tmp_path, FakeModel(), opt, 5, [], FakeScaler(2048.0))
    assert torch.load(tmp_path / "scaler.pt")["scale"] == 2048.0
    fresh = FakeScaler(65536.0)
    import lowres_asr.train as t

    # load_checkpoint reads adapter weights through peft; stub that step, the scaler part is what is tested
    import sys
    import types

    peft = types.ModuleType("peft")
    peft.set_peft_model_state_dict = lambda *a, **k: None  # type: ignore[attr-defined]
    st = types.ModuleType("safetensors.torch")
    st.load_file = lambda *a, **k: {}  # type: ignore[attr-defined]
    saved = {k: sys.modules.get(k) for k in ("peft", "safetensors.torch")}
    sys.modules["peft"], sys.modules["safetensors.torch"] = peft, st
    try:
        step, _ = t.load_checkpoint(tmp_path, None, opt, fresh)
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
    assert step == 5 and fresh.scale == 2048.0
