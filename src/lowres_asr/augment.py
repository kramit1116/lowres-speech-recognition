"""Waveform augmentation: speed perturbation and additive noise at a random SNR.

SpecAugment is not here: it is switched on in the Whisper config (`apply_spec_augment`).
The noise is generated (white and pink), so no noise corpus and no extra licence is involved;
the model card says so. All functions are deterministic given the `numpy.random.Generator`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

Audio = NDArray[np.float32]


def speed_perturb(x: Audio, factor: float) -> Audio:
    """Resample by linear interpolation so the clip plays `factor` times faster (pitch moves too).

    Same as sox `speed`: factor 1.1 shortens the clip to 1/1.1 of its length."""
    if factor <= 0:
        raise ValueError("factor must be positive")
    if factor == 1.0 or len(x) == 0:
        return x.astype(np.float32, copy=True)
    n_out = max(1, round(len(x) / factor))
    pos = np.linspace(0, len(x) - 1, n_out)
    return np.interp(pos, np.arange(len(x)), x).astype(np.float32)


def make_noise(n: int, kind: str, rng: np.random.Generator) -> Audio:
    white = rng.standard_normal(n)
    if kind == "white":
        return white.astype(np.float32)
    if kind == "pink":
        spec = np.fft.rfft(white)
        f = np.arange(len(spec), dtype=np.float64)
        f[0] = 1.0
        out: NDArray[np.float64] = np.fft.irfft(spec / np.sqrt(f), n)
        return out.astype(np.float32)
    raise ValueError(f"unknown noise kind: {kind}")


def add_noise(x: Audio, noise: Audio, snr_db: float) -> Audio:
    """Mix `noise` into `x` so that 10*log10(P_signal / P_noise) equals `snr_db`."""
    p_sig = float(np.mean(x.astype(np.float64) ** 2))
    p_noise = float(np.mean(noise.astype(np.float64) ** 2))
    if p_sig == 0.0 or p_noise == 0.0:
        return x.astype(np.float32, copy=True)
    scale = float(np.sqrt(p_sig / (p_noise * 10 ** (snr_db / 10))))
    mixed: Audio = (x + scale * noise).astype(np.float32)
    return mixed


@dataclass(frozen=True)
class AugmentConfig:
    speeds: tuple[float, ...] = (0.9, 1.0, 1.1)
    noise_prob: float = 0.3
    snr_db: tuple[float, float] = (5.0, 20.0)
    enabled: bool = True


def augment(x: Audio, cfg: AugmentConfig, rng: np.random.Generator) -> Audio:
    if not cfg.enabled:
        return x
    y = speed_perturb(x, float(rng.choice(cfg.speeds)))
    if rng.random() < cfg.noise_prob:
        kind = "white" if rng.random() < 0.5 else "pink"
        y = add_noise(y, make_noise(len(y), kind, rng), float(rng.uniform(*cfg.snr_db)))
    return y
