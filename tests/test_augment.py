import numpy as np
import pytest

from lowres_asr.augment import AugmentConfig, add_noise, augment, make_noise, speed_perturb


def tone(n: int = 16000) -> np.ndarray:
    return np.sin(np.linspace(0, 200, n)).astype(np.float32)


def test_speed_changes_length_inversely() -> None:
    x = tone()
    assert len(speed_perturb(x, 1.1)) == round(16000 / 1.1)
    assert len(speed_perturb(x, 0.9)) == round(16000 / 0.9)
    assert np.array_equal(speed_perturb(x, 1.0), x)


def test_speed_rejects_nonpositive() -> None:
    with pytest.raises(ValueError):
        speed_perturb(tone(), 0.0)


@pytest.mark.parametrize("snr", [0.0, 10.0, 20.0])
def test_noise_hits_requested_snr(snr: float) -> None:
    x = tone()
    noise = make_noise(len(x), "white", np.random.default_rng(0))
    y = add_noise(x, noise, snr)
    added = y.astype(np.float64) - x
    measured = 10 * np.log10(np.mean(x.astype(np.float64) ** 2) / np.mean(added**2))
    assert measured == pytest.approx(snr, abs=0.05)


def test_pink_noise_has_more_low_frequency_energy() -> None:
    n = make_noise(2**14, "pink", np.random.default_rng(1))
    spec = np.abs(np.fft.rfft(n)) ** 2
    assert spec[1:100].mean() > 10 * spec[-1000:].mean()


def test_silence_stays_silence() -> None:
    z = np.zeros(1000, dtype=np.float32)
    assert not add_noise(z, np.ones(1000, dtype=np.float32), 10).any()


def test_augment_is_deterministic_and_can_be_disabled() -> None:
    x = tone()
    cfg = AugmentConfig()
    a = augment(x, cfg, np.random.default_rng(5))
    b = augment(x, cfg, np.random.default_rng(5))
    assert np.array_equal(a, b)
    assert augment(x, AugmentConfig(enabled=False), np.random.default_rng(5)) is x


def test_unknown_noise_kind() -> None:
    with pytest.raises(ValueError):
        make_noise(10, "brown", np.random.default_rng(0))
