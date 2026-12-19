"""End to end on CPU: a WAV file goes through chunks, windows and a tiny random Whisper model."""

import wave
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from lowres_asr.demo import chunks, make_transcriber, read_wav  # noqa: E402
from lowres_asr.streaming import SAMPLE_RATE, stream  # noqa: E402


def write_wav(path: Path, seconds: float, rate: int = SAMPLE_RATE, channels: int = 1) -> None:
    n = int(seconds * rate) * channels
    pcm = (np.sin(np.arange(n) / 20.0) * 8000).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())


def tiny_whisper() -> object:
    cfg = transformers.WhisperConfig(
        vocab_size=100, d_model=16, encoder_layers=1, decoder_layers=1, encoder_attention_heads=2,
        decoder_attention_heads=2, encoder_ffn_dim=32, decoder_ffn_dim=32, num_mel_bins=80,
        max_source_positions=1500, max_target_positions=32, decoder_start_token_id=1,
        eos_token_id=2,
        pad_token_id=0, bos_token_id=1,
    )  # fmt: skip
    return transformers.WhisperForConditionalGeneration(cfg).eval()


def test_wav_streams_through_a_tiny_model_in_windows(tmp_path: Path) -> None:
    path = tmp_path / "a.wav"
    write_wav(path, 5.0)
    audio = read_wav(path)
    assert len(audio) == 5 * SAMPLE_RATE and abs(audio).max() <= 1.0
    fe = transformers.WhisperFeatureExtractor(feature_size=80)
    transcribe = make_transcriber(
        tiny_whisper(), fe, lambda ids: f"tokens={ids.shape[1]}", max_new_tokens=4
    )
    segs = list(stream(chunks(audio), transcribe, window_s=2.0))
    assert [round(s.start_s, 1) for s in segs] == [0.0, 2.0, 4.0]
    assert segs[-1].end_s == 5.0
    assert all(s.text.startswith("tokens=") and s.decode_s > 0 for s in segs)


def test_wrong_format_is_refused(tmp_path: Path) -> None:
    write_wav(tmp_path / "b.wav", 1.0, rate=8000)
    with pytest.raises(ValueError, match="16 kHz"):
        read_wav(tmp_path / "b.wav")
