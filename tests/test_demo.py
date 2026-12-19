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


def test_main_wires_arguments_and_prints_segments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """What `main` passes to `load_model` and to generate, and what it prints.

    The model is replaced here: a tiny random Whisper has no language tokens, so `language=`
    cannot run on it. `load_model` is tested below on a saved tiny checkpoint.
    """
    import json

    from lowres_asr import demo

    write_wav(tmp_path / "c.wav", 5.0)
    seen: dict[str, object] = {}

    def fake_load(init: str, adapter: Path | None, int8: bool) -> tuple[object, object, object]:
        seen["load"] = (init, adapter, int8)
        return object(), object(), object()

    def fake_make(model: object, fe: object, decode: object, **kw: object):  # type: ignore[no-untyped-def]
        seen["kwargs"] = kw
        return lambda audio: f"{len(audio)} samples"

    monkeypatch.setattr(demo, "load_model", fake_load)
    monkeypatch.setattr(demo, "make_transcriber", fake_make)
    code = demo.main(
        [str(tmp_path / "c.wav"), "--init", "x", "--adapter", "ad", "--language", "bengali"]
        + ["--window", "2", "--int8"]
    )
    out = capsys.readouterr().out.splitlines()
    assert code == 0 and seen["load"] == ("x", Path("ad"), True)
    assert seen["kwargs"] == {
        "language": "bengali", "task": "transcribe", "num_beams": 1, "max_new_tokens": 225
    }  # fmt: skip
    assert len([ln for ln in out if ln.startswith("[")]) == 3 and "32000 samples" in out[0]
    assert json.loads(out[-1])["segments"] == 3


def test_main_reports_an_empty_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from lowres_asr import demo

    write_wav(tmp_path / "d.wav", 0.0)
    monkeypatch.setattr(demo, "load_model", lambda *a: (object(), object(), object()))
    monkeypatch.setattr(demo, "make_transcriber", lambda *a, **k: lambda audio: "")
    assert demo.main([str(tmp_path / "d.wav")]) == 1
    assert "no audio" in capsys.readouterr().err


def save_tiny_checkpoint(folder: Path) -> Path:
    """A tiny random Whisper, byte-level tokenizer and feature extractor, saved like a Hub model."""
    import json

    def byte_chars() -> dict[int, str]:
        keep = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
        chars, extra = keep[:], 0
        for b in range(256):
            if b not in keep:
                keep.append(b)
                chars.append(256 + extra)
                extra += 1
        return dict(zip(keep, map(chr, chars), strict=True))

    folder.mkdir(parents=True)
    (folder / "vocab.json").write_text(
        json.dumps({c: i for i, c in enumerate(byte_chars().values())})
    )
    (folder / "merges.txt").write_text("#version: 0.2\n")
    tok = transformers.WhisperTokenizer(str(folder / "vocab.json"), str(folder / "merges.txt"))
    fe = transformers.WhisperFeatureExtractor(feature_size=80)
    transformers.WhisperProcessor(fe, tok).save_pretrained(folder)
    cfg = transformers.WhisperConfig(
        vocab_size=len(tok), d_model=16, encoder_layers=1, decoder_layers=1,
        encoder_attention_heads=2, decoder_attention_heads=2, encoder_ffn_dim=32,
        decoder_ffn_dim=32, num_mel_bins=80, max_source_positions=1500, max_target_positions=32,
        decoder_start_token_id=1, eos_token_id=2, pad_token_id=0, bos_token_id=1,
    )  # fmt: skip
    transformers.WhisperForConditionalGeneration(cfg).save_pretrained(folder)
    return folder


@pytest.mark.parametrize("int8", [False, True])
def test_load_model_reads_a_saved_checkpoint_and_transcribes(tmp_path: Path, int8: bool) -> None:
    import torch

    from lowres_asr.demo import load_model

    ckpt = save_tiny_checkpoint(tmp_path / "m")
    model, fe, decode = load_model(str(ckpt), None, int8)
    quantized = any("quantized" in type(m).__module__ for m in model.modules())
    assert quantized == int8 and not model.training
    transcribe = make_transcriber(model, fe, decode, max_new_tokens=3)
    assert isinstance(transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32)), str)
    assert torch.is_grad_enabled()  # the transcriber's no_grad did not leak out
