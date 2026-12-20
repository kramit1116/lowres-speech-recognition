"""Streaming transcription demo for CPU, over a WAV file.

    python -m lowres_asr.demo recording.wav --adapter path/to/ckpt/adapter \\
        --language hindi --window 8 [--int8]

The file (16 kHz, mono, 16-bit) is fed in 0.5 s chunks as if it came from a microphone; each
window of `--window` seconds is transcribed when it is complete and printed at once, with its
decode time. Whisper is not a streaming model: the delay of a segment is the window length plus
the decode time, and a word cut by a window edge can be misread. Without `--adapter` the base
model is used. The adapter is a folder from `kaggle/train`, or the Hub id
kramit1116/whisper-small-magahi-lora."""

from __future__ import annotations

import argparse
import json
import sys
import wave
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np

from .streaming import SAMPLE_RATE, real_time_factor, stream


def read_wav(path: Path) -> np.ndarray:
    """16 kHz mono 16-bit PCM as float32 in [-1, 1]; anything else is refused, not resampled."""
    with wave.open(str(path), "rb") as w:
        if w.getframerate() != SAMPLE_RATE or w.getnchannels() != 1 or w.getsampwidth() != 2:
            raise ValueError("need a 16 kHz, mono, 16-bit WAV file")
        raw = w.readframes(w.getnframes())
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0


def chunks(audio: np.ndarray, chunk_s: float = 0.5) -> Iterator[np.ndarray]:
    step = int(chunk_s * SAMPLE_RATE)
    for i in range(0, len(audio), step):
        yield audio[i : i + step]


def make_transcriber(
    model: Any, feature_extractor: Any, decode: Callable[[Any], str], **generate_kwargs: Any
) -> Callable[[np.ndarray], str]:
    """Turn a Whisper-style model into the `audio -> text` function `streaming.stream` expects."""
    import torch

    def transcribe(audio: np.ndarray) -> str:
        feats = feature_extractor(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt")
        with torch.no_grad():
            ids = model.generate(input_features=feats.input_features, **generate_kwargs)
        return decode(ids)

    return transcribe


def load_model(init: str, adapter: Path | None, int8: bool) -> tuple[Any, Any, Any]:
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    proc = WhisperProcessor.from_pretrained(init)
    model = WhisperForConditionalGeneration.from_pretrained(init)
    model.config.forced_decoder_ids = None
    model.generation_config.forced_decoder_ids = None
    if adapter is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter)).merge_and_unload()
    model.eval()
    if int8:
        model = torch.quantization.quantize_dynamic(
            model, {torch.nn.Linear}, dtype=torch.qint8
        ).eval()
    return (
        model,
        proc.feature_extractor,
        lambda ids: proc.batch_decode(ids, skip_special_tokens=True)[0],
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("wav", type=Path)
    ap.add_argument("--init", default="openai/whisper-small")
    ap.add_argument("--adapter", type=Path)
    ap.add_argument("--language", default="hindi")
    ap.add_argument("--window", type=float, default=8.0)
    ap.add_argument("--int8", action="store_true")
    a = ap.parse_args(argv)
    audio = read_wav(a.wav)
    model, fe, decode = load_model(a.init, a.adapter, a.int8)
    transcribe = make_transcriber(
        model, fe, decode, language=a.language, task="transcribe", num_beams=1, max_new_tokens=225
    )
    segs = []
    for seg in stream(chunks(audio), transcribe, a.window):
        segs.append(seg)
        print(
            f"[{seg.start_s:6.1f}-{seg.end_s:6.1f}s] {seg.text}   (decode {seg.decode_s:.2f}s)",
            flush=True,
        )
    if not segs:
        print("no audio", file=sys.stderr)
        return 1
    print(json.dumps({"real_time_factor": round(real_time_factor(segs), 3), "segments": len(segs)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
