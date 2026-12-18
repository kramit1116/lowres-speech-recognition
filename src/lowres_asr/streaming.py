"""Chunked pseudo-streaming transcription for CPU.

Whisper is not a streaming model. The demo cuts audio into fixed windows with a small overlap-free
hop, transcribes each window as soon as it is complete, and joins the texts. This is honest about
what it is: latency is the window length plus the decode time, not a frame-level stream.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass

import numpy as np

SAMPLE_RATE = 16_000


@dataclass(frozen=True)
class Segment:
    start_s: float
    end_s: float
    text: str
    decode_s: float


def windows(
    chunks: Iterable[np.ndarray], window_s: float = 8.0, sample_rate: int = SAMPLE_RATE
) -> Iterator[tuple[float, np.ndarray]]:
    """Group incoming audio chunks into windows of `window_s` seconds; the last may be shorter."""
    if window_s <= 0:
        raise ValueError("window_s must be positive")
    size = int(window_s * sample_rate)
    buf = np.zeros(0, dtype=np.float32)
    offset = 0
    for chunk in chunks:
        buf = np.concatenate([buf, np.asarray(chunk, dtype=np.float32)])
        while len(buf) >= size:
            yield offset / sample_rate, buf[:size]
            buf = buf[size:]
            offset += size
    if len(buf) > 0:
        yield offset / sample_rate, buf


def stream(
    chunks: Iterable[np.ndarray],
    transcribe: Callable[[np.ndarray], str],
    window_s: float = 8.0,
    clock: Callable[[], float] | None = None,
) -> Iterator[Segment]:
    """Transcribe each window as it completes and yield the segment with its decode time."""
    import time

    now = clock or time.perf_counter
    for start, audio in windows(chunks, window_s):
        t0 = now()
        text = transcribe(audio)
        dt = now() - t0
        yield Segment(start, start + len(audio) / SAMPLE_RATE, text.strip(), dt)


def real_time_factor(segments: Iterable[Segment]) -> float:
    """Total decode time divided by total audio time; below 1 means faster than real time."""
    segs = list(segments)
    audio = sum(s.end_s - s.start_s for s in segs)
    if audio <= 0:
        raise ValueError("no audio")
    return sum(s.decode_s for s in segs) / audio
