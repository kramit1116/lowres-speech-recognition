# lowres-asr: Magahi speech recognition

Fine-tuning a small Whisper model (LoRA, on Kaggle) for Magahi, an Indian language that general speech models handle
badly, with a measured comparison against zero-shot use, speaker-separated evaluation and an error analysis. It also
contains a consent-based recording tool for adding native-speaker data later.

Status: all results below are measured and come from files in `results/`; nothing in this file is estimated. Open items are listed under Limitations.

## Results (test split: 2,165 utterances, 160 speakers, 3.12 h)

WER and CER on text after the repository's normaliser (`src/lowres_asr/normalize.py`); 95 % intervals from a bootstrap that
resamples speakers (`src/lowres_asr/metrics.py`). One seed per row.

| System | WER | CER |
|---|---|---|
| Whisper-small, zero-shot, Hindi language token | 0.925 (0.881 to 0.976) | 0.496 (0.461 to 0.537) |
| Whisper-small + LoRA r32, Hindi token, 1,500 steps | 0.358 (0.339 to 0.380) | 0.137 (0.128 to 0.148) |
| Same recipe, Bengali token (no Hindi start) | 0.366 (0.346 to 0.388) | 0.142 (0.131 to 0.154) |

Raw files: `results/zeroshot-hindi-token_2026-12-17/`, `results/sft-r32-s0_2026-12-16/`, `results/sft-r32-nohindi-s0_2026-12-19/` (scores, per-utterance
hypotheses, error analysis).

Init comparison: the Bengali-token run is 0.008 WER worse than the Hindi-token run (0.366 vs 0.358) and the intervals overlap
almost completely, so with one seed each this is no evidence that the Hindi start helps; by dialect it gives D1 0.242, D2 0.316,
D3 0.374, D4 0.606 (same pattern).

Fine-tuned (Hindi token) test WER by dialect: D1 0.232, D2 0.314, D3 0.374, D4 0.581. Training data is D1 only, so the gap to D4 is the main
finding, not a footnote. By gender 0.354 (F) vs 0.362 (M), intervals overlap. Age groups above 35 have fewer than 10 speakers
in test and are reported as points only in the result file.

Error analysis (`docs/error-analysis.md`): most errors are substitutions (30.9 % of reference words), and the commonest are
spelling variants of the same word (`हइ` vs `हई`), so WER overstates the acoustic error; zero-shot output loops on a repeated
word in 94 of 2,165 utterances.

CPU latency (`results/cpu_latency_2026-12-19/cpu_latency.json`, 60 test utterances, 363 s of audio, one Kaggle CPU kernel with 4 cores, torch 2.11 CPU,
one utterance at a time, adapter merged). Measured on the Bengali-token adapter (the one whose weights were available to that kernel), not on the headline Hindi-token run:

| Precision | Decode p50 / p95 per utterance | Real-time factor | WER on the 60 (95% interval) |
|---|---|---|---|
| fp32 | 6.4 s / 8.4 s | 1.08 | 0.339 (0.258 to 0.430) |
| int8 dynamic quantisation | 4.9 s / 6.3 s | 0.82 | 0.350 (0.258 to 0.466) |

So on 4 CPU cores fp32 runs slower than real time (RTF above 1), and int8 is just under real time; int8 changed WER by +0.011 on 60 utterances, well inside the interval.
Whisper-small on plain PyTorch CPU is therefore borderline for live use; a faster runtime (CTranslate2) was not tried. The Kaggle CPU is not a user's laptop.

## Layout

| Path | What |
|---|---|
| `src/lowres_asr/` | normaliser, metrics, filters, splits, augmentation, LoRA loop, evaluation, error analysis, chunked streaming |
| `src/lowres_asr/recorder/` | consent-gated recording store and local HTTP server |
| `kaggle/` | the kernels that ran on Kaggle (survey, zero-shot, data, training) |
| `results/` | raw outputs with dates; `docs/` design, language choice, data card, error analysis |

## Quickstart

```
pip install -e ".[dev]"      # add ".[ml]" for torch/peft
make check                    # ruff, mypy, pytest
python scripts/error_analysis.py results/sft-r32-s0_2026-12-16/hypotheses_test.json
python -m lowres_asr.recorder.server --prompts prompts.json   # consent-based recorder
```

Data and training need Kaggle (the corpus is streamed there; nothing from it is in this repository).
No API keys are needed for anything here.

## Limitations

- Data: RESPIN read speech (agriculture and banking prompts), 39.85 h of training audio from 127 speakers, all dialect D1.
  Test covers D1 to D4. Results do not describe conversational or noisy speech.
- One seed per row; differences smaller than the intervals should not be read as real.
- The corpus has several spellings for one word, so WER mixes acoustic and spelling errors.
- The trained adapter stays in Kaggle output (not in git), so there is no local CPU demo; latency was measured inside a Kaggle CPU kernel, on 60 utterances and on the Bengali-token adapter only.
- The streaming demo is windowed, not frame-level streaming (`src/lowres_asr/streaming.py`).

Licence: MIT. Dataset licence and source: `docs/data-card.md`.
