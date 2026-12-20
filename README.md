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
| Same recipe, Bengali language token (the same multilingual weights, not a Hindi-fine-tuned start) | 0.366 (0.346 to 0.388) | 0.142 (0.131 to 0.154) |

Raw files: `results/zeroshot-hindi-token_2026-12-17/`, `results/sft-r32-s0_2026-12-16/`, `results/sft-r32-nohindi-s0_2026-12-19/` (scores, per-utterance
hypotheses, error analysis).

Language-token comparison (this is not a Hindi start: both runs begin from the same multilingual Whisper-small, only the language token in the
prompt differs; a Whisper fine-tuned on Hindi first was not tried). The two runs are scored on the same 2,165 utterances, so the paired test applies
(`python -m lowres_asr.paired`, `results/paired_hindi_vs_bengali_token_test_2026-12-19.json`): WER Hindi token minus Bengali token is -0.0078
(95% -0.0142 to -0.0015), CER -0.0048 (-0.0111 to +0.0014). On this test set the Hindi-token run is slightly but consistently better in WER. That the
token is the cause is not shown: each has one training seed, and seed variance is not in the interval. By dialect the Bengali-token run gives D1 0.242, D2 0.316,
D3 0.374, D4 0.606 (same pattern).

Fine-tuned (Hindi token) test WER by dialect: D1 0.232, D2 0.314, D3 0.374, D4 0.581. Training data is D1 only, so the gap to D4 is the main
finding, not a footnote. By gender 0.354 (F) vs 0.362 (M), intervals overlap. Age groups above 35 have fewer than 10 speakers
in test and are reported as points only in the result file.

Error analysis (`docs/error-analysis.md`): most errors are substitutions (30.9 % of reference words), and the commonest are
spelling variants of the same word (`हइ` vs `हई`), so WER overstates the acoustic error; zero-shot output loops on a repeated
word in 94 of 2,165 utterances (rule: after normalisation, at least twice the reference length plus five words; counted by hand-run script, not by repo code).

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
| `src/lowres_asr/demo.py` | streaming demo: a WAV file fed in chunks, windows transcribed as they complete |
| `kaggle/` | the kernels that ran on Kaggle (survey, zero-shot, data, training) |
| `results/` | raw outputs with dates; `docs/` design, language choice, data card, error analysis |

## Quickstart

```
pip install -e ".[dev]"      # add ".[ml]" for torch/peft
make check                    # ruff, mypy, pytest
python scripts/error_analysis.py results/sft-r32-s0_2026-12-16/hypotheses_test.json
python -m lowres_asr.recorder.server --prompts examples/prompts.json   # consent-based recorder (example prompts, written for this repo)
python -m lowres_asr.demo clip.wav --adapter kramit1116/whisper-small-magahi-lora --language hindi --window 8   # streaming demo, CPU
```

The demo needs `.[ml]`, a 16 kHz mono 16-bit WAV and, for the fine-tuned model, the adapter
[kramit1116/whisper-small-magahi-lora](https://huggingface.co/kramit1116/whisper-small-magahi-lora). Without `--adapter` it runs the base model. Its end-to-end path is tested on a tiny random Whisper (`tests/test_demo.py`),
and it was run once on a test clip with the published adapter (Kaggle, 2026-12-20). In the same check the adapter from the Hub gave exactly the saved
text on the first 320 test utterances.

## Architecture

```
RESPIN (Kaggle, streamed) -> kaggle/data: filters, speaker-disjoint splits, manifest
                          -> kaggle/train: LoRA on Whisper-small (src/lowres_asr/train.py) -> adapter, hypotheses_test.json
hypotheses_test.json      -> evaluation.py (WER/CER, speaker-clustered bootstrap) -> result.json, errors.py -> error_analysis.json
adapter + WAV             -> demo.py -> streaming.py (windows) -> text per window
speaker (browser)         -> recorder/server.py -> recorder/store.py (consent first, withdraw deletes) -> export manifest
```

Recorder page (`docs/img/recorder-1440.png`, `docs/img/recorder-390.png`, real screenshots of `python -m lowres_asr.recorder.server`): consent text and
profile first. No answer is preselected: recording starts only when the box is ticked and age group and gender are chosen, and
speakers under 18 are refused, and the saved consent text (version 2) states "I am 18 or older"; the page shows it and `store.py` records it (tested over HTTP).

![Recorder consent page](docs/img/recorder-1440.png)

Data and training need Kaggle (the corpus is streamed there). No audio from it is in this repository; the result files include its test sentences.
No API keys are needed for anything here.

## Limitations

- Data: RESPIN read speech (agriculture and banking prompts), 39.85 h of training audio from 127 speakers, all dialect D1.
  Test covers D1 to D4. Results do not describe conversational or noisy speech.
- One training seed per row (no seed repeats, no augmentation ablation, no CTranslate2); differences smaller than the intervals should not be read as real.
- The corpus has several spellings for one word, so WER mixes acoustic and spelling errors.
- Only the adapter of the Hindi-token run is published. Latency was measured inside a Kaggle CPU kernel, on 60 utterances and on the Bengali-token adapter only.
- The streaming demo (`src/lowres_asr/demo.py`; `main` and `load_model` are tested on a saved tiny checkpoint, the `language=` option only runs on a real Whisper checkpoint) is windowed, not frame-level; its delay is the window plus decode time, and fp32 on 4 cores is slower than real time.
- Result files record date, config and data hashes, not git commit or GPU name (Kaggle logs only); kernels from now on should record them. Dev has 5 speakers, so dev intervals are wide.
- The consent page was checked in Chromium by hand (nothing preselected, the start button enabled only when box, age and gender are set); the record and withdraw steps were not driven by a browser test; its server and store are covered by unit and HTTP tests.

Licence: MIT for the code. The RESPIN-S1.0 sentences in `results/` are by the Indian Institute of Science (IISc), Bengaluru, under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/legalcode.en); source, citation and file list: `docs/data-card.md`.
