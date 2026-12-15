# Progress

## Done
- Design written (docs/design.md).
- M0: package scaffold, ruff/mypy/pytest via `make check`, versioned normaliser, WER/CER with edit counts,
  speaker-clustered and paired bootstrap (19 tests, checked against jiwer).

## Next
- M1: docs/language-choice.md is provisional (search summaries only; dataset hosts and fetch are blocked here). Write kaggle/language_survey kernel (cards, per-language hours/speakers/licence, zero-shot Whisper small sample WER), submit via jobs/, then finalise the decision. No data work until then.

## Known problems
- Hugging Face and the data hosts are blocked in the build session: all real data and training run in Kaggle.

## Zero-shot kernel first run failed (2026-12-15)
- Kernel lowres-asr-zeroshot (job -8) finished, but `zero_shot_candidates.json` has an error for all four languages: `OSError 30 Read-only file system` under `/tmp/hf/datasets` while `load_dataset` was preparing the data. No WER number exists yet. The cache now goes to `/kaggle/temp` (then `/dev/shm`, then `/tmp`) and the chosen directory is written to the result as `scratch`. Resubmitted.
- docs/language-choice.md stays provisional until a result with numbers is in.
