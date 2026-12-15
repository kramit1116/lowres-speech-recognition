# Progress

## Done
- Design written (docs/design.md).
- M0: package scaffold, ruff/mypy/pytest via `make check`, versioned normaliser, WER/CER with edit counts,
  speaker-clustered and paired bootstrap (19 tests, checked against jiwer).

## Next
- M1: docs/language-choice.md is provisional (search summaries only; dataset hosts and fetch are blocked here). Write kaggle/language_survey kernel (cards, per-language hours/speakers/licence, zero-shot Whisper small sample WER), submit via jobs/, then finalise the decision. No data work until then.

## Known problems
- Hugging Face and the data hosts are blocked in the build session: all real data and training run in Kaggle.
