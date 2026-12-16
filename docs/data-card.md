# Data card: Magahi speech (RESPIN-S1.0 mirror)

Numbers below come from `results/data_report.json` (Kaggle kernel `lowres-asr-data`, 2026-12-16, CPU, streaming).
The manifest (`results/manifest.json`, sha256 `b2afba71...` in the report) holds only stream indices per split with
their own sha256; no audio and no text is in this repository.

## Source and licence

- Dataset: `rimrafadii/respin-iisc` on the Hugging Face Hub, config `mg` (Magahi), pinned revision
  `9a211ea7445f76995f2d4786abb410033755410d`. It mirrors IISc RESPIN-S1.0. Licence on the card: CC BY 4.0.
- The mirror is third party. The licence has to be compared with the IISc catalogue entry before any redistribution of
  audio. This repository redistributes none.
- Read speech: speakers read prompt sentences from two domains (agriculture, banking). It is not conversation.

## Splits

| Split | Utterances | Hours | Speakers | Distinct sentences | Source split |
|---|---:|---:|---:|---:|---|
| train | 27,017 | 39.85 | 127 | 4,137 | `train_clean` |
| dev | 2,052 | 2.76 | 5 | 1,689 | `train_clean` |
| test | 2,165 | 3.12 | 160 | 635 | `test` (the corpus's own test split) |

Rules (tests in `tests/test_splits.py`, `tests/test_datapipe.py`):

1. Test is the corpus's own test split, frozen before any training. No train or dev speaker appears in it and
   no train or dev sentence equals a test sentence (0 rows dropped for either reason, because the source splits were already disjoint).
2. Dev is made of whole held-out speakers; every other row carrying a dev sentence was removed from train
   (32,563 rows). All 206 speakers read from the same 5,839 prompts, so a speaker-only split would leak text.
3. Train is thinned to 40 h with a cap of 0.4 h per speaker (22,380 rows dropped for budget or cap), seed 0.

## Filters and what they removed

| Filter | Rows removed |
|---|---:|
| characters per second out of bounds (test / train) | 6 / 138 |
| duration outside 1 to 30 s (train) | 4 |
| sentence shared with dev (train) | 32,563 |
| over the 40 h budget or speaker cap (train) | 22,380 |
| audio silent (test / train) | 20 / 92 |
| audio clipped (test / train) | 2 / 2 |

Model-based filtering was rejected (it removes hard cases). The first data run emptied the train split because of
a splitter bug; see `docs/progress.md` and `docs/design.md` section 10.

## Known gaps (read before trusting any number)

- **Dialect mismatch.** The pool is the first 120 h of `train_clean` in stream order (audio is only reachable by
  streaming). Train and dev are 100 % dialect D1. The test split has D1 570, D2 574, D3 539, D4 482 utterances.
  Results on D2 to D4 measure transfer to dialects the model never saw. Reported by dialect, not averaged away.
- Dev has only 5 speakers (two genders, four age bands): dev WER is a noisy checkpoint-selection signal, not a result.
- Train covers 127 of 206 pool speakers; age bands 60+ and 56 to 60 are small.
- Gender is balanced in train (13,169 F / 13,848 M). Test: 1,101 F / 1,064 M.
- Read speech on two domains: expect weaker results on spontaneous speech. Not tested.
- No recordings of our own are in any split. The recording tool (`lowres_asr.recorder`) is separate and collected nothing.
