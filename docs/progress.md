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

## 2026-12-15 zero-shot kernel, second failure and third submission
- Run two (job -12, collected via -13): every language failed with `No space left on device` in `/dev/shm`: `load_dataset(config)` downloaded
  the train splits too (hundreds of hours). The kernel now streams the test split only (two passes: metadata columns for the counts,
  then audio of the 300 sampled utterances). Test: the streaming path gives the same answer as the in-memory path.
- Resubmitted via job -14. Next: collect it, save `results/zero_shot_candidates.json`, finalise `docs/language-choice.md`.

## 2026-12-16 zero-shot kernel, third run collected (job -15): still no number
- All four languages failed with `No module named 'lowres_asr'` after about 200 s each (audio streamed, 300 utterances transcribed, then scoring imported the package). Cause: `pip install -e` in the running process is not importable. Fix: `sys.path.insert(0, "/kaggle/working/src/src")` and import `lowres_asr` right after the clone, before any model or data work (checked here with a fresh clone). Resubmit when a GPU slot is free (defect-inspection-service and small-model-training kernels held both on 2026-12-16 01:15 UTC).

## 2026-12-16 recording tool, waiting for a GPU slot
- Done while both Kaggle GPU slots were held by other projects: `lowres_asr.recorder` (consent-gated store, withdrawal deletes audio, stdlib HTTP server, recording page), 7 tests. Run: `python -m lowres_asr.recorder.server --prompts examples/prompts.json`.
- Next: resubmit the zero-shot kernel when a slot is free, then the data kernel. Still to write: README section on the recorder, data card.

## 2026-12-16 zero-shot kernel submitted a fourth time (job -16)
- Kernel lowres-asr-zeroshot with the import-path fix, submitted 04:15 UTC. Collect with kaggle-collect as job -17; save `results/zero_shot_candidates.json`, finalise `docs/language-choice.md`, then the data kernel.

## 2026-12-16 zero-shot result in (job -17), language chosen
- Zero-shot numbers collected (`results/zero_shot_candidates.json`). Magahi chosen (tie with Maithili on WER, more hours); docs/language-choice.md finalised. M1 done.
- Next: M2 data kernel for Magahi (splits, filters, normalisation, data card).

## 2026-12-16 data kernel submitted (job -19)
- `lowres_asr.datapipe` (plan from metadata: text filters, leak removal against the frozen test split, dev by speaker-sentence components, train thinned with a per-speaker cap) and `kaggle/data/run.py` (streams RESPIN Magahi, audio filters, writes `data_report.json` and `manifest.json`). 8 new tests.
- Found and fixed: the `data/` ignore rule hid `kaggle/data` (first submit failed on a missing folder).
- Pool is the first 120 h of `train_clean` in stream order (audio is only reachable by streaming); the report lists how many speakers that holds. Next: collect kernel lowres-asr-data, save `results/data_report.json`, write docs/data-card.md and docs/data.md, then M3 training kernel.

## 2026-12-16 data kernel first run: empty train split, fixed (job -20, resubmitted as job -21)
- Result of job -19: train 0 utterances, dev 119 h. Cause: in a read-speech corpus where all 206 speakers share 5,839 prompts the speaker-sentence graph is one connected component, so `make_splits` gave the whole component to dev. Test split was fine (3.12 h, 160 speakers, 4 dialects). The raw report is not saved in results/ because it is wrong.
- Fix: `splits.make_speaker_splits` (whole held-out speakers for dev, then drop other rows carrying a dev sentence), regression test with a shared prompt pool. Resubmitted 05:57 UTC. Next: collect lowres-asr-data (kaggle-collect as job -22), save results/data_report.json + manifest.json, check train hours and dev sentences removed, write docs/data-card.md, then M3.

## 2026-12-16 data kernel collected (job -22): M2 done; M3 code written
- Train 39.85 h / 127 speakers (all dialect D1), dev 2.76 h / 5 speakers, test 3.12 h / 160 speakers (D1 to D4). `results/data_report.json`, `results/manifest.json`, `docs/data-card.md`. The dialect mismatch (train D1 only, test D1 to D4) is the main caveat for every later number.
- M3 code: `augment.py` (speed, white/pink noise), `train.py` (LoRA loop, seeded batches, exact resume, time box), `evaluation.py` (clustered intervals, by group), `kaggle/train/run.py` + `config.json`. 70 tests pass locally with a tiny random Whisper.
- A first kernel run (smoke config: 30 steps) is submitted as job -23 to shake out the Kaggle-only parts (tokenizer, streaming, generate). Next: collect it, fix what breaks, then run the real config (1500 steps, seed 0) and the zero-shot row (`max_steps: 0`).

## 2026-12-16 smoke run (job -23) failed on a stale bundle
- Kernel cloned an old commit (a22b9c1) because `kaggle/train` had no `dataset-metadata.json`, so the runner never re-versioned `lowres-asr-src`; the import of `lowres_asr.evaluation` failed. Added the metadata file. Resubmitted as job -25 (smoke config unchanged). Next: collect, check dev/test scores, then real config (sft-r32-s0, 1500 steps) and zero-shot (max_steps 0).

## 2026-12-16 smoke run (job -25) failed on torchao; resubmitted as job -27
- Job -25 ran the right commit: pool (27,057 utterances) and test (2,165) streamed in about 5 min, then `get_peft_model` failed: the Kaggle image has torchao 0.10 and peft needs 0.16 or newer. `run.py` now uninstalls torchao (not used) before peft is imported. Resubmitted 09:05 UTC (job -27, smoke config). Next: collect (kaggle-collect as job -28), check dev/test scores and generate paths, then real config (sft-r32-s0, 1500 steps) and zero-shot (max_steps 0).

## 2026-12-16 smoke run (job -27) passed
- Pool, test, LoRA training, generation and scoring all work on Kaggle (30 steps, 809 s). Smoke scores (pipeline check only, not a result): dev WER 0.450 (40 utts), test WER 0.520 / CER 0.199 with Hindi init. Raw files in results/smoke_2026-12-16/.
- Real config sft-r32-s0 (1500 steps, 240 min box, dev sample 400) committed and submitted; zero-shot (max_steps 0) goes next when a GPU slot is free.

## 2026-12-17 real run sft-r32-s0 collected (job -30)
- Whisper-small, LoRA r32, Hindi language token, 1,500 steps (8,446 s on a T4), augmentation on, seed 0, one seed. Raw: `results/sft-r32-s0_2026-12-16/`.
- Dev (400 utts, 5 speakers): WER 0.2255 (0.195 to 0.2585), CER 0.0889. Test (2,165 utts, 160 speakers): WER 0.3583 (0.3387 to 0.3802), CER 0.1373 (0.1281 to 0.1477).
- By dialect, test WER: D1 0.232 (the only training dialect), D2 0.314, D3 0.374, D4 0.581. The gap to D4 is the main finding so far. By gender 0.354 (F) vs 0.362 (M); old age bands have few speakers.
- Training loss ends near 0.04 while dev WER is 0.23: strong fitting of one dialect; no overfitting check beyond dev yet.
- Next: zero-shot row (config set to max_steps 0, job -31), then the non-Hindi-token init comparison, error analysis, model card, CPU demo, latency, README.

## 2026-12-18 zero-shot row collected (job -32)
- Whisper-small zero-shot, Hindi language token, no training: test WER 0.925 (0.881 to 0.976), CER 0.496. Raw: `results/zeroshot-hindi-token_2026-12-17/`. D2 0.742, D1 0.929, D3 1.065, D4 1.019 (WER above 1 means many insertions).
- Config set to the init comparison (sft-r32-nohindi-s0: Bengali token, same recipe) and submitted. Next: collect it, then error analysis, README, model card, CPU demo, latency.

## 2026-12-18 error analysis, streaming code, README
- Done: `lowres_asr.errors` + `scripts/error_analysis.py` (results saved for the fine-tuned and zero-shot runs), `docs/error-analysis.md`, `lowres_asr.streaming` (windowed pseudo-streaming, RTF), README, model card. 80 tests, ruff and mypy clean.
- Init comparison (Bengali token, config already set) submitted twice (jobs -33, -34); both refused by Kaggle ("not accepted", most likely GPU slots full). Resubmit later.
- Still to do: collect the init comparison, add its row; CPU demo script and latency need the trained adapter (kept in Kaggle output only, over the 3 MB collect limit): a kernel with `kernel_sources` pointing at lowres-asr-train could measure it on CPU; docs/design.md finish ("what failed"); CI workflow; commit count is low (about 60, target 80+).

## 2026-12-19 CPU latency collected (job -41/-42)
- Kernel lowres-asr-latency: fp32 RTF 1.08 (p50 6.4 s), int8 RTF 0.82 (p50 4.9 s), 60 utterances, Bengali-token adapter. Raw in `results/cpu_latency_2026-12-19/`. README, model card updated.
- Next: CI on claude/ci, review stage. Commit count about 72.
