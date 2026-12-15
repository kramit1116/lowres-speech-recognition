# Language choice (M1) - PROVISIONAL, not yet decided

Status 2026-12-15: the build session cannot open the dataset pages (Hugging Face, AIKosh, Vaani and IISc hosts do
not resolve here), so only search-result summaries were available. Nothing below was read from an official dataset
card. Every row marked "unverified" must be confirmed in a Kaggle kernel or from the card before the decision.

## What search results said (unverified)

| Source | Languages of interest | What was reported | Licence | Status |
|---|---|---|---|---|
| RESPIN-S1.0 (IISc SPIRE Lab, NeurIPS 2025 D&B) | Bhojpuri, Magahi, Maithili (nine languages in all) | read speech, 10,000+ hours total, 38+ dialects, agriculture and finance domains, crowdsourced; baselines TDNN-HMM, E-Branchformer, Whisper, wav2vec2 | not found; check card | per-language hours and speakers unverified |
| Project Vaani (IISc/ARTPARK) | Bhojpuri, Magahi, Maithili | spontaneous speech from image prompts, 835 h transcribed over all languages | CC BY 4.0 (per listing) | per-language hours unverified |
| SYSPIN S1.0 (IISc) | all three | TTS corpus, one speaker, 47+ h per language | CC BY 4.0 | single speaker: not usable for ASR evaluation |
| Awadhi/Bhojpuri/Braj/Magahi corpus (CivicDataLab, AIKosh) | Bhojpuri, Magahi | about 18 h, 40 speakers | CC BY-NC-SA 4.0 | non-commercial: excluded |
| ASRU 2023 MADASR | Bhojpuri (Magahi, Maithili in the same challenge) | Hindi IndicWhisper zero-shot on Bhojpuri dev 50.3 % WER; about 17 % after fine-tuning | challenge data | one reported number, secondary source |
| Dialect Matters, arXiv 2601.04373 | Bhojpuri, Maithili, Magadhi | zero-shot cross-dialect ASR transfer on Vaani | n/a | tables not read |

## Decision rule (from docs/design.md 3.1)

Enough clean, speaker-labelled, openly licensed hours for a test set of about 2 h and a training set ten times larger;
among those, the worst zero-shot error; ties to better demographic labels.

## Decision

Not made. RESPIN (read speech, dialect labels, speakers) is the likeliest main source for all three; the choice
among the three then depends on per-language hours and zero-shot WER, which need the dataset cards and a Kaggle
sample run. Do not start data work (M2) until this file has a real table and a stated decision.

## Next step

A Kaggle kernel `kaggle/language_survey` that downloads the cards and a small sample per language (about 200
utterances), prints hours, speakers and licence fields, and runs Whisper small zero-shot with the Hindi token,
writing `results/zero_shot_candidates.json`. The session cannot test downloads, so it must be tried on CPU against
synthetic input first and its output read before this file is finalised.
