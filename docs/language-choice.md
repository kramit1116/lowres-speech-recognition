# Language choice (M1) - PROVISIONAL, not yet decided

Status 2026-12-15: the build session cannot open the dataset pages (Hugging Face, AIKosh, Vaani and IISc hosts do
not resolve here), so only search-result summaries were available. Nothing below was read from an official dataset
card. Every row marked "unverified" must be confirmed in a Kaggle kernel or from the card before the decision.

## What the dataset card says (read in a Kaggle kernel, 2026-12-15; raw file `results/language_survey.json`)

The Hub mirror `rimrafadii/respin-iisc` of IISc RESPIN-S1.0 (card licence: CC BY 4.0; reference repository
saurabhk0317/respin_data_neurips25) lists, per language, the `train_clean` hours and the test utterances:

| Language | `train_clean` utterances | `train_clean` hours | test utterances | dialects |
|---|---:|---:|---:|---|
| Bhojpuri | 694,738 | 889.61 | 2,220 | D1 to D3 |
| Magahi | 769,679 | 1,066.30 | 2,193 | D1 to D4 |
| Maithili | 392,739 | 552.16 | 2,172 | D1 to D4 |
| Hindi (reference) | 574,544 | 712.61 | 2,288 | D1 to D5 |

Samples carry `speaker_id`, `gender`, `age_group`, `dialect` and `domain` (agriculture or banking), so
speaker-separated splits and group breakdowns are possible. Hours are far above the rule's minimum for all three. Caveats:
the card is a third-party mirror (its licence statement must be checked against the IISc catalogue entry before any
redistribution); the corpus is read speech on two domains, not conversation; `train_clean` is the filtered subset.

Other sources seen in the same survey and why they are not the main source: Vaani (CC BY 4.0, gated, no
Bhojpuri/Magahi/Maithili tag in the language list of the Hub card); IndicVoices and FLEURS (no tag for the three
languages found in the search); a CivicDataLab corpus (CC BY-NC-SA, about 18 h, excluded earlier). Search results
for these were not read beyond the card heads.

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
