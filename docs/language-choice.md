# Language choice (M1) - decided: Magahi

History (the first draft was provisional): the build session cannot open the dataset pages (Hugging Face, AIKosh, Vaani and IISc hosts do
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

## Zero-shot result (Kaggle kernel lowres-asr-zeroshot, 2026-12-16; raw file `results/zero_shot_candidates.json`)

Whisper small, Hindi language token, 300 random test utterances per language from RESPIN-S1.0 (about 3 h each),
normalised text, 95% speaker-clustered bootstrap intervals.

| Language | test speakers | WER (normalised) | 95% interval | CER (normalised) | 95% interval |
|---|---:|---:|---|---:|---|
| Bhojpuri | 120 | 0.759 | 0.691 to 0.839 | 0.346 | 0.291 to 0.404 |
| Magahi | 160 | 0.960 | 0.853 to 1.092 | 0.530 | 0.449 to 0.625 |
| Maithili | 160 | 0.969 | 0.893 to 1.056 | 0.484 | 0.427 to 0.550 |
| Hindi (reference) | 201 | 0.779 | 0.664 to 0.905 | 0.469 | 0.393 to 0.554 |

Reading it: Magahi and Maithili are clearly worse than Bhojpuri and Hindi (WER near 1, so the output is mostly wrong).
Magahi and Maithili are not separable: their WER intervals overlap almost completely and the CER intervals overlap too.
Hindi WER being above Bhojpuri's is a caveat of this sample (300 utterances, read domain text, one decoding setting),
not evidence that Whisper is worse at Hindi.

## Decision

Magahi. The rule says the worst zero-shot error, then ties to the better labels and data. Magahi and Maithili tie on
error. Both have speaker, gender, age group and four dialect labels in the test split and 160 test speakers. Magahi has
about twice the training data (1,066 h against 552 h), which leaves room for the ten-times-larger training set and
for a data-size ablation, so Magahi is chosen. Bhojpuri is rejected because Whisper already does comparatively well
on it. Maithili is the fallback if Magahi data turns out to be broken.

Licence: CC BY 4.0 on the Hub mirror card; to be checked against the IISc catalogue entry before any redistribution
(no audio is redistributed in this repo).

Limits of this decision: one model size, 300 utterances per language, intervals that overlap for the final two.

## Next step

M2 data kernel for Magahi: speaker-separated splits, quality filters, normalisation, data card.
