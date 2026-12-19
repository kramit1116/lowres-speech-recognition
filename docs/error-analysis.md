# Error analysis

Source: `results/<run>/error_analysis.json`, made by `scripts/error_analysis.py` from `hypotheses_test.json` (2,165 test
utterances, 160 speakers, same normalisation as the scores). Single seed, single run per row: differences between runs are
not tested for seed variance.

## Fine-tuned (Whisper-small + LoRA r32, Hindi language token)

- Of the reference words, 30.9 % are substituted, 2.0 % deleted, and 2.9 % have an insertion next to them. Substitutions
  dominate: the model hears the right word but writes another form.
- The most frequent substitutions are spelling variants of the same word, not mishearings:
  `हइ` read as `हई` (232 times), `हय`→`हई` (65), `मे`→`में` (58), `हई`→`हइ` (51), `की`→`कि` (46).
  The references spell the copula and the locative in several ways (we did not check whether this is by annotator or by
  dialect), so part of the WER is spelling variation that audio alone cannot decide. We did not collapse these variants, because that would be a decision about
  the language that native speakers should make; the CER (0.137) is the more forgiving figure.
- The error rate rises with distance from the training dialect: substitution share 19.8 % in D1 (the only training
  dialect), 27.3 % in D2, 31.6 % in D3 and 47.5 % in D4. D4 also has the most deletions and insertions (5.3 % / 5.2 %).
  The worst utterances are all D4: the model writes closer-to-Hindi forms (`बलवाह माटित`→`बलुआ माटी`) and
  on at least one utterance repeats one word until the length limit.

## Zero-shot (Whisper-small, Hindi language token)

- 61.6 % of reference words substituted and 24.5 % insertions. 94 of 2,165 utterances produce at least twice the
  reference length plus five words (after normalisation; this count is not computed by code in the repo), mostly the token `तो` repeated until the generation limit (WER up to 15 on one utterance).
  This explains WER above 1 for D3 and D4.
- It writes standard Hindi (`है`) where the references have Magahi forms (`हइ`, `हई`, `हय`), so even a correct
  transcription of the sounds is scored as wrong.

## What this means

1. Fine-tuning removes the looping and learns the Magahi forms, which accounts for most of the 0.925 to 0.358 drop.
2. The remaining errors are (a) spelling variation in the references and (b) dialects absent from training. Training on
   more dialects would help (b); a spelling-variant-aware metric would help (a) and is not implemented.
