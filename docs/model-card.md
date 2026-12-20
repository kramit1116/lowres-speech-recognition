# Model card: Magahi LoRA adapter for Whisper-small

The adapter is published as [kramit1116/whisper-small-magahi-lora](https://huggingface.co/kramit1116/whisper-small-magahi-lora). This card describes the run in `results/sft-r32-s0_2026-12-16/`.

- Base: `openai/whisper-small` (Apache 2.0). Method: LoRA, rank 32, Hindi language token, 1,500 steps, batch 8 x 4
  accumulation, peak learning rate 1e-3, speed and noise augmentation, seed 0, T4 GPU, 8,446 s.
- Training data: RESPIN-S1.0 Magahi (CC BY 4.0, IISc), 39.85 h, 127 speakers, one dialect (D1).
  See `docs/data-card.md`.
- Evaluation: 2,165 test utterances from 160 speakers not seen in training. WER 0.358 (0.339 to 0.380), CER 0.137
  (0.128 to 0.148). By dialect D1 0.232, D2 0.314, D3 0.374, D4 0.581.

## Intended use
Research and demonstration of low-resource ASR on read Magahi speech. Not tested on conversational, noisy or
telephone audio, and not suitable for anything where a transcription error has consequences.

## Known limitations
- Trained on one dialect; error grows with dialect distance (see above).
- Output can contain a different spelling of the right word, and can repeat a word on unfamiliar input.
- Speaker groups with fewer than 10 test speakers are not given intervals.
- One seed; no variance estimate across seeds.
- No fairness claim beyond the gender and age breakdowns in the result file.

## Speed on CPU

Measured in a Kaggle CPU kernel (4 cores, torch 2.11, one utterance at a time) on 60 test utterances with the Bengali-token adapter: real-time factor 1.08 in fp32 and 0.82 with
int8 dynamic quantisation; WER on those 60 changed from 0.339 to 0.350 (intervals overlap). Raw file: `results/cpu_latency_2026-12-19/cpu_latency.json`. Not measured on the Hindi-token adapter
or on a consumer laptop.
