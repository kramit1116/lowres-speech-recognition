# Design

Status: written before any code (2026-12-14). The build updates it when a decision changes, and section 10
records what failed.

## 1. The problem

Tens of millions of people in Bihar, Jharkhand and eastern Uttar Pradesh speak Bhojpuri, Maithili or Magahi.
General speech recognisers either have no language option for them or treat them as Hindi, which produces
Hindi words where the speaker said something else, wrong verb endings and dropped dialect vocabulary. Open
speech data for these languages exists but is small and scattered.

This project picks one of these languages from evidence, builds a clean, speaker-separated dataset from openly
licensed sources, fine-tunes a small Whisper-family model with LoRA, and measures honestly how much it helps
against zero-shot and Hindi-based starting points. It ships a model card, CPU inference with a streaming demo,
and a consent-based recording tool so native speakers can add data later.

A modest improvement that is well measured and well explained is a good result here; the README says what the
model still gets wrong.

Fixed assumptions:

- Only openly licensed data; licences recorded per source in `docs/data.md`. No recordings are made in this build
  (there are no speakers to consent); the recording tool is tested with a fake microphone.
- Training and evaluation on Kaggle GPUs through `jobs/`. The build session cannot reach Hugging Face or the data
  hosts, so tests use tiny random Whisper configurations and synthetic audio.
- The runs publish nothing themselves. The adapter of the Hindi-token run was published afterwards, on 2026-12-20, as
  [kramit1116/whisper-small-magahi-lora](https://huggingface.co/kramit1116/whisper-small-magahi-lora).

## 2. The rules that shape everything

1. **The language is chosen by a written comparison**, not by preference (section 3.1).
2. **No speaker and no sentence appears in more than one split.** Read-speech corpora repeat prompt sentences
   across speakers; splitting by speaker alone would leak text. Splits are built over a speaker-sentence graph
   (connected components go to one split) and checked by tests.
3. **One normaliser for references and hypotheses**, versioned, applied before every WER/CER. Raw (unnormalised)
   numbers are reported next to normalised ones so the normaliser cannot hide errors.
4. **Intervals are clustered by speaker.** Bootstrap resamples speakers, not utterances, because utterances of
   one speaker are not independent.
5. **The test set is frozen before the first training run**, with a checksum, and used once per final model.

## 3. Plan

### 3.1 Choosing the language (milestone M1, evidence in `docs/language-choice.md`)

For Bhojpuri, Maithili and Magahi, collect and tabulate:

- openly licensed transcribed speech: hours, speakers, recording type (read or spontaneous), licence, and
  whether speaker ids and demographic labels exist. Sources to check include AI4Bharat IndicVoices and the
  Vistaar benchmarks, Project Vaani (IISc/ARTPARK), Mozilla Common Voice, Google FLEURS and OpenSLR, read from
  their official pages and dataset cards;
- published error rates of current models (papers and benchmark tables), and our own zero-shot WER of the
  base Whisper model on a small sample of each (run in Kaggle);
- text resources for normalisation (script conventions, Unicode issues).

Decision rule: the language with enough clean, speaker-labelled, openly licensed hours to make a speaker-separated
test set of at least about 2 hours and a training set an order of magnitude larger, preferring the one where
zero-shot error is worst (most room to show a real gain). Ties go to the language with better demographic labels.
The decision, the table and the licences are committed before data work starts.

### 3.2 Data

- **Download by script** with pinned revisions and checksums, inside the Kaggle kernel; nothing is committed.
- **Normalisation:** Unicode NFC; nukta and chandrabindu/anusvara variants mapped by a documented table;
  Devanagari and ASCII digits unified; punctuation removed for scoring; Latin-script words kept (code-mixing is
  real) but flagged. Unit tests with real-style examples.
- **Quality filters:** duration between 1 and 30 s; characters per second within speaker-robust bounds; empty or
  non-Devanagari transcripts dropped; clipped or near-silent audio (peak and RMS checks) dropped; duplicate audio
  by fingerprint. Counts removed by each filter go into the data card. Model-based filtering (dropping utterances
  the model gets badly wrong) is rejected: it removes exactly the hard cases.
- **Splits:** rule 2; dev and test about 2 hours each where data allows, with as many speakers as possible.
- **Data card** (`docs/data-card.md`): sources, licences, hours, speakers, demographics where labelled, filters,
  known gaps (for example, read speech dominating, district coverage).

### 3.3 Training

- **Model:** Whisper small (multilingual) as the main model; Whisper base for a fast ablation. Exact checkpoints,
  revisions and licences recorded in `docs/models.md`.
- **Language token:** these languages have no Whisper language token; the decoder is prompted with the Hindi token
  (shared script). The effect of this choice is measured.
- **LoRA** with PEFT on attention and MLP projections of encoder and decoder, fp16 on a T4, gradient
  checkpointing; effective batch and steps sized from measured throughput; seeded; resumable from checkpoints.
- **Augmentation:** SpecAugment, speed perturbation (0.9/1.0/1.1), and additive noise from an openly licensed noise
  set (licence recorded); an ablation without augmentation.
- **Starting points compared:**
  1. zero-shot base model (Hindi token);
  2. LoRA from the multilingual base;
  3. LoRA from a Whisper small already fine-tuned on Hindi (an openly licensed public checkpoint, or our own short
     Hindi fine-tune on an openly licensed Hindi corpus if none qualifies).
  Main comparisons with 3 seeds.

### 3.4 Evaluation

- WER and CER on the frozen test set, normalised and raw, with speaker-clustered bootstrap 95 % intervals;
  paired intervals for differences between systems.
- By speaker group where labels allow (gender, age band, district or dialect area), with group sizes shown and
  no claim made about groups too small to measure.
- **Error analysis** (`docs/error-analysis.md`): substitution, deletion and insertion counts; the most frequent
  confusions; categories such as Hindi-isation of dialect words, vowel-sign (matra) errors, nukta errors,
  code-mixed English words, numerals; examples quoted from the openly licensed test data with attribution.

### 3.5 Delivery

- Merge LoRA, convert to CTranslate2 (via faster-whisper) with int8 weights for CPU; check that int8 changes WER
  by less than a stated amount, and report the change.
- **Streaming demo:** microphone in the browser, audio over a WebSocket to a small FastAPI server; voice activity
  detection; chunked decoding with local agreement (text is committed once two consecutive passes agree), so
  partial text appears quickly and final text is stable. A file-upload mode for the same model.
- **Latency on CPU:** real-time factor, time to first partial, and finalisation delay after the speaker stops, at
  stated thread counts. Measured in a Kaggle CPU kernel for the fine-tuned model (and on any normal machine by the
  same script).
- **Model card:** data, intended use, languages, measured errors by group, known failure modes, licence.

### 3.6 Consent-based recording tool

A small web app: a consent screen that explains purpose, licence (CC BY 4.0 for contributed recordings), storage
and how to withdraw; consent recorded with its text version and time; self-reported speaker details
(age band 18 or over, gender, optional district), none preselected, with "prefer not to say"; people under 18 are refused, and the stored consent text (version 2) starts "I am 18 or older." so that choosing "prefer not to say" for age is still an adult statement, because a minor cannot release recordings under CC BY 4.0 alone; prompt sentences shown one by one; record,
listen back, re-record, submit; a withdrawal code that deletes all of a contributor's recordings. Recordings are
stored only on the instance that runs the tool, never uploaded elsewhere. No recordings are collected in this
build; Playwright tests use Chromium's fake microphone.

## 4. Choices and rejected options

| Decision | Chosen | Rejected and why |
|---|---|---|
| Model family | Whisper small/base with LoRA | wav2vec2/XLS-R + CTC: strong for low resource, but the brief asks for Whisper; noted as the main alternative and as a possible extra baseline; large Whisper: does not fit the CPU delivery goal |
| Adaptation | LoRA | full fine-tuning: more memory and more overfitting risk on a few hours of data; noted as an ablation if time allows |
| Split method | speaker-sentence components | random utterance split: leaks speakers and sentences, inflates results |
| CPU runtime | CTranslate2 int8 | PyTorch on CPU: slower; whisper.cpp: fine, but conversion of a merged LoRA model is less direct |
| Streaming | local agreement over chunks | true streaming models (RNN-T): different model family |
| Filtering | rule-based | model-based: removes the hard cases (3.2) |

## 5. Measurements (all into `results/` with date, hardware, commit, data checksums and normaliser version)

WER and CER with intervals for every system and seed; by speaker group; the ablations (augmentation, Hindi start,
language token, int8); training GPU hours; CPU real-time factor and streaming latencies.

## 6. Risks

| Risk | Effect | What we do |
|---|---|---|
| Too little clean, labelled data for any candidate | weak or noisy results | decision rule (3.1) checks hours first; if all are thin, use the best one and say so; spontaneous and read speech reported separately |
| Licences unclear or non-commercial | cannot use a source | only clearly open licences; each recorded with the page and date read |
| Transcription conventions differ between sources | WER dominated by spelling | normaliser with tests; per-source WER |
| Hindi language token biases outputs toward Hindi | systematic errors | measured; error analysis category |
| Kaggle quota and 12 h limit | fewer seeds or ablations | resumable runs; budget plan before the first full run |
| Data and models blocked in the session | no real runs here | everything real runs in Kaggle; tests use tiny random configs and synthetic audio |
| Recording tool misused to collect without consent | ethical breach | consent is required before the microphone is requested; consent record stored with each recording; withdrawal works |

## 7. Milestones, each with a check

| # | Milestone | Check that proves it |
|---|---|---|
| M0 | Scaffold: package, pyproject with pinned tools, ruff, mypy, pytest, Makefile; normaliser and WER/CER library | `make check` passes; normaliser and metric tests (including against a reference WER implementation) |
| M1 | Language choice: source survey, licences, zero-shot sample WER per candidate in Kaggle | `docs/language-choice.md` with the table, the rule and the decision; `results/zero_shot_candidates.json` |
| M2 | Data pipeline in Kaggle: download, filters, speaker-sentence splits, data card | split tests (no shared speakers or sentences); filter counts and checksums in `results/data_report.json` |
| M3 | Training kernel (CPU tiny run first): LoRA, augmentation, resume | tiny run passes locally with a random tiny Whisper; resume test; first real dev result |
| M4 | Comparisons: zero-shot, base LoRA, Hindi-start LoRA, 3 seeds; ablations | `results/test_main.json` with clustered intervals; ablation files |
| M5 | Error analysis and group results | `docs/error-analysis.md` from a script over saved hypotheses |
| M6 | CPU delivery: CTranslate2 int8, streaming server and page, latency | int8 WER change recorded; streaming e2e test with a recorded file; `results/cpu_latency.json` |
| M7 | Recording tool | Playwright with the fake microphone: consent required first, record, submit, withdraw deletes |
| M8 | Model card, README with screenshot, diagram, results and limits; CI | every README number traceable to `results/`; CI green on `claude/ci` in under 10 minutes |

## 8. Interview angles the design must support

Why this language; why speaker and sentence separation matter; what normalisation does to WER and why raw numbers
are shown too; why bootstrap by speaker; what LoRA changes and why from a Hindi start; what the language-token
choice does; what local agreement trades between latency and stability; how consent is recorded and withdrawn.

## 9. Open questions (decided during the build, recorded here)

- The language (M1).
- Which Hindi-start checkpoint, if any, qualifies by licence (M3). Answer: none was tried; the comparison that ran is Hindi vs Bengali language token on the same weights.

## 10. What failed

Every item below was a real failed Kaggle run, recorded with its job number in `docs/progress.md`.

- Zero-shot language survey, first runs: `No space left on device` in `/dev/shm` (the dataset config was downloaded in full
  instead of streamed), then `No module named 'lowres_asr'` after about 200 s per language (a `pip install -e` inside the
  running process does not change the import path of that process). Fixed by streaming and by adding the source folder to
  `sys.path`.
- Data kernel: the train split came out empty. In a read-speech corpus where every speaker reads the same prompt pool, the
  speaker-sentence graph is one connected component, so grouping by component put everything in dev. Replaced by
  `splits.make_speaker_splits` (hold out whole speakers, then drop other rows that carry a dev sentence), with a regression test.
- Smoke run: the kernel cloned a stale commit because the source dataset was not re-versioned, then `get_peft_model` failed on
  the image's old torchao (uninstalled in `run.py`, LoRA does not need it).
- Init comparison (Bengali token): refused three times with "the notebook was not accepted" while other kernels held both GPU
  slots; not a code fault. A fourth submission was accepted and finished (result in the README).
- Real-time factor on the CPU needs the trained adapter, which is over the 3 MB collect limit. The fix is a CPU kernel that reads
  the train kernel's output through `kernel_sources` (`kaggle/latency/`), so no weights go into git. It ran on 2026-12-19 (job -41):
  fp32 RTF 1.08, int8 dynamic 0.82 on 4 Kaggle cores, 60 utterances, `results/cpu_latency_2026-12-19/`. The kernel only had the
  Bengali-token adapter's output, so the Hindi-token headline model was not timed; plain PyTorch Whisper-small is borderline for live
  use, and CTranslate2 (the M6 plan) was not tried.

## Milestones not done, and why

- Hindi-start LoRA (M4): not run; needs one more Kaggle run from an openly licensed Hindi Whisper-small. The README row is labelled as a language-token comparison.
- 3 seeds and the augmentation ablation (M4), `results/test_main.json`: not run; each is a multi-hour GPU run and the quota went to the main run, the token run and the CPU latency run.
- CTranslate2 int8 (M6): not tried. Streaming demo: now exists as `lowres_asr.demo`, tested on a tiny model only.
- Playwright check of the recorder (M7): not written; server and store are tested over HTTP.
