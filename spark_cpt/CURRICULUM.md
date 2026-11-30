# Spark-X2.6-1.7B Indic continued pretraining: 100B and 200B curricula

Status: design. Token counts below are in the old 65k tokenizer's units, from the
published 1T catalog (`dense-token-clock-manifest.json`, `qat-token-clock-manifest.json`).
Per-source conversion factors to the grafted tokenizer are measured on the curriculum
sample before any allocation is frozen. Nothing here has been trained.

## Goal

Start from `XHToken/Spark-X2.6-1.7B-Base` and keep its English, code, math and
reasoning, while making the seven target languages (hi, mr, kn, te, ta, gu, bn)
first-class under the grafted 65,536-piece tokenizer. Recover Spark's post-training
afterwards from `XHToken/Spark-X2.6-1.7B` (same architecture, Apache-2.0) by adding
the post-training weight delta to the CPT model. Then run ternary QAT.

## The pool

The 1T catalog is already selected, deduplicated by text hash in one ledger, and
excluded from the held-out sets. Each document appears once. A 200B CPT uses a fifth
of it, so the curriculum can take the best sources instead of everything.

| Indic tier | Sources | Tokens (all 7 languages) |
| --- | --- | ---: |
| Native, verified | Sangraha-verified | 16.2B |
| Native, news | IndicCorp-v2 | 19.2B |
| Native, web | FineWeb-2 native script | 19.1B |
| Translated web, HQ | Nemotron-CC-v2-HQ, Nemotron-CC-v2.1-HQ | 277B |
| Translated QA | Nemotron-CC-v2.1 High-Quality DQA | 26B |
| Translated code/STEM, native and romanized | Specialized-native-and-Latin-family | 163B |
| Romanized web | FineWeb-2-Latin | 0.3B |
| Parallel pairs | paired/translations | 0.22B |

Native text is skewed to Hindi: hi 20.3B, bn 9.8B, te 5.3B, ta 5.0B, gu 4.7B, kn 4.7B,
mr 4.1B. Lower-resource languages need translated text to reach their share.

English side (replay): ClimbMix 255B; code (Code v2 synthetic rewriting, QA, review,
transpilation, student-teacher; UltraData-Code L3; Code-Concepts) about 121B; math
(Math 4+, Nemotron-CC-Math MIND, UltraData-Math textbook) about 68B; STEM and
reasoning (STEM-SFT one-question, RQA, Genesis III, multiple-choice) about 48B;
Nemotron-Personas-India 1.1B.

## Design decisions

1. **50/50 Indic and replay in every phase.** Replay keeps the update direction close
   to Spark's own data distribution. Per-language weights inside the Indic half follow
   the existing curriculum: hi 20%, each of the other six 13.33%.
2. **All native text is used, and the best of it is held for the end.** Native text
   carries natural usage and local knowledge that translations do not. Sangraha-verified
   and part of IndicCorp are reserved for the decay phase.
3. **Translated text supplies knowledge density and covers languages with little native
   text.** Translated QA and STEM are weighted up in the decay phase.
4. **Warmup-stable-decay (WSD) schedule.** One run serves both budgets: the 100B model
   is a decay branch taken from the stable phase. The 200B run continues from the
   pre-decay checkpoint. Only the extra 20B decay branch costs additional compute.
5. **New embedding rows are aligned before the backbone moves.** Phase 0 trains only the
   grafted rows. Kept Spark rows and every matrix are frozen, so English cannot drift
   while the new rows leave their mean initialization.
6. **High-quality data is annealed in during LR decay.** This is the part of a run where
   data quality has the largest effect per token.
7. **Long context is protected.** Spark serves long contexts. A short long-sequence
   slice in the decay phase keeps the global layers' long-range behavior from eroding
   under a 4096-token CPT.
8. **No document repeats.** Phases draw disjoint documents from the ledgered pool.
   Held-out documents stay excluded.

## Phases

### 200B curriculum

| Phase | Tokens | What trains | LR | Data |
| --- | ---: | --- | --- | --- |
| 0. Embedding alignment | 2B | grafted rows only | AdamW 1e-3, constant after 100 steps | stable mix |
| 1. Stable | 158B | everything | linear warmup over 1B to peak, then flat | stable mix |
| 2. Decay | 40B | everything | peak to 0 with 1-sqrt shape | decay mix, 10% at 16k context |

### 100B curriculum (decay branch from the 200B run)

| Phase | Tokens | What trains | LR | Data |
| --- | ---: | --- | --- | --- |
| 0. Embedding alignment | 2B | grafted rows only | as above | stable mix |
| 1. Stable | 78B | everything | as above | stable mix |
| 2. Decay | 20B | everything | peak to 0 with 1-sqrt shape | decay mix, 10% at 16k context |

The 100B branch starts from the stable checkpoint at 80B. The 200B run continues stable
from that same checkpoint. Total compute for both models is 220B tokens.

### Stable mix

Indic half (50%):

| Tier | Share of Indic |
| --- | ---: |
| Native web and news (FineWeb-2 native, IndicCorp-v2 not reserved) | 35% |
| Native verified (Sangraha, not reserved) | 5% |
| Translated web HQ (v2-HQ, v2.1-HQ) | 37% |
| Translated QA (DQA) | 6% |
| Code/STEM native and romanized (Specialized) | 16% |
| Romanized web (FineWeb-2-Latin, all of it) | ~0.3% |

Where a language runs out of native text, the gap is filled from translated web HQ.

English half (50%):

| Tier | Share of English |
| --- | ---: |
| General web (ClimbMix) | 48% |
| Code | 22% |
| Math | 16% |
| STEM and reasoning (STEM-SFT, RQA, Genesis III, multiple-choice) | 12% |
| Nemotron-Personas-India | 2% |

### Decay mix

Indic half (50%):

| Tier | Share of Indic |
| --- | ---: |
| Native verified (Sangraha, reserved) | 30% |
| Native news (IndicCorp-v2, reserved) | 10% |
| Translated QA (DQA) | 20% |
| Translated web, v2.1-HQ | 18% |
| Code/STEM native and romanized | 15% |
| Parallel pairs (all), FineWeb-2 native top slice | 7% |

English half (50%):

| Tier | Share of English |
| --- | ---: |
| Math | 22% |
| Code | 25% |
| STEM and reasoning | 25% |
| General web (ClimbMix) | 25% |
| Nemotron-Personas-India | 3% |

10% of decay tokens are packed as 16,384-token sequences of long documents, with
document masking unchanged.

## Optimizer and numerics

AdamW, betas (0.9, 0.95), eps 1e-8, gradient clip 1.0, weight decay 0.1 on matrices and
0 on embeddings and norms. Fresh optimizer state (Spark's state is not published).
BF16 compute with FP32 master weights and moments. Global batch 2,097,152 tokens
(512 sequences of 4096). Peak LR is chosen by a 3-way screen at 1e-5, 3e-5 and 1e-4,
1B tokens each from the phase-0 checkpoint, by the trade-off between Indic held-out
bits per byte and English held-out bits per byte. FP8 matrix multiplies are used only
if an A/B over 1B tokens shows no measurable loss difference against BF16.

## Evaluation gates

Measured on stock Spark-Base first, then every 10B tokens:

* English: HellaSwag, ARC-Easy/Challenge, MMLU, GSM8K, HumanEval, MBPP, and held-out
  English/code/math bits per byte.
* Indic: per-language held-out bits per byte (comparable across tokenizers), IndicCOPA,
  IndicXNLI, MILU, IndicQA, FLORES-200 en↔xx chrF++.
* Gate: if any English score drops by more than 2 points absolute from stock, the
  replay share or the LR is changed before continuing.

## After CPT

1. Post-training transfer: `theta = theta_cpt + lambda * (theta_post - theta_base)` with
   lambda in {0.5, 0.75, 1.0}, selected on chat and Indic evaluations. Kept rows take
   their own delta. Grafted rows take the mean delta of their Spark constituents.
2. Ternary QAT on the selected model, distilled from it as teacher.

## Compute

Spark measured on one MI300X at about 19-20k scored tokens/s/GPU with FP8 matrices, the
first Triton attention, and the 131k vocabulary. At that rate, on 2 GPUs: 100B takes
about 29 days and 200B about 58 days (about 2,800 GPU-hours). Faster attention and the
smaller 65k head raise the rate. The new rate is measured in the smoke test before launch.
