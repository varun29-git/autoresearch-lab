# External comparison tables

> Context only. Published protocols are not matched to our clean harness.
> `†` = value from the MobileLLM-R2 comparison table; `‡` = value from the
> MiniCPM5-2B comparison table; unmarked = the model's own card. `—` = not
> reported. See `EXTERNAL_BENCHMARKS.json` for the full row-level manifest.

### Latest general models

| Model | MMLU | MMLU-Pro | GSM8K | MATH-500 | IFEval | IFBench | BFCL v4 | GPQA |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3.5-2B | 65.9† | 66.5 | 76.2† | 67.8† | 78.6 | 41.3 | 43.6 | 51.6 |
| Gemma 4 E2B it | 58.1† | 60 | 90.1† | 77.4† | 31.4‡ | 25.7‡ | 41.9† | 43.4 |
| Ministral 3 3B | 70.7 | — | — | — | — | — | — | 53.4 |
| LFM3-1.7B | — | — | — | — | 96.66 | 73.03 | 71.39 | 63.37 |
| Granite 4.2 3B | — | 67.84 | — | — | — | 74.33 | 52.41 | 54.8 |
| MobileLLM-R2 2.5B | 56.5 | — | 91.9 | 91 | — | — | 50.6 | 45.2 |
| Nanbeige4.2-3B | — | — | — | — | — | 54.6 | — | 87.4 |
| MiniCPM5-2B | — | 70.8 | — | 94.6 | 86.7 | 66.3 | 66.6 | 70.2 |
| **Ours (clean)** | — | — | 83.02 | 58.4 | 79.11 | 36 (loose) | 82.19 (v3) | — |

Ministral 3 3B reports MATH Maj@1 83.0, not MATH-500, so the MATH-500 cell is left blank. Our IFBench is the loose metric; strict is 31.0. Our BFCL is v3 multiple/parallel/irrelevance, not v4 overall.

### Latest Indic models

| Model | MILU | ARC-Indic | MMLU-Hi | IndicMMLU-Pro | GSM8K | IFEval |
|---|---:|---:|---:|---:|---:|---:|
| Sarvam-1 2B | — | — | — | — | — | — |
| Param1 2.9B | — | — | 30.7 | — | — | — |
| Param2 17B-A2.4B | — | 90.1 | 64.1 | — | 57.32 | 34.05 |
| Sarvam 30B | 76.8 | — | — | — | — | — |
| Krutrim-2 12B | — | — | — | — | 71 | 73 |
| Gnani Evon 30B-A3B | 78.74 | — | — | 68.79 | — | — |
| BharatGPT 3B | — | — | — | — | 31.4 | — |
| **Ours (clean)** | 51.84 | 71.3 | — | — | 83.02 | 79.11 |

Sarvam-1 is a base completion model; its only published numbers are MMLU 44.44 and ARC-Challenge 58.50. No vendor in this set publishes Belebele, so that column is omitted. Our MMLU-Hi is legacy-assisted and not shown.

### Specialist upper bounds

| Model | MATH-500 | AIME 2025 | GPQA | BFCL v4 |
|---|---:|---:|---:|---:|
| MiniCPM5-2B | 94.6 | 86.5 | 70.2 | 66.6 |
| DeepSeek-R1-Distill-1.5B | 83.9 | — | 33.8 | — |
| xLAM-2-1B | — | — | — | — |
| **Ours (clean)** | 58.4 | — | — | 82.19 (v3) |

DeepSeek-R1-Distill-1.5B reports AIME 2024 28.9, not AIME 2025. xLAM-2-1B shows BFCL v3 only as an image, so no numeric cell is available.

## Source conflicts

| Model | Benchmark | Values | Sources | Spread | Note |
|---|---|---|---|---:|---|
| qwen3.5-2b | math500 | 67.8, 85.8 | mobilellm-r2-2.5b.md, minicpm5-2b.md | 18 | Same model and benchmark, 18-point spread across two third-party tables. Protocol is not stated in either. |
| gemma-4-e2b-it | math500 | 77.4, 85.4 | mobilellm-r2-2.5b.md, minicpm5-2b.md | 8 | Same model and benchmark, 8-point spread across two third-party tables. |
| qwen3.5-2b | ifbench | 41.3, 46 | qwen3.5-2b.md, minicpm5-2b.md | 4.7 | Vendor thinking-mode value vs third-party table. |
| qwen3.5-2b | ifeval | 78.6, 77.5, 61.2 | qwen3.5-2b.md, minicpm5-2b.md, qwen3.5-2b.md | 17.4 | Thinking mode, third-party table, and non-thinking mode. |
| qwen3.5-2b | mmlu_pro | 66.5, 64.3, 55.3 | qwen3.5-2b.md, minicpm5-2b.md, qwen3.5-2b.md | 11.2 | Thinking mode, third-party table, and non-thinking mode. |
| qwen3.5-2b | gpqa | 51.6, 51.5, 45.6 | qwen3.5-2b.md, mobilellm-r2-2.5b.md, minicpm5-2b.md | 6 | Vendor thinking mode and two third-party tables. |
| gemma-4-e2b-it | gpqa | 43.4, 44.4, 43.3 | gemma-4-e2b-it.md, mobilellm-r2-2.5b.md, minicpm5-2b.md | 1.1 | Close across three sources. |
| gemma-4-e2b-it | mmlu_pro | 60, 56 | gemma-4-e2b-it.md, minicpm5-2b.md | 4 | Vendor card vs third-party table. |
| gemma-4-e2b-it | bfcl_v4 | 41.9, 36.6 | mobilellm-r2-2.5b.md, minicpm5-2b.md | 5.3 | Two third-party tables. |
| param2-17b-a2.4b-thinking | arc_challenge_indic | 90.1, 36.37 | param2-17b-a2.4b-thinking.md, BharatGen blog (not fetched) | 53.73 | Model card vs blog under a different setting. Treat as unresolved. |

## Excluded unverified claims

| Model | Benchmark | Claimed | Reason |
|---|---|---:|---|
| nanbeige4.2-3b | gpqa | 53.3 | Card reports GPQA-Diamond 87.4, not 53.3. |
| nanbeige4.2-3b | ifeval | 76.4 | Card reports IF-Bench 54.6; no IFEval number. |
| nanbeige4.2-3b | mmlu_pro | 63.8 | Not present in the card. |
| nanbeige4.2-3b | gsm8k | 92.7 | Not present in the card. |
| gemma-4-e2b-it | ifbench | 54 | Aggregator estimate, not a model-card measurement. MiniCPM5 table reports 25.7. |
| sarvam-1 | milu | 28.63 | Not in the model card; third-party re-run without a fetched source. |
| xlam-2-1b-fc-r | bfcl_v4 | 30.44 | Not in the model card; card shows BFCL v3 only as an image. |
| lfm3-1.7b | mmlu_pro | 78 | Aggregator estimate, not a model-card measurement. |

## Matched-harness plan

Rerun these models through the clean harness before claiming a win or loss.
Contexts: MATH-500 32K, other thinking-heavy tasks 16K, code 8K. Greedy
decoding, natural completion, no forced closure, no repetition detector.

| Priority | Model | Benchmarks | Notes |
|---:|---|---|---|
| 1 | Qwen3.5-2B | MATH-500, GSM8K, IFEval, IFBench, BFCL v3 | Closest general baseline; resolves the 67.8 vs 85.8 MATH conflict. |
| 2 | Gemma 4 E2B it | MATH-500, GSM8K, IFEval, IFBench, BFCL v3 | Resolves the 77.4 vs 85.4 MATH conflict. |
| 3 | Ministral 3 3B | MATH-500, GSM8K, IFEval, IFBench, BFCL v3 | No GSM8K in the 2512 card. |
| 4 | LFM3-1.7B | MATH-500, GSM8K, IFEval, IFBench, BFCL v3 | Strong IFEval/IFBench upper bound. |
| 5 | Granite 4.2 3B | MATH-500, GSM8K, IFEval, IFBench, BFCL v3 | Strong IFBench upper bound. |
| 6 | Sarvam-1 2B | MILU, ARC-Indic, Belebele | Base-only; needs a completion-style harness. |
| 7 | Param1 2.9B | MILU, ARC-Indic, Belebele | No MILU/Belebele in the card. |
| 8 | Param2 17B-A2.4B | MILU, ARC-Indic, Belebele | Resolves the 90.1 vs 36.37 ARC-Indic conflict. |
| 9 | Sarvam 30B | MILU, ARC-Indic, Belebele | Larger upper bound; may need quantization or multi-GPU. |

No GPU has been launched for this plan. The human authorizes paid evaluation
instances; no training and no H100.
