# External comparison tables

> Context only. Published protocols are not matched to our clean harness.
> `†` = value from the MobileLLM-R2 comparison table; `‡` = value from the
> MiniCPM5-2B comparison table; unmarked = the model's own card. `—` = not
> reported. See `EXTERNAL_BENCHMARKS.json` for the full row-level manifest.
> Sarvam-M and IndicGemma have no published benchmark table and appear only
> in the rerun spec.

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

### Dhīr (ZenteiQ) published comparison

| Benchmark | Ours (clean) | Dhīr 2B | Dhīr 5B MoE | Protocol note |
|---|---:|---:|---:|---|
| MILU | 51.84 | — | 41.6 | Ours: 7 languages, 5-shot generation. Dhīr protocol not stated. |
| Belebele | 75.7 | 53.6 | 60.1 | Ours: 7 languages, 0-shot. Dhīr: 20 languages. |
| IFEval strict | 79.11 | 70.4 | 70.6 | English strict; harness may differ. |
| GSM8K | 83.02 | 61.3 | 70.8 | English; shots and CoT not stated. |
| BFCL v3 | 82.19 (multiple/parallel/irrelevance) | 72.4 (AST) | 76.3 (AST) | Category sets differ; not a matched score. |
| Indic-ARC-Challenge | 84.36 | — | — | Dhīr does not report this benchmark. |
| Indic-AIME-2026 | 9.52 | — | — | 30 problems per language; Dhīr does not report. |
| Indic-HumanEval | 61.5 | — | — | 164 problems per language; Dhīr reports combined HumanEval+MBPP instead. |
| Indic-MBPP | 50.47 (Shard B only) | — | — | Shard A pending; Dhīr reports combined HumanEval+MBPP instead. |
| MATH-500 | 58.4 | — | — | Dhīr does not report MATH-500. |
| HumanEval + MBPP | — | 45.1 | 56.5 | Not in our clean suite. |

Dhīr's card explicitly states that neither model has a reasoning mode and makes no
scientific or engineering reasoning claim. Our checkpoint emits `<think>` traces,
so the comparison is capability-asymmetric as well as protocol-mismatched.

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

## Optional future work (not executed)

No external model was run through the clean harness for this paper. The
spec below is retained for future work only. Contexts: MATH-500 32K, other
thinking-heavy tasks 16K, code 8K. Greedy decoding, natural completion, no
forced closure, no repetition detector. The machine-readable spec is
`rerun_specs.json`; `plan_rerun.py` validates it and prints dry-run commands
without launching a GPU. Architecture and template flags are recorded in
`tokenizer_probe.json`.

| Priority | Model | Params | Fit | vLLM | Template | Readiness | Tasks |
|---:|---|---|---|---|---|---|---|
| 1 | qwen3.5-2b | 2.27B | single_a10g_bf16 | needs_language_model_only | thinking | needs-verification | math500, gsm8k, ifeval, ifbench, bfcl_v3 |
| 2 | gemma-4-e2b-it | ~2.3B effective / 5.1B total | single_a10g_bf16 | verify_multimodal | thinking | needs-verification | math500, gsm8k, ifeval, ifbench, bfcl_v3 |
| 3 | ministral-3-3b-instruct-2512 | 3B | single_a10g_bf16 | verify_multimodal | plain | needs-verification | math500, gsm8k, ifeval, ifbench, bfcl_v3 |
| 4 | lfm3-1.7b | 1.73B | single_a10g_bf16 | verify_custom | thinking | needs-verification | math500, gsm8k, ifeval, ifbench, bfcl_v3 |
| 5 | granite-4.2-3b | 3B | single_a10g_bf16 | supported | reasoning | ready | math500, gsm8k, ifeval, ifbench, bfcl_v3 |
| 6 | mobilellm-r2-2.5b | 2.5B | gated | gated | plain | blocked-gated | math500, gsm8k, ifeval, ifbench, bfcl_v3 |
| 7 | nanbeige4.2-3b | 4B total / 3B non-embedding | single_a10g_bf16 | verify_custom | thinking | needs-verification | math500, gsm8k, ifeval, ifbench, bfcl_v3 |
| 8 | sarvam-1 | ~2.5B | single_a10g_bf16 | supported | completion | needs-adapter | milu, arc_indic, belebele |
| 9 | indicgemma-2b | 2B | single_a10g_bf16 | supported | completion | needs-adapter | milu, arc_indic, belebele |
| 10 | param1-2.9b-instruct | 2.9B | gated | gated | plain | blocked-gated | milu, arc_indic, belebele |
| 11 | bharatgpt-3b-indic | 3B | gated | gated | plain | blocked-gated | milu, arc_indic, belebele |
| 12 | krutrim-2-instruct | 12B | single_a10g_int4 | supported | plain | needs-quantization | milu, arc_indic, belebele |
| 13 | sarvam-m | 24B | multi_a10g | supported | thinking | needs-multi-gpu | milu, arc_indic, belebele |
| 14 | sarvam-30b | 32B total / 2.4B active | multi_a10g | needs_remote_code | thinking | needs-multi-gpu | milu, arc_indic, belebele |
| 15 | param2-17b-a2.4b-thinking | 17B total / 2.4B active | gated | gated | thinking | blocked-gated | milu, arc_indic, belebele |
| 16 | gnani-evon-v3.3-30b-a3b | 30B total / ~3.5B active | multi_a10g | verify_nemotron_h | thinking | needs-multi-gpu | milu, arc_indic, belebele |
| 17 | minicpm5-2b | 2B | single_a10g_bf16 | supported | thinking | ready | math500, gsm8k, ifeval, ifbench, bfcl_v3 |
| 18 | deepseek-r1-distill-qwen-1.5b | 1.5B | single_a10g_bf16 | supported | plain | ready | math500, gsm8k, ifeval, ifbench, bfcl_v3 |
| 19 | xlam-2-1b-fc-r | 1B | single_a10g_bf16 | supported | plain | ready | math500, gsm8k, ifeval, ifbench, bfcl_v3 |

Expanded runs: 77 across 19 models.

| Readiness | Runs | Meaning |
|---|---:|---|
| ready | 16 | Fits one A10G in BF16 and needs no adapter. |
| needs-verification | 20 | Verify vLLM 0.32.0 support for the architecture first. |
| needs-adapter | 15 | BFCL tool-call format or completion-style Indic prompt needs an adapter. |
| needs-quantization | 3 | BF16 is too large for 24GB; use INT4. |
| needs-multi-gpu | 9 | Needs 4x A10G (g5.12xlarge) or INT4. |
| blocked-gated | 14 | HF repo requires access approval and a token. |

No GPU was launched. This spec is not part of the paper's evidence; it is
retained only so a future matched comparison is reproducible.
