# Experiment Ledger — Alternative foundation-model programme

Convention: every experiment has ID, question, hypothesis, implementation, result, decision, next step.
Tags: PROPOSED / IMPLEMENTED / RUNNING / PASSED / FAILED / REJECTED / PROMOTED.

## E-001 — Bodhan translation on MI300X (ROCm)
- Question: can Bodhan indic-translate serve at >5k tok/s on MI300X with FP8?
- Status: RUNNING (blocked at first forward on all vllm versions/backends; SGLang blocked on sgl_kernel/libnvrtc)
- Notes: model loads fine in all cases; hang is at first forward on gfx942/ROCm 6.10.5. AITER and ROCM_ATTN reject head_dim 256.
- Next: allow full Triton JIT compile window (45+ min) before declaring node unusable.

## E-002 — Bodhan translation on L40S (NVIDIA, FP8)
- Status: PASSED — 3,933 output tok/s peak, 14.16M tok/hr/GPU (2026-11-13).
- Artifacts: results/bodhan_l40s.json.

## E-003 — Tokenizer composition (3 candidates)
- Status: PASSED — Spark 4,743 Indic tokens + 26% prunable CJK; Qwen3 243; MiniCPM5 119.
- Decision: Spark-X2.6-1.7B-Base is the surgical base of choice.

## E-004 — Matrix inventories (3 candidates)
- Status: PASSED — analysis/*_matrix_inventory.csv etc. Qwen3 1.721B / Spark 1.708B / MiniCPM5 2.517B.

## E-005 — Indic MCQ baselines (Spark base/instruct, Sarvam-1)
- Status: PASSED — full grid in results/evals/. MILU en 53.7 / hi 38.1 (base); ARC en 76.0; GSM8K-Indic en 69.6 / hi 48.2 (instruct).
- Notes: base > instruct on MCQ; instruct strong at math generation.
