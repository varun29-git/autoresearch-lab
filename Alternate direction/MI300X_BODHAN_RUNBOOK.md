# MI300X Bodhan Translation Runbook (target: tonight)
Status: researched 2026-11-18. All stack choices verified against current vLLM/SGLang/AMD docs by research agent; **no MI300X hardware has been benchmarked by us yet** — the acceptance gate in §3 is mandatory before the full run.

## 0. The artifact question ("find the FP8 version")

**There is no official FP8 checkpoint of `bodhan-ai/indic-translate`** (only bf16 safetensors, 5 shards, 15.9 GB). Two production paths:

- **Path A (start here): online PTPC-FP8 at load.** vLLM quantizes at startup. Zero prep.
- **Path B (if we want a reusable artifact / fast cold starts): offline FP8 via llm-compressor 0.15.0**, scheme `FP8_DYNAMIC` (per-channel weights + dynamic per-token activations). Official Gemma-4 example: `gemma4_12b_fp8_rtn.py` — swap model id. **Do NOT use calibrated GPTQ/AWQ on E4B** (18/42 layers share K/V state; calibrated recipes fail, data-free FP8_DYNAMIC works — llm-compressor issue #3523). Ignore `lm_head`, vision/audio modules.

## 1. Stack (the fastest defensible configuration)

- Image: **`vllm/vllm-openai-rocm:v0.34.0`** (ROCm 10.0, AITER 0.1.28.post1, torch 2.13, transformers ≥5.16.1 — satisfies the model's ≥5.12 floor and native `Gemma4ForConditionalGeneration`).
- Do NOT use: `rocm/vllm` images (deprecated), `vllm-rocm` PyPI (stale 0.6.3), vLLM 0.20.2 (its transformers can't see gemma4 — we hit this on the L40S).
- Attention: **AITER FA** (`VLLM_ROCM_USE_AITER=1`, auto-select; fallback `TRITON_ATTN` for A/B). AMD's published uplift vs legacy ROCM_ATTN is 2.7–4.4× on large-MHA (not Gemma-specific).
- **Never** `VLLM_ROCM_SHUFFLE_KV_CACHE_LAYOUT=1` (incompatible with Gemma-4's sliding-window layers).
- FP8 mode: **`fp8_per_channel`** (row-wise hipBLASLt; bf16 output). Fallback `fp8_per_tensor`. In 0.34.0, bare `--quantization fp8` is for pre-quantized checkpoints only, NOT online PTPC.
- KV cache: bf16 (192GB HBM — capacity is irrelevant here). FP8 KV cache is an optional experiment, not default.
- E4B is **dense** — no MoE/EP tuning, no TP. One replica per GPU.

Launch (per GPU replica):
```bash
docker run --rm --device=/dev/kfd --device=/dev/dri --group-add=video \
  --cap-add=SYS_PTRACE --security-opt seccomp=unconfined --ipc=host --network=host \
  -v $HOME/.cache/huggingface:/root/.cache/huggingface \
  -e HF_TOKEN=$HF_TOKEN -e VLLM_ROCM_USE_AITER=1 -e TORCH_BLAS_PREFER_HIPBLASLT=1 \
  vllm/vllm-openai-rocm:v0.34.0 \
  bodhan-ai/indic-translate --served-model-name indic-translate \
  --dtype bfloat16 --quantization fp8_per_channel \
  --max-model-len 32768 --max-num-seqs 256 --max-num-batched-tokens 32768 \
  --gpu-memory-utilization 0.95 --enable-prefix-caching \
  --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE"}' --async-scheduling
```

## 2. The actual throughput levers (no fantasy)
1. FP8 weights → ~2× less weight bandwidth (decode-bound small model).
2. AITER FA + hip graphs (`FULL_AND_PIECEWISE`) → removes per-step overhead.
3. Continuous batching with `max_num_seqs` swept at 128/256/512 (H100 peaked ~256; expect similar).
4. `max_num_batched_tokens=32768` with chunked prefill (default).
5. **Length-sorted batching in our client** (shortest-first) — biggest client-side win on mixed Q+A lengths.
6. Non-streaming (that's how bulk pipelines run; Bodhan's own H100 sweep nearly doubled throughput non-streaming).
7. Early stop on `<turn|>` (no 512-token over-generation).
8. 8 independent replicas on an 8-GPU node + a simple round-robin router — linear scaling, no TP overhead.
9. Prefix caching ON (cheap), but don't expect much — prompts diverge fast.

## 3. Mandatory acceptance gate (~45 min before full run)
Run on ONE GPU before spending anything at scale:
- bf16 vs fp8_per_channel vs fp8_per_tensor; AITER FA vs TRITON_ATTN; concurrency 1/16/64/128/256/512.
- Record: output tok/s, TTFT, TPOT, peak VRAM, and **translation quality on 20 sentences × 4 languages** (Hindi, Tamil, Bengali, Gujarati) — FP8 regressions must be <1% vs bf16 or we ship bf16.
- Reference (Bodhan H100 bf16): 14,442 output tok/s at conc 256 non-streaming. If we land ≥60% of that per-GPU we're in great shape; report the real ratio, not a prediction.
- Only after the gate: scale to all GPUs.

## 4. Pipeline design (clean, resumable, auditable)

**Input**: JSONL, one row per document: `{"id": "sha1-of-text+lang", "text": ..., "tgt": "hin_Deva"}` (FLORES-style codes per the official prompt contract).
**Prompt** (official contract, verbatim): single user turn, no system:
`Translate the following text into {LANGUAGE_NAME}:\n\n{text}` with the contract's exact language names (`Hindi`, `Tamil`, ...). Stop strings `["<turn|>"]`, temperature=0, max_tokens=512 (Q+A) / 2048 (documents).
**Output** (append-only per-shard JSONL + a SQLite/JSON status ledger):
`{"id", "tgt", "src_sha1", "translation", "model":"indic-translate", "quant":"fp8_per_channel", "tok_out", "latency_s", "status":"ok|error|retry", "attempts"}`
- Shard size 5,000 docs; each shard is idempotent — rerunning a shard overwrites only `status!=ok` rows (resume = read ledger, skip ok).
- Per-shard atomic rename (`shardN.jsonl.tmp` → `shardN.jsonl`) so a spot-kill never corrupts output.
- Errors: 3 attempts with exponential backoff, then `status:"failed"` with the raw error. Never block the fleet on one bad doc.
- Every Nth shard: log tokens/sec aggregate so we see drift early.

**Validation (built into the run, not after)**:
- Math items: numeric-answer match vs gold (exact).
- 2% random sample per language: back-translate + judge (the same model or the reasoning teacher) at NPI's ≥75 rule; anything below threshold → `status:"needs_review"`, excluded from SFT slice.
- 20 hand-checked sentences/language at start and end (eyeball log, saved).

## 5. Sizing
Actual job = questions+answers only (~400M tokens across 10 languages; thinking is never translated, one marker line added downstream):
- At 5,000 tok/s/GPU: 400e6/5000 ≈ **22 GPU-hours** → ~3h on an 8-GPU MI300X node.
- At 10,000 tok/s/GPU: ~11 GPU-hours → ~1.5h on the node.
Cost bounds at provider rates: TensorWave $1.71/GPU-h → ~$19–38; Crusoe $3.45 → ~$38–76; Azure ND96isr (8 GPUs, spot) ~$1.11/GPU-h → ~$12–25.

## 6. What I need from you to execute tonight
1. **The MI300X access**: provider, SSH host/user/key (or Azure subscription + permission to create the ND96isr VM).
2. **HF token** with Bodhan access (I have the one from this machine if it's the same account).
3. **The input dataset** (you said you'll supply the tokens/data) — ideally as JSONL `{id, text, tgt}` or a source repo/split list; I'll shard it per §4.
4. Provider choice if you have a preference: Azure (cheapest spot) / TensorWave / Crusoe / your own box.

## 7. Fallbacks
- FP8 quality regression >1% → ship bf16 (still fast with AITER FA + graphs).
- vLLM ROCm problem on this model → SGLang v0.5.23-rocm10-mi30x with `SGLANG_USE_AITER=0 --attention-backend triton --quantization fp8` (their Gemma-4 guide explicitly disables AITER for E2B/E4B).
- No MI300X capacity tonight → L40S FP8 fleet on our AWS G-quota (measured 3,933 tok/s/GPU, ~28 GPU-hours for 400M).
