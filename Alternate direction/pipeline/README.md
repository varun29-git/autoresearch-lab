# Cascade-2 → Indic thinking-data pipeline

End-to-end: extract from `nvidia/Nemotron-Cascade-2-SFT-Data` → allocate across 7 languages →
translate with Bodhan FP8 on MI300X → assemble Spark-format thinking traces (3 modes) → validate.

## Files
- `extract_cascade.py` — extract (question, think, answer, gold) from math/science configs,
  filter, decontaminate vs eval sets, allocate per language, shard into JSONL.
- `translate_worker.py` — vLLM offline batch engine. FP8 (`fp8_per_channel`), AITER FA
  (`VLLM_ROCM_USE_AITER=1`), HIP graphs (`FULL_AND_PIECEWISE`), length-sorted batches by
  token budget, greedy + early stop, idempotent resume (ledger per doc), atomic writes.
- `launch_fleet.sh` — one worker per GPU; disjoint shard ownership via stride/offset.
- `assemble_traces.py` — marker line + English think + Indic answer; modes high/low/none;
  writes `cpt/traces.jsonl` (full, replay ≤2×) and `sft/traces.jsonl` (unique, gold-verified).
- `validate_outputs.py` — numeric-answer match vs boxed gold + failure samples.

## Run (MI300X)
```bash
# 0) env: rocm docker vllm/vllm-openai-rocm:v0.34.0, HF_TOKEN with Bodhan access
export HF_TOKEN=... VLLM_ROCM_USE_AITER=1

# 1) extract + shard (CPU, ~30 min for 100k problems)
python3 pipeline/extract_cascade.py --outdir /data/cascade_indic --problems 100000

# 2) acceptance gate (45 min, one GPU)
python3 pipeline/translate_worker.py --data-root /data/cascade_indic \
  --outdir /data/translated --quant fp8_per_channel --limit 200
python3 pipeline/validate_outputs.py --translated-dir /data/translated

# 3) full fleet (8 GPUs)
bash pipeline/launch_fleet.sh /data 8 fp8_per_channel

# 4) assemble + validate
python3 pipeline/assemble_traces.py --translated-dir /data/translated --outdir /data/traces
python3 pipeline/validate_outputs.py --translated-dir /data/translated
```

## Resume
Rerun the same worker command: per-doc ledger skips `status=ok`. Atomic `.tmp` renames mean a
killed run never corrupts completed shards. New workers on the same node must keep the same
stride/offset assignment.

## Fallbacks
- FP8 quality regression >1%: `--quant` unset (bf16), everything else identical.
- vLLM ROCm trouble: SGLang v0.5.23-rocm10-mi30x, `SGLANG_USE_AITER=0 --attention-backend triton`.
- No MI300X: L40S FP8 on AWS G-quota (measured 3,933 tok/s/GPU).
