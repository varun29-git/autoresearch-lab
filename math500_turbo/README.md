# Spark single-GPU high-thinking evaluation

Reusable AWS runners for `sft_v1_s16384_ce/ckpt-0003120`. They create new evaluation instances only; they do not connect to or control training GPUs. Logs, checkpoints, generations, and scores stay in S3.

## Measured engine choice

Identical BF16 workload: 128 prompts, 512 generated tokens per prompt, high thinking, vLLM 0.32.0, 65,536 generated tokens.

| GPU | Generated tokens/s | Benchmark time |
|---|---:|---:|
| A10G (`g5.2xlarge`) | 4,300.235 | 15.240 s |
| L4 (`g6.2xlarge`) | 2,884.459 | 22.720 s |

A10G was 1.49x faster and is the default for the additional suites.

## MATH-500

Use a fresh S3 prefix for each campaign:

```bash
python3 math500_turbo/launch.py --prefix scratch/YOUR-PREFIX launch
python3 math500_turbo/launch.py --prefix scratch/YOUR-PREFIX status
```

After both `benchmark.json` artifacts exist, select the measured winner:

```bash
python3 math500_turbo/launch.py --prefix scratch/YOUR-PREFIX decide
```

The winner runs all 500 MATH-500 problems with high thinking and greedy decoding. The loser terminates. The winner uploads `final.json`, full generations, and `results.tar.gz`, then terminates.

Stop only instances belonging to this runner and prefix:

```bash
python3 math500_turbo/launch.py --prefix scratch/YOUR-PREFIX terminate
```

## Parallel high-thinking suites

```bash
python3 math500_turbo/launch_suites.py --prefix scratch/YOUR-SUITE-PREFIX launch
python3 math500_turbo/launch_suites.py --prefix scratch/YOUR-SUITE-PREFIX status
```

The default launches three A10Gs:

- `mmlu`: Indic MMLU-Pro and MMLU-Indic, English plus Hindi, Bengali, Tamil, Telugu, Marathi, Gujarati, and Kannada; 1,000 seeded items per language/task.
- `gsm`: full GSM8K and GSM8K-Indic with high thinking.
- `reasoning`: GPQA-Diamond, AIME-2026, IFEval, BFCL-Simple, and IFBench, preserving each task's standard sampler and cap.

Launch only selected suites:

```bash
python3 math500_turbo/launch_suites.py --prefix scratch/YOUR-SUITE-PREFIX launch --suites mmlu,gsm
```

Item/language checkpoints and result archives upload periodically. Completed suites upload `done.json` and terminate. To stop only these suite instances:

```bash
python3 math500_turbo/launch_suites.py --prefix scratch/YOUR-SUITE-PREFIX terminate
```

## Engine configuration

`engine_config.json` is packaged into every run. The measured default uses BF16, a 16,384-token window, continuous batching up to 512 requests, a 16,384-token scheduler budget, asynchronous scheduling, prefix caching, chunked prefill, FlashAttention selected by vLLM, and full plus piecewise CUDA graphs.

Useful explicit variants:

- Set `"attention_backend": "FLASHINFER"` to benchmark FlashInfer instead of vLLM's default FlashAttention 2 selection.
- Set `"kv_cache_dtype": "fp8"` only as a separately validated experiment; it changes numerics and can affect long reasoning.
- Set `"quantization"` only for a deliberate quantized evaluation, never as a silent replacement for the BF16 reference.
- `"speculative_config"` accepts vLLM 0.32 speculative configurations. Native Spark DSpark requires a checkpoint containing DSpark draft weights and configuration. Update 3120 has neither, so DSpark cannot be enabled on it directly.

The Spark plugin's custom Triton kernel serves DSpark draft attention. Normal Spark target inference already uses vLLM's fused QKV/MLP, RMSNorm, RoPE, and attention kernels.

## Files

- `launch.py`: A10G/L4 comparison and MATH-500 campaign control.
- `remote_eval.py`: direct checkpoint conversion, fixed benchmark, MATH-500 generation, Math-Verify and legacy scoring.
- `launch_suites.py`: parallel suite campaign control.
- `remote_benchmarks.py`: optimized engine injection into the existing benchmark scorers.
- `engine_config.json`: reusable vLLM settings.
- `launch_passk.py`: five-suite no-thinking campaign on `sft_v1_s32768_ce/ckpt-0000720`.
- `remote_passk.py`: four-sample generation, full-generation resume, and pass@1/pass@4 scoring.

## No-thinking pass@1/pass@4

```bash
python3 math500_turbo/launch_passk.py --prefix scratch/YOUR-PASSK-PREFIX launch
python3 math500_turbo/launch_passk.py --prefix scratch/YOUR-PASSK-PREFIX status
```

The no-thinking campaign uses `sft_v1_s32768_ce/ckpt-0000720` and five parallel A10Gs: MATH-500, MMLU-Pro, MMLU-Indic, GSM8K/GSM8K-Indic, and GPQA/AIME/IFEval/BFCL/IFBench. Every problem receives four independent samples at temperature 1.0 and top-p 0.95. `pass_at_1` is mean correctness over the four samples; `pass_at_4` is the fraction with at least one correct sample. Strict correctness requires EOS, while raw scores, unfinished rate, and repetition-loop rate are also reported. Generations resume per question and remain in S3. Use a new prefix for each campaign and `terminate` only that prefix when cleanup is required.

The AWS profile, AMI, security group, checkpoint key, and plugin commit are pinned in the launchers. Review and update those constants for another account or checkpoint. VM retry loops resume from converted weights and item checkpoints; every VM has an independent hard shutdown timer.
