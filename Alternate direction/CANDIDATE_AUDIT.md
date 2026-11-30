# Candidate A → B → C checkpoint and architecture audit

## Provenance and verification boundary

All three checkpoints are dense BF16 causal LMs under Apache-2.0. Commercial modification/distribution is permitted with the applicable notices. No MoE candidate is used.

The audit used the exact pinned revisions below, official HF tree metadata, `config.json`, and every safetensors header. HTTP range reads validated all shapes, dtypes, offsets, contiguous payloads, tensor names, and storage sizes without downloading full checkpoints. LFS SHA-256 values are publisher metadata, not independently recomputed whole-file hashes. Sensitivity labels are architectural heuristics until full-layer measurements exist.

| Order | Candidate | Full checkpoint revision | Checkpoint files and exact bytes |
|---|---|---|---|
| A | `Qwen/Qwen3-1.7B-Base` | `ea980cb0a6c2ae4b936e82123acc929f1cec04c1` | `model.safetensors`, 3,441,185,608; LFS `6df85b39330e5a425ee36253d0f894e4387e4f0a15b9c53cb467d668e6b3a841` |
| B | `XHToken/Spark-X2.6-1.7B-Base` | `b6e9cbe6e41892f2e14bc0eeb5d49c10e951837d` | shard 1, 1,997,108,320, LFS `e0d22917a9c54ffc165c987cfdba930fcd43561af04974addb2e405b3aaee46b`; shard 2, 1,418,232,176, LFS `b01735f35277ac46f6ff4cb065fae362fc92b88e6a31a471cf3472a44b2f2a08` |
| C | `openbmb/MiniCPM5-2B-Base` | `e09861095569642c3cf632d80e3200ee1d30b547` | `model.safetensors`, 5,033,557,128; LFS `d80717e7b8eb21ef43070244ecebd85d6694e4a33602fdb817f366bdb04e1e5a` |

Reproduce with:

```bash
cd "/Users/varundaiya/CI-1/Alternate direction"
python3 scripts/audit_candidates.py --online --output results/candidate_architecture.json
```

The generated JSON contains one row for **every physical tensor** with exact name, shape, dtype, parameter/storage count, shard and payload/file offsets, tying, group, forward/backward operations, pruning/ternary eligibility, and sensitivity rationale. The source commit is recorded in the report.

## Parameter and architecture comparison

“Non-embedding” below excludes the input embedding and any physically independent output head. Thus C's figure excludes both vocabulary matrices. A/B tied heads add no unique stored parameters.

| Metric | A — Qwen3 | B — Spark-X2.6 | C — MiniCPM5 |
|---|---:|---:|---:|
| Physical tensors | 310 | 226 | 381 |
| Unique stored parameters | 1,720,574,976 | 1,707,657,216 | 2,516,756,480 |
| Input embedding | 311,164,928 | 268,435,456 | 267,386,880 |
| Independent output-head parameters | 0 (tied) | 0 (tied) | 267,386,880 |
| Non-embedding parameters | 1,409,410,048 | 1,439,221,760 | 1,981,982,720 |
| Layers / hidden width | 28 / 2048 | 28 / 2048 | 42 / 2048 |
| Query / KV heads | 16 / 8 | 8 / 2 | 16 / 2 |
| Head width | 128 | 256 | 128 |
| FFN width | 6144 | 6656 | 6144 |
| Activation | SwiGLU | GELU-gated MLP | SwiGLU |
| Normalization | RMSNorm + per-head Q/K RMSNorm | RMSNorm | RMSNorm |
| Attention | Full causal | 21 local-512 + 7 global | Full causal |
| Global layer indices | all | 3, 7, 11, 15, 19, 23, 27 | all |
| RoPE theta | 1,000,000 | full 5,000,000; local 10,000 | 5,000,000 |
| Rotary fraction | full head | full: 25%; local: full head | full head |
| Config context | 32,768 | 1,048,576 | 524,288; card says 131,072 |
| Model vocabulary rows | 151,936 | 131,072 | 130,560 |
| Tokenizer rows | 151,665 raw + 4 config-declared + 267 unassigned padding = 151,936 | 131,072 | 130,560 |
| Weight tying | tied | tied | untied |

Long configured contexts are not mobile requirements or evidence of good long-context quality. Evaluate practical 4K/8K operation independently.

## Complete tensor-group inventory

Patterns below expand to every tensor in the generated JSON. Linear matrices use `[out_features, in_features]`; all entries are BF16. `i` ranges over all decoder layers. All matrices are structurally ternary-eligible but quality is unmeasured. Norms stay floating point. Structured pruning is allowed only with coupled producer/consumer changes; vocabulary pruning changes the tokenizer/logit contract and is handled only through reversible vocabulary surgery.

### A — Qwen3-1.7B-Base

| Tensor pattern | Count | Shape each | Forward/backward semantics |
|---|---:|---:|---|
| `model.embed_tokens.weight` | 1 | `[151936,2048]` | Token lookup and tied logits; scatter-add plus accumulated tied weight gradient |
| `model.layers.i.self_attn.q_proj.weight` | 28 | `[2048,2048]` | Q projection, QK RMSNorm then RoPE; attention and weight gradients |
| `model.layers.i.self_attn.k_proj.weight` | 28 | `[1024,2048]` | K projection, QK RMSNorm then RoPE |
| `model.layers.i.self_attn.v_proj.weight` | 28 | `[1024,2048]` | V projection and grouped-query attention |
| `model.layers.i.self_attn.o_proj.weight` | 28 | `[2048,2048]` | Attention output projection |
| `model.layers.i.self_attn.q_norm.weight` | 28 | `[128]` | Per-head Q RMS scale; retain FP |
| `model.layers.i.self_attn.k_norm.weight` | 28 | `[128]` | Per-head K RMS scale; retain FP |
| `model.layers.i.mlp.gate_proj.weight` | 28 | `[6144,2048]` | SiLU(gate) × up |
| `model.layers.i.mlp.up_proj.weight` | 28 | `[6144,2048]` | Up projection |
| `model.layers.i.mlp.down_proj.weight` | 28 | `[2048,6144]` | MLP output projection |
| `model.layers.i.input_layernorm.weight` | 28 | `[2048]` | Pre-attention RMS scale; retain FP |
| `model.layers.i.post_attention_layernorm.weight` | 28 | `[2048]` | Pre-MLP RMS scale; retain FP |
| `model.norm.weight` | 1 | `[2048]` | Final RMS scale; retain FP |

There is no stored `lm_head.weight`, bias, learned position table, or persistent RoPE tensor. Q/K norms apply before RoPE and must not be dropped during conversion.

### B — Spark-X2.6-1.7B-Base

| Tensor pattern | Count | Shape each | Forward/backward semantics |
|---|---:|---:|---|
| `model.embedding.weight` | 1 | `[131072,2048]` | Token lookup and tied logits |
| `model.layers.i.self_attn.q_k_v_proj.weight` | 28 | `[3072,2048]` | Fused Q `[0:2048]`, K `[2048:2560]`, V `[2560:3072]`; split before attention |
| `model.layers.i.self_attn.g_proj.weight` | 28 | `[8,2048]` | Sigmoid gate per query head after attention, before output projection |
| `model.layers.i.self_attn.out_proj.weight` | 28 | `[2048,2048]` | Attention output projection |
| `model.layers.i.mlp.gate_proj.weight` | 28 | `[6656,2048]` | GELU(gate) × up |
| `model.layers.i.mlp.up_proj.weight` | 28 | `[6656,2048]` | Up projection |
| `model.layers.i.mlp.down_proj.weight` | 28 | `[2048,6656]` | MLP output projection |
| `model.layers.i.input_layernorm.weight` | 28 | `[2048]` | Pre-attention RMS scale; retain FP |
| `model.layers.i.post_attention_layernorm.weight` | 28 | `[2048]` | Pre-MLP RMS scale; retain FP |
| `model.norm.weight` | 1 | `[2048]` | Final RMS scale; retain FP |

The `g_proj` group is 16,384 parameters per layer, not an unclassified residual. It is a two-dimensional matrix and can be quantized, but is conservatively high precision in the generic memory scenario because of its gating role. Fused QKV should receive logically separate Q/K/V sensitivity analysis even when stored as one tensor. Local/global RoPE and the gate are mandatory semantics.

### C — MiniCPM5-2B-Base

| Tensor pattern | Count | Shape each | Forward/backward semantics |
|---|---:|---:|---|
| `model.embed_tokens.weight` | 1 | `[130560,2048]` | Token lookup; embedding scatter-add |
| `lm_head.weight` | 1 | `[130560,2048]` | Independent output logits projection |
| `model.layers.i.self_attn.q_proj.weight` | 42 | `[2048,2048]` | Q projection and RoPE |
| `model.layers.i.self_attn.k_proj.weight` | 42 | `[256,2048]` | K projection and RoPE |
| `model.layers.i.self_attn.v_proj.weight` | 42 | `[256,2048]` | V projection and grouped-query attention |
| `model.layers.i.self_attn.o_proj.weight` | 42 | `[2048,2048]` | Attention output projection |
| `model.layers.i.mlp.gate_proj.weight` | 42 | `[6144,2048]` | SiLU(gate) × up |
| `model.layers.i.mlp.up_proj.weight` | 42 | `[6144,2048]` | Up projection |
| `model.layers.i.mlp.down_proj.weight` | 42 | `[2048,6144]` | MLP output projection |
| `model.layers.i.input_layernorm.weight` | 42 | `[2048]` | Pre-attention RMS scale; retain FP |
| `model.layers.i.post_attention_layernorm.weight` | 42 | `[2048]` | Pre-MLP RMS scale; retain FP |
| `model.norm.weight` | 1 | `[2048]` | Final RMS scale; retain FP |

The input and output matrices occupy distinct storage. Do not tie them merely to make the package target; that changes model behavior and requires a separately reviewed training experiment.

## Tokenizer and special-ID details

All three use byte-level BPE, so arbitrary UTF-8 is encodable even where exact script subwords are missing. Encodability is not fertility or proficiency.

- **A:** base BPE has 151,643 entries; raw `tokenizer.json` adds 22 records through ID 151664. Tokenizer configuration declares additional tokens through 151668; the model has 151,936 rows. Mobile export must preserve special-token configuration and handle padded rows explicitly. NFC normalization and byte-level pre-tokenization are used. Native model context is 32K; tokenizer configuration alone does not establish 131K.
- **B:** exactly 131,072 entries and IDs, 130,716 merges, 113 added-token records. BOS 0, EOS 1, PAD 2, UNK 5; FIM IDs 11–13. No automatic BOS/EOS insertion.
- **C:** 130,072 base BPE entries plus special/unused rows to 130,560. There are 478 unused tokens. BOS 0, EOS 1 and 130073, UNK 130074. The template inserts BOS for a single sequence. Presence of a chat template does not make Base an instruction model.

Exact hashes and smoke-corpus metrics are in `results/tokenizer_audit.json`; reversible mapping code is `compact/vocab.py`. Qwen remapping passes the four `added_tokens_decoder` records to `model_mapping_for_checkpoint`, preserves their rows, and explicitly allows removal of only the 267 unassigned padding rows before matrix remapping.

## Existing official inference, training, and quantization support

| Area | A | B | C |
|---|---|---|---|
| Native implementation | Standard `Qwen3ForCausalLM` | Publisher `Spark2_5ForCausalLM`, custom code | Standard `LlamaForCausalLM` |
| Declared/tested framework | Transformers 4.51.0 | Transformers 4.57.1 | Transformers 5.6.2 |
| Official fine-tuning routes | Axolotl, LLaMA-Factory, ms-swift, Unsloth, verl | XHToken LlamaFactory full/LoRA guides; no verified X2.6 CPT recipe | TRL/PEFT, LLaMA-Factory, ms-swift, Unsloth, XTuner |
| Official runtime routes | Transformers, vLLM, SGLang, TensorRT-LLM, llama.cpp, MLX, OpenVINO | Transformers, llama.cpp b10828+, Spark-MLX, vLLM/SGLang plugins | Transformers, vLLM, SGLang, llama.cpp, MLX, LiteRT-LM |
| Existing official quantization | FP8/GPTQ/AWQ/GGUF guides; quantized post-trained variants, not this Base | BF16, FP8, INT8, mixed INT4/INT8, GGUF Q8_0/Q4_K_M | GGUF/MLX/AWQ and LiteRT for post-trained variants, not this Base |
| Native ternary Base artifact | None found | None found | None found |
| Original pretraining corpus/recipe | Not shipped | Not shipped; Base-card wording is ambiguous | Not shipped |

The common deployment path is llama.cpp b10829, commit `5fdfa6282936576d2f352d4b97f397a109f207a6`. Its TQ formats and Android path are implemented in `DEPLOYMENT.md`; no full GGUF conversion or phone run has been performed.

## Language evidence and known limitations

A's official technical report lists all seven target languages in its 119-language coverage and reports Base aggregate English/STEM/code results. It does **not** provide per-language Base scores for the seven targets, training proportions, tokenizer fertility, or ternary degradation.

B/C Hub metadata declares English and Chinese. Their post-trained benchmark tables are not Base results and contain no controlled seven-language Base evaluation. B has many useful Indic subwords and the best smoke-corpus fertility, but earlier generation probes showed factual and fluency failures. C's strong post-trained math/reasoning claims cannot be assigned to Base and do not overcome its package/untied-head costs.

The controlled Base scorecard therefore leaves seven-language, English, STEM, code, and general-reasoning cells unmeasured until `scripts/evaluate_base.py` runs on a frozen evaluation manifest for all three. Wikipedia perplexity from the older probes is optimistic/contaminated and is not used for selection.
