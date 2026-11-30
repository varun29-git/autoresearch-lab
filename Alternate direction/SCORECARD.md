# Measurable candidate scorecard and provisional engineering recommendation

## Evidence labels

- **M:** measured locally on actual pinned artifacts.
- **D:** derived exactly from audited architecture/file formats.
- **P:** publisher claim; not independently reproduced here.
- **U:** unmeasured; excluded from any composite ranking.

No total score is presented while controlled Base quality and device speed are unmeasured. A small numerical engineering subscore would hide the decisive missing evidence.

## Selection criteria

| Criterion | A — Qwen3-1.7B-Base | B — Spark-X2.6-1.7B-Base | C — MiniCPM5-2B-Base |
|---|---|---|---|
| License/commercial use | **D:** Apache-2.0 | **D:** Apache-2.0 | **D:** Apache-2.0 |
| Dense architecture | **D:** yes | **D:** yes | **D:** yes |
| Unique/non-embedding parameters | **M:** 1.7206B / 1.4094B | **M:** 1.7077B / 1.4392B | **M:** 2.5168B / 1.9820B |
| Vocabulary matrices | **M:** one tied 311.16M | **M:** one tied 268.44M | **M:** two untied, 534.77M total |
| Official target-language evidence | **P:** all seven listed; no per-language Base scores | **P:** en/zh metadata; no seven-language Base evidence | **P:** en/zh metadata; no seven-language Base evidence |
| Controlled seven-language quality | **U** | **U** | **U** |
| Controlled Base English/STEM/code/general | **U**; publisher Base aggregates are not used as a controlled ranking | **U** | **U** |
| Overall smoke tokens/byte, lower is better | **M:** 0.39835 | **M:** 0.20197 | **M:** 0.48563 |
| English smoke tokens/byte | **M:** 0.29346 | **M:** 0.31196 | **M:** 0.28977 |
| Exact observed target-script character coverage | **M:** 31–89% by script | **M:** 90–100% by script | **M:** 0–25% by script |
| Conservative vocabulary-surgery result | **M:** tied/padding-aware tooling; no target selected | **M:** 90,511 tokens; 65K needs 24,975 more evidenced deletions | **M:** untied tooling; package remains over target |
| Mean direct ternary weight error, 3 tensors | **M:** 0.59359 | **M:** 0.58905 | **M:** 0.62869 |
| Mean calibrated weight error, synthetic activations | **M:** 0.58955 | **M:** 0.58550 | **M:** 0.62334 |
| Full-model logit/language/STEM/code degradation | **U** | **U** | **U** |
| 65K pure TQ1_0 package estimate | **D:** 332.86 MB / 317.44 MiB | **D:** 342.22 MB / 326.37 MiB | **D:** 484.90 MB / 462.44 MiB |
| 65K pure TQ2_0 package estimate | **D:** 405.21 MB / 386.44 MiB | **D:** 415.97 MB / 396.70 MiB | **D:** 590.38 MB / 563.03 MiB |
| Default-mixture warning | **D:** TQ1 414.65; TQ2 480.71 MB | **D:** TQ1 424.01; TQ2 491.47 MB | **D:** TQ1 613.88; TQ2 706.78 MB |
| BF16 KV cache at 4096 tokens, batch 1 | **D:** 448 MiB | **D:** 77 MiB with local-window cap | **D:** 168 MiB |
| Native configured context | **D:** 32K | **D:** 1M config; practical mobile context unvalidated | **D:** 524K config, 131K card; discrepancy |
| Official fine-tuning ecosystem | **D:** broad and standard | **D:** custom LlamaFactory guide; Base CPT unverified | **D:** broad standard-Llama ecosystem |
| Android full-model prefill/decode/TTFT/RSS/energy | **U** | **U** | **U** |

Package estimates include the actual tokenizer JSON bytes and high-precision norms but exclude GGUF container metadata. They are exact tensor-block arithmetic, **not measured artifact sizes**. Default TQ mixtures are larger because embeddings/output remain Q4_K/Q6_K. Actual conversion must reject fallbacks and measure file bytes.

Tokenizer figures use only 25 handcrafted smoke samples (3,758 bytes) and are not language-quality scores. Ternary figures use three actual weight matrices per candidate with block size 128; calibration uses synthetic normal activations. Neither is a full-model result.

## What to retain, adapt, protect, and test

### A — first controlled-evaluation candidate

1. **Retain:** 28-layer standard Qwen3 implementation, Q/K RMSNorm, GQA, RoPE, SwiGLU, tied storage, and broad official inference/fine-tuning support.
2. **Adapt:** measure and improve per-language Indic capability; test no-surgery CPT before 65K/96K vocabulary changes; remove padded rows only through an explicit mapping.
3. **Do not modify:** Q/K normalization ordering, special IDs, or tied input/output semantics without a matched experiment. Do not treat 119-language coverage as proof of seven-language competence.
4. **Irreversible-degradation risk:** aggressive vocabulary deletion, naive ternary conversion, dropping Q/K norms, or uncontrolled Indic-heavy CPT causing English/STEM/code forgetting.
5. **Required experiments:** controlled Base suite; no-surgery vs surgery CPT; direct vs CAT-style calibration vs QAT vs QAT+teacher; pure TQ1/TQ2 package/quality; full Android memory/speed. Existing CAT-Q Qwen3-1.7B artifacts are relevant research references but are not this Base checkpoint and have no seven-language evidence.

### B — strong tokenizer/KV alternative, quality unproven

1. **Retain:** fused QKV layout, head-wise sigmoid gate, local/global attention, dual RoPE, GELU, tied head, and native Spark converter.
2. **Adapt:** substantial Indic CPT/SFT is necessary; compare the measured 90,511-token conservative vocabulary with 96K/128K before attempting 65K.
3. **Do not modify:** fused Q/K/V row order, local/global layer pattern, or gate semantics. Do not apply one undifferentiated scale analysis to Q, K, and V.
4. **Irreversible-degradation risk:** forcing 65K, discarding useful multilingual/script coverage, treating post-trained reasoning results as Base quality, or breaking hybrid attention during mobile conversion.
5. **Required experiments:** Base fluency/factuality in every target language; CPT retention; actual 90K/65K surgery recovery; gate and fused-QKV quantization sensitivity; local-window-aware KV/runtime validation. Its tokenizer and KV advantages justify keeping it second despite the unproven quality substrate.

### C — third, currently incompatible with the package objective

1. **Retain:** standard Llama implementation, untied output head, GQA with small KV cache, and broad runtime support.
2. **Adapt:** major Indic tokenizer and language adaptation; independently remap input and output matrices; test outlier-sensitive early layers.
3. **Do not modify:** do not tie the head or prune layers solely to claim <400 MB. Such changes require a new architecture/training objective and matched quality evaluation.
4. **Irreversible-degradation risk:** untied-head surgery, aggressive vocabulary pruning, and early-layer ternary outliers. The measured first-layer Q projection error was 0.69226 direct / 0.68402 calibrated.
5. **Required experiments:** controlled Base quality first, then package-feasibility review. Pure 65K TQ1/TQ2 estimates remain 484.90/590.38 MB before container metadata. A larger-package product or reviewed structural change would be needed; do not present C as the leading mobile candidate.

## Provisional recommendation

**Continue in the mandated A → B → C order, with A as the first full Base-evaluation and adaptation candidate, B as the close tokenizer/KV alternative, and C on hold for the sub-400 MB track.** This is an engineering sequencing decision, not a final model-quality selection.

A currently offers the best combined path: official coverage of all seven languages, tied vocabulary storage, a 65K TQ1 package estimate comfortably below 400 MB, and directly relevant CAT-Q/ParetoQ research. Its TQ2 case is only borderline below 400 MiB and above 400 MB decimal, and its Indic tokenizer is less efficient than B's. Base per-language quality is still unmeasured.

B has the best measured tokenizer efficiency and the smallest KV cache, with a viable TQ1 package estimate. It could win if controlled CPT establishes strong Indic quality without unacceptable English/STEM/code regression. Its 65K vocabulary is not yet realizable under the conservative policy, and the older generation evidence warns against assuming competence from vocabulary coverage.

C may have valuable quality in some post-trained configurations, but its Base-specific evidence is missing, its two vocabulary matrices are costly, and no tested ternary configuration approaches the package requirement. It should not lead this mobile programme.

## Required decision scorecard after the next authorized full-model runs

Use these weights only after every cell has controlled evidence: seven-language quality 25%; English/STEM/code/general retention 25%; tokenizer/surgery 10%; full-model ternary recovery 15%; measured Android quality/speed/memory 20%; training/license/operations 5%. Report per-language and per-task results, not just a weighted mean. Any severe language collapse, commercial-license blocker, fallback-contaminated artifact, or actual 4 GB OOM is a veto regardless of average score.
