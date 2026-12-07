# Terminus paper audit and completion register

**Scope:** all existing Terminus manuscripts in `manuscript/`, `paper/`, and `spark_paper/`, with the production handoff and available Spark evidence as the factual baseline.

**Review date:** 7 December 2026.

**Disposition:** `spark_paper/terminus_1_5b_technical_report.tex` is now the authoritative current report. The earlier Stack 4 manuscripts remain historical design documents, not parallel current model papers.

## 1. What was wrong with the existing writing

### 1.1 Multiple incompatible projects were presented as one model

- `manuscript/terminus_draft.md` and `manuscript/terminus_technical_paper.tex` describe the earlier 25-layer, width-2304 Peri-LN/value-residual Stack 4 design and planned dense-to-ternary training.
- `production/ARCHITECTURE.md` supersedes that geometry with a 24-layer, 1,446,478,126-parameter design, twenty 512-token local layers, and global layers 6/12/18/24. The older papers' parameter and storage tables are therefore not current even for Stack 4.
- `spark_paper/` describes a different model: a Spark-derived 28-layer, width-2048, 1,573,439,488-parameter model with a GELU MLP, an attention-output gate, AdamW CPT, and vocabulary transplantation.

The new paper keeps these programs separate. It does not claim Peri-LN, learned value residuals, spectral Muon, ternary QAT, or a completed from-scratch production run for the Spark-derived model.

### 1.2 Specifications, plans, and results were blended

The earlier documents repeatedly use placeholders for future scores, describe intended production training as if it were a central result, and mix historical proxy results with unmeasured full-scale claims. `paper/terminus_systems_paper.tex` is a kernel-level specification, not a model-quality paper; it should remain a systems appendix/reference rather than be marketed as the main technical report.

The Spark report was more compact, but it still:

- called the model an agentic local-device product without completed agent or device evaluations;
- presented progressive 32K training as completed evidence;
- used curriculum targets as if they were realized exposure;
- implied a completed 60B schedule when archived events end at 56.719B targets;
- presented early SFT results and CPT results as one undifferentiated model narrative;
- claimed BOS-consistent evaluation despite the scorer's handling changing during development;
- repeated aggregate gains without reporting late BPB regressions or missing controls;
- used the title “What Trantor forgot,” which is promotional and unrelated to the technical contribution.

The replacement is organized around evidence: tokenizer and architecture, CPT method, evaluation protocol, checkpoint-specific results, both response contracts, limitations, and a completion register.

### 1.3 The previous headline task tables were not traceable

The old Spark report's values of **40.6 MILU** and **38.7 MMLU-Indic**, and its per-language donor/Terminus table, did not match the preserved result artifacts found in this review. Its donor values also conflict with the donor JSON in `Alternate direction/results/evals/`.

There is a complete and readable **24.75B CPT** panel. Its actual macro values are:

| Benchmark | Donor | CPT 24.75B | Delta |
|---|---:|---:|---:|
| MILU | 35.3 | 39.7 | +4.4 |
| MMLU-Indic | 34.5 | 38.4 | +3.9 |
| ARC-Indic | 46.1 | 59.6 | +13.5 |
| MMLU-Pro-Indic | 20.6 | 22.8 | +2.1 |
| BhashaBench | 31.2 | 31.6 | +0.4 |

The 40.6/38.7 headline is therefore not used. The replacement derives its table from those per-language artifacts and says explicitly that this is an intermediate-CPT panel under an evolving evaluator.

The 42.96 MILU and 40.40 MMLU-Indic results in `eval_sft_u1192/indic_bos/` belong to an **SFT checkpoint**, not to the CPT parent. They are not used as CPT results or as an uncontrolled claim of SFT improvement.

## 2. Internal versus external documents

The external paper is `terminus_1_5b_technical_report.tex` and its compiled PDF. It is organized around the model, verified scores, and methodology, with a release-qualification roadmap. This companion file is internal only: it contains document archaeology, conflicting draft values, and evidence-audit details that are not part of the external manuscript.

## 3. Evidence included in the new report

### Directly supported architecture and tokenizer facts

- 28 layers; hidden width 2048; FFN width 6656; 8 query and 2 KV heads; head dimension 256.
- 21 sliding-window layers with window 512 and 7 global layers in three-local/one-global groups.
- Per-head sigmoid output gate; GELU-gated MLP; tied 65,536-row embedding/readout.
- Exact parameter count 1,573,439,488; embedding count 134,217,728; 7.86% fewer total parameters than the donor.
- 44,224 retained donor pieces and 21,312 new pieces; retained rows bit-exact; new rows plain constituent mean.
- 21,247 Sarvam-derived pieces and 113 new target-script characters; IDs 0--13 and 113 added tokens retained.
- Native-script token reductions of 24.7--41.9% on 100 identical documents per target language.

### CPT facts

- New-row alignment: 610,912,766 scored targets.
- Last recorded CPT counter: 56,718,691,135 scored targets and 56,629,693,934 content tokens.
- Nominal schedule: peak 5e-5, warmup 1.007B targets, stable to 50B, cosine anneal over 50B--60B.
- Actual endpoint is before the planned 60B endpoint; last LR is approximately 1.2148e-5.
- Optimizer: AdamW (0.9, 0.95), epsilon 1e-8; projection decay 0.02; embedding/norm decay zero; clip 1.0.
- Two MI300X ranks; 16-sequence microbatch; 16 accumulated microsteps/rank; 512 sequences/update; FP32 gradient reduction.
- Row-wise FP8 forward/input-gradient path; BF16 weight gradients; first four blocks BF16 forward; document-aware variable-length attention.
- Mean logged optimizer-update time 25.93 s, excluding separate evaluation/checkpoint events. No BF16 speedup is claimed.

### Base-model evaluation retained

- Final recorded CPT BPB table: native macro 0.5198 to 0.3863 (25.7% reduction).
- English web/code/math mean 0.4846 to 0.4767 (1.6% reduction).
- Translated and romanized means are shown separately rather than hidden in the native aggregate.
- The complete 24.75B task panel above, including English regressions and per-language details.
- Non-monotonic late behavior is reported: Gujarati native BPB rises after 53.31B, and the romanized macro worsens after 36.76B relative to its earlier value.

### Assistant evidence retained, with explicit limits

- 4K SFT update 1192: MILU 42.96, MMLU-Indic 40.40, ARC-Indic macro approximately 62.6, Belebele macro approximately 72.0.
- 16K SFT update 960: no-thinking full GSM8K 72.33%, n=1319, unfinished 2.12%.
- 4K SFT: simple BFCL 87.5%, GPQA-Diamond 26.77%, IFEval strict 55.45%, IFBench strict 18.0%, with the corresponding denominators and unfinished rates where preserved.
- Auxiliary transplanted post-trained sibling: non-thinking GSM8K 68.0% (n=250) and high-thinking 81.0% (n=100). Different denominators mean these numbers are not a controlled accuracy comparison and are not Terminus SFT results.

The report documents both response contracts in full: low/high thinking with target-language declaration and English reasoning; non-thinking with answer only after the closing marker. It does not assert that effort selection has already been validated in Terminus.

## 3. What is pending before a final model-release paper

### P0 — Required for a defensible final model-quality claim

1. **Evaluate the actual final CPT checkpoint.** Run the complete task suite at 56.72B targets, not just BPB. Preserve per-item outputs, task versions, prompts, shots, letter IDs, BOS behavior, evaluator commit, and model/checkpoint hashes.
2. **Create one matched control grid.** Score the stock donor, the 65K transplant, CPT 24.75B, CPT 56.72B, and the selected SFT parent with exactly the same protocol. Do not splice historical values across evaluator versions.
3. **Close contamination accounting.** Complete near-duplicate detection and train/benchmark overlap checks across all training families, translations, aligned pairs, native-script and romanized material. Exact SHA-256 text deduplication alone does not establish independence. The donor's undisclosed pretraining overlap remains a limitation.
4. **Resolve checkpoint choice.** Either execute the missing B3 interval to the intended 60B schedule or retain 56.72B explicitly as a partial-anneal checkpoint. Compare intermediate and late checkpoints under the same task panel; explain Gujarati and romanized BPB reversals before choosing solely on the last step.
5. **Freeze provenance.** Preserve exact code commit, dependency/image IDs, tokenizer hash, parent/transplant hashes, every data-plan and receipt hash, RNG seed, and resume lineage. Recover the early-alignment optimizer settings and all cited SFT contracts instead of deriving exposure from update ordinals.

### P1 — Required for a complete assistant paper

6. **Bind SFT execution facts.** Record actual scored targets, input slots, context length, parent checkpoint, data weights, optimizer state, LR, and stage transitions for every cited SFT run. The 4K and 16K update IDs alone do not establish exposure.
7. **Run a matched low/high/off comparison.** Same selected checkpoint, prompts, languages, shots, decoding policy, sample counts, and scoring. Report accuracy, answer correctness, natural thinking closure, EOS, unfinished rate, repetition, output-token distributions, prefill/decode latency, and memory. Do not use the post-trained sibling as a Terminus result.
8. **Complete the context curriculum or narrow the claim.** Preserve evidence for 8K/16K/32K stage completion. Measure retrieval and reasoning at each length, including comparison with 4K behavior. The inherited 1,048,576-position field and an available packer option are not evidence.
9. **Evaluate tool use end to end.** Cover schema validity, wrong/unknown tools, repeated calls, tool-result grounding, recovery after tool errors, and multi-turn task success. Simple BFCL-style string construction is only a format probe.
10. **Evaluate generated behavior in every target language.** Include instruction following, reasoning, translation, reading, code-mixing, native-script answers, safety, and manual quality review. Current MCQ likelihood scores do not measure these capabilities.

### P2 — Required for systems, compression, and local-device claims

11. **Separate training from serving numerics.** Measure BF16/FP8 logit and generation parity, accuracy, throughput, and memory with the selected layer policy. Gradient-fidelity microprobes are not a full BF16 training control.
12. **Audit and measure export artifacts.** Bind exact tensor contents, scales, metadata, tokenizer, and runtime code. Measure actual file bytes, loaded peak RAM, KV-cache growth, prefill/decode latency, and memory across the claimed context lengths.
13. **Qualify target devices.** Run sustained generation on named hardware, with power/energy and thermal behavior if mobile or offline claims are retained. No local-device readiness follows from parameter count or training FP8 alone.
14. **Complete data/model governance.** Preserve per-source licenses and generation permissions, including restrictions attached to translated or synthetic data. Do not claim a redistribution-ready model or dataset until that review is complete.

## 4. FP8 mixed-precision framework

The external paper treats FP8 as a first-class systems contribution, following the exposition pattern of DeepSeek-V3 rather than reducing it to one hardware flag.

- Online row-wise E4M3-FNUZ quantization with FP32 scales; maximum finite operand magnitude 240.
- One scale per token row and per weight output channel; transposed weights requantized for input gradients.
- FP8 forward and input-gradient GEMMs; BF16 weight gradients accumulated in FP32. The report does not claim an all-FP8 backward.
- First four decoder blocks use BF16 forward GEMMs based on gradient-fidelity probes; this is a numerical safeguard, not a proven BF16-equivalent training result.
- FP32 master weights, AdamW moments, and FP32 gradient all-reduce.
- BF16/FP32 attention, rotary, sigmoid gate, GELU, residual, and tied-head operations as implemented.
- Fused QKV+RoPE, sigmoid-gated output projection, and GELU MLP paths; side-stream output-projection weight gradient.
- Versioned FP8 weight cache invalidated after each optimizer step.
- Mean logged update 25.93 s; final recorded update 39,004 scored tokens/s/GPU and 127.8 GiB peak allocated. These are absolute measurements of the selected configuration, not a claimed BF16-relative speedup.

## 5. Claims deliberately excluded from the paper

- State-of-the-art or best-in-class multilingual performance.
- A completed 60B CPT run or a final annealed checkpoint.
- Final-CPT MILU/MMLU-Indic scores.
- A measured SFT improvement over CPT without a matched parent control.
- Validated low/high effort control, reasoning-quality gains, or thinking latency savings.
- Completed 32K training, useful one-million-token context, or context extrapolation.
- Autonomous agent capability or reliable real-world tool execution.
- Ternary quantization quality, small model-file size, mobile RAM, latency, energy, or offline readiness.
- Full BF16/FP8 equivalence or a measured FP8 speedup.
- Complete near-duplicate removal, benchmark decontamination, or donor-data independence.
- Production Stack 4 results belonging to the separate from-scratch program.

This register is intentionally specific: every pending item has a measurable exit condition and none needs to be converted into a fictional result for the current report to be complete on its own terms.
