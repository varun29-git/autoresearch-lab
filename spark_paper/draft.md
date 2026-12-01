# Evidence-Bound Post-Training for Indic Language Models

## Vocabulary transplantation, specialist data, and reliable reinforcement-learning infrastructure

**Working manuscript — 1 December 2026**  
**Status:** systems and data draft. Specialist-teacher training, on-policy distillation, final benchmark evaluation, and production-release certification are not complete. No result in this draft should be read as a state-of-the-art claim.

## Abstract

Multilingual post-training depends not only on model scale and data volume, but also on whether tokenization, answer labels, reward checks, termination measurements, and run provenance remain consistent throughout the pipeline. We present an evidence-bound post-training system for seven Indic languages built from Spark-X2.6-1.7B and a fixed 65,536-piece vocabulary. The system combines exact embedding-row transplantation, an assistant-masked curriculum for thinking and non-thinking responses, conservative repair of specialist rewards, and three domain-specialist reinforcement-learning recipes. We describe a 142,080-row candidate whose science answers are recovered from raw teacher evidence, whose reading answers are aligned to source passages, and whose instruction and tool constraints are validated through executable schemas and registries. Online group-relative policy optimization removes zero-variance groups during training, avoiding a prerequisite of 987,712 offline scoring generations. A hash- and tokenizer-bound launch protocol links the data, configuration, and resume checks. Preliminary diagnostics also show why generation caps can obscure both quality and evaluation cost: in one partial math sample, nine of 24 responses exceeding 8,192 tokens accounted for 87.6% of generated tokens. Our present contribution is therefore a verified training and evaluation foundation; claims of downstream improvement await matched, completed experiments.

**Keywords:** Indic language models, multilingual post-training, vocabulary transplantation, GRPO, data integrity, evaluation methodology.

## 1. Introduction

Improving a multilingual language model is commonly framed as a problem of adding tokens, parameters, or training examples. In practice, post-training can fail at less visible boundaries. A shuffled multiple-choice option invalidates an otherwise correct teacher label. A reading answer detached from its passage rewards hallucination. A prompt encoded with a different tokenizer can pass a file-level data check while no longer representing the audited text. A response that is correct after an unusually long trace can be counted as a failure under an arbitrary generation cap. These are not merely implementation inconveniences: they alter the learning signal and the conclusions supported by evaluation.

This work addresses those boundaries in an Indic post-training pipeline covering Hindi, Marathi, Kannada, Telugu, Tamil, Gujarati, and Bengali. We start from Spark-X2.6-1.7B and retain English, code, mathematics, and tool-use routes alongside the seven target languages. The system is designed around four questions:

1. Can reward labels and constraints be tied to executable or raw-source evidence rather than inherited metadata?
2. Can specialist teachers improve Indic capabilities without silently replacing the English teacher or mixing incompatible vocabulary layouts?
3. Can online difficulty handling replace an expensive corpus-wide pass-rate scoring stage without changing the correctness of the policy-gradient update?
4. Can evaluation distinguish accuracy, termination, repetition, and throughput rather than collapsing them into one capped-generation score?

Our completed contributions are:

- a fixed-size vocabulary transplant that preserves retained embedding rows exactly and initializes new rows from their stock constituents;
- an assistant-masked post-training curriculum supporting thinking, non-thinking, tool-use, and long-sequence data;
- a 142,080-row, structurally audited specialist candidate with explicit source evidence and domain-specific repair;
- three Indic specialist-teacher recipes using online zero-variance group-relative policy optimization (GRPO), token-mean clip-higher updates, truncated importance correction, and forced-close training variants;
- a portable launch protocol binding data hashes, tokenizer identity, selected pools, and semantic resume configuration; and
- a termination-aware evaluation methodology, informed by measured long-generation tails and an inference-engine microbenchmark.

We do not yet claim that the specialist teachers improve accuracy, that on-policy distillation improves over supervised training, or that a particular context length or production-quality threshold has been reached. Those are experimental questions reserved for the final evaluation.

## 2. Base model and vocabulary transplantation

### 2.1 Base architecture

The audited stock Spark Base artifact contains 1,707,657,216 unique parameters and uses tied embeddings. It has 28 transformer layers, hidden width 2,048, a GELU-gated feed-forward width of 6,656, eight query heads, and two key/value heads. Attention alternates three 512-token sliding-window layers with one full-attention layer. These architectural facts describe the donor model; they are not evidence of a trained context length in our derived system.

The present work uses a 65,536-piece byte-level BPE and a separate full-vocabulary 4B agent initialization where required. English routes continue to use the stock 4B teacher with its original 44,224 vocabulary rows. The Indic teachers use all 65,536 rows. Keeping these layouts explicit prevents an English teacher with untrained transplanted rows from being treated as an Indic teacher by default.

### 2.2 Fixed-size graft

The graft keeps token IDs 0–13 pinned and retains all 113 added tokens. Kept Spark pieces preserve their relative order, and BPE merge ancestors are closed so that retained merges remain realizable. English, code, and mathematics candidates compete with Indic candidates using occurrences measured on the curriculum sample, producing a fixed table of 65,536 entries rather than an unbounded union.

For a retained token row, transplantation copies the donor embedding bit-for-bit. For a new row, the initializer is the plain mean of the stock-Spark constituent rows:

\[
 e_{\mathrm{new}} = \frac{1}{|\mathcal{C}|}\sum_{j\in\mathcal{C}} e_j,
\]

where \(\mathcal{C}\) is the set of donor rows composing the new token. Every non-embedding tensor is preserved, and the input/output embedding tie remains intact. This initialization is a starting point for alignment training, not evidence that the new rows begin with donor-equivalent loss.

An earlier 114,276-token vocabulary study is not used as a measurement of this 65,536-token model. Its token table, initialization rule, and evaluation setting differ; combining those results with the present model would be a category error.

## 3. Post-training curriculum and response formats

The supervised data implementation packs conversations into stages of 4,096, 8,192, 16,384, and 32,768 tokens, with respective row-token allocations of 0.1, 0.2, 0.3, and 0.4. Conversations remain separate attention segments, and loss is restricted to trained assistant spans. Tool outputs remain context; assistant tool calls are trained.

Thinking rows include a target-language line, English reasoning, the closing thinking marker, and the final answer. Non-thinking rows train the answer following the thinking close. This separation allows a single data and evaluation framework to compare reasoning modes without assuming that they share a length distribution.

The renderer rejects forged special-token text, foreign-identity answers, target-script mismatches, and overlong rows. The packer preserves document isolation and assistant-only targets. These are implemented curriculum and masking contracts. Final training-token counts and optimization hyperparameters must be taken from the corresponding run contracts rather than inferred from a curriculum design document.

## 4. Evidence-bound specialist data

### 4.1 Candidate construction

The current candidate contains 140,329 training rows and 1,751 held-out rows. Its two splits pass structural audits with zero recorded errors. The candidate contains both English and Indic data; the three teacher recipes described below select only their intended Indic subsets.

| Pool | Train | Held-out |
|---|---:|---:|
| Mathematics | 51,937 | 427 |
| Science | 14,229 | 266 |
| Knowledge and reading | 22,925 | 223 |
| Instruction following | 10,511 | 110 |
| Translation | 12,764 | 199 |
| Tools | 16,949 | 145 |
| Customer support | 2,660 | 182 |
| Code | 8,354 | 199 |
| **Total** | **140,329** | **1,751** |

Construction also uses 9,649 raw science-answer records, 19,819 IndicSQuAD answer/passage alignments, and a native instruction-following pool of 6,320 training and 80 held-out records before decontamination, validation, and deduplication. Input evidence counts are not interchangeable with retained-row counts.

### 4.2 Science labels and mathematical quarantine

Science repair begins with the raw trained-assistant answer rather than the previous gold label. The parser accepts a terminal answer in the displayed A–J label space, including native answer prefixes and common Markdown variants. Displayed options retain their original, possibly shuffled labels; an answer is never remapped according to option order.

Duplicate labels, duplicate normalized option text, missing evidence, multiple terminal answers, absent displayed labels, and malformed prompts fail closed. Reasoning variables and nonterminal answer-like text are not promoted to gold labels. The repair modifies only the gold field associated with an exact row ID.

Mathematical equivalence remains delegated to `math_verify`. Quarantine is reserved for known-bad, open-example, and enumerated multi-part prompts whose metadata does not support a single reliable target. This is intentionally narrower than replacing mathematical equivalence with a string matcher.

### 4.3 Reading knowledge and abstention

IndicSQuAD answers are rebuilt from source answers and their corresponding passages. An answer must occur in the matching passage and satisfy the target-language check; missing or inconsistent alignment removes the row. Reading comprehension uses best token-level F1, while closed-book TriviaQA distinguishes exact answers, bare abstentions, and unsupported guesses. A hedged statement followed by a guess is not counted as a valid abstention.

Normalization maps every Unicode decimal digit (`Nd`) to its ASCII value before comparison. This prevents a superficial script difference from turning an otherwise exact numeric answer into a failure.

### 4.4 Instructions, translation, and tools

Instruction-following validation checks supported languages, malformed arguments, contradictory case requirements, incompatible paragraph counts, and conflicts between repeated-keyword and unique-word constraints. Additional constraints are instantiated through the actual IFEvalG registry and built with their supplied arguments. Constraints that cannot be constructed are rejected rather than silently ignored. Native instruction rows retain their supplied split and require benchmark decontamination before merging.

Translation rows receive an explicit target-language instruction. References are validated in the gold language, deduplication is direction-aware, and non-translation source material is removed.

Tool schemas are checked recursively, including nested objects, arrays, required properties, enums, additional properties, and offered-tool membership. Numeric-string normalization is deliberately narrow and recorded as metadata. Unknown tools, unsupported targets, and exact retries following an explicit tool error are rejected.

Customer-support actions use deterministic quotas: 25% escalation, 25% lookup, 15% authentication, and 35% mutation or other actions. The feasible total is bounded by the available categories, and shortages raise an error instead of being hidden by renormalization. Valid held-out rows are not subsampled to satisfy training quotas.

### 4.5 Thinking and non-thinking variants

Indic mathematics and science rows receive same-split non-thinking variants with direct-answer caps of 2,048 and 1,024 tokens, respectively. Source metadata, gold, language, and target are retained. Base rows are curated before these variants are re-added, preventing user-text deduplication from deleting every non-thinking variant as a duplicate of its thinking source.

## 5. Specialist teachers and online optimization

### 5.1 Teacher decomposition

Three Indic teachers cover distinct capabilities. English pools, including code, remain assigned to the stock English 4B.

| Teacher | Pool mixture | Thinking-mode mixture | Train | Held-out |
|---|---|---|---:|---:|
| Indic STEM 1.7B | math 0.60, science 0.40 | high 0.50, low 0.30, off 0.20 | 33,730 | 464 |
| Indic Language & Knowledge 1.7B | instructions 0.50, knowledge 0.35, translation 0.15 | low 0.40, off 0.60 | 34,325 | 435 |
| Indic Agent 4B | customer 0.60, tools 0.40 | low 0.40, off 0.60 | 4,371 | 151 |

The two 1.7B recipes require the final 32K-stage original PyTorch initialization. The agent requires a separate full-vocabulary 4B transplant; it does not substitute the 1.7B initialization or the stock 44,224-row teacher.

### 5.2 Online group-relative updates

Each training step samples a group of \(G=8\) responses per selected prompt. For scalar rewards \(r_i\), the implementation computes

\[
 A_i = \frac{r_i-\operatorname{mean}(\mathbf r)}{\operatorname{std}(\mathbf r)+\epsilon}.
\]

Groups with identical rewards have zero variance and are discarded. Prompts for which every natural rollout is correct, finished, and non-looping are retired from subsequent draws. Consequently, measuring pass rates offline for every prompt is an optional curation optimization, not a prerequisite for a valid gradient. In the current candidate, an eight-sample offline pass would have required \(123{,}464\times8=987{,}712\) completions before training.

The clipped update uses token-mean normalization and clip-higher bounds 0.2 and 0.28. Because the sampler is BF16 and the training forward can use FP8, each token advantage is weighted by a truncated importance correction

\[
 w=\min\!\left(\exp(\log\pi_{\mathrm{old,train}}-\log\pi_{\mathrm{sampler}}),\,2\right).
\]

The policy ratio inside the clipped surrogate is computed against the old training-policy log-probabilities, not against post-update weights. Optional k3 reference KL uses the same global token normalization. These mechanisms are implementations of existing GRPO/DAPO-style ideas, not new algorithms claimed without ablation.

### 5.3 Forced-close variants

A thinking response that reaches its cap before closing can otherwise provide little useful answer-level signal. For such a rollout, the implementation selects a cut uniformly between 25% and 75% of the trace, moves it back to a nearby line break when available, appends the thinking close, and samples an answer within at most one quarter of the original cap. The appended close receives importance weight one.

Forced variants can create reward variance when every natural rollout rambles. They are excluded from natural-rollout retirement and evaluation metrics, preventing an artificial close from being reported as a naturally successful termination.

## 6. Provenance, launch validation, and evaluation safeguards

A structural candidate is not itself a launch authorization. The prepared launch manifest records the train and held-out SHA-256 digests, row counts, candidate-manifest digest, tokenizer digest, structural audits, and selection policy. Artifact filenames are relative to an explicit data root, allowing relocation without weakening hash checks. `release_ready` remains independent of `training_data_ready`.

Before model construction, the launcher verifies:

- exact data and tokenizer hashes;
- original PyTorch initialization weights and the model initialization directory;
- supported pools, languages, and thinking modes with positive, complete mixture shares;
- nonempty selected training and evaluation buckets;
- valid prompt lengths, generation caps, and pack-length feasibility; and
- a compatible checkpoint and preflight record for resume.

A base-problem exclusion removes its non-thinking derivative from both training and evaluation. Resume compares the complete semantic configuration, including the seed, precision, KL settings, mixture, exclusions, and loss parameters. Operational time and checkpoint-cadence settings may change without silently changing the learning problem.

Evaluation uses deterministic greedy decoding for checkpoint selection and reports pool/language/mode cells. The full teacher recipes use every eligible held-out row. Accuracy, closed-thinking or EOS rate, repetition rate, abstention, and generated-token counts remain separate. Small cells are diagnostic; they are not sufficient for production-release claims. Absolute release gates require per-cell accuracy and EOS minima and loop maxima rather than a small average improvement over supervised initialization.

## 7. Preliminary measurements and evaluation methodology

### 7.1 Inference-engine microbenchmark

A completed forced-generation microbenchmark compared identical BF16 inference on one A10G and one L4. Each device generated 65,536 tokens across 128 prompts of 512 forced tokens. A10G completed in 15.240 seconds (4,300.235 generated tokens/s), compared with 22.720 seconds on L4 (2,884.459 generated tokens/s), a ratio of 1.49×. This is an engine-throughput result for the measured configuration, not an accuracy result or a general hardware ranking.

### 7.2 Long-generation diagnostics

Natural-EOS diagnostics expose a second, distinct issue: evaluation time is dominated by a small number of very long generations. In a partial MATH-500 diagnostic containing 136 saved responses, 21 responses above 8,192 tokens accounted for 76.1% of all generated tokens. In a separate 24-response math-gate sample, nine responses above that threshold accounted for 87.6%. One naturally stopped math-gate response contained 164,890 tokens and represented 49.7% of the tokens in its sample.

These observations are not final benchmark scores and are not used to estimate full-set accuracy. They demonstrate two methodological requirements. First, capped and natural-EOS evaluations answer different questions and must not be compared as if they were identical. Second, fixed small batches can make a single long response determine the wall time of an entire evaluation wave. Future throughput comparisons should therefore report both device-level decoding throughput and end-to-end scheduling efficiency.

### 7.3 Final comparison protocol

The final study should compare matched supervised and specialist-teacher checkpoints under identical prompts, token budgets, thinking modes, decoding seeds, and scoring rules. We will report raw correctness, EOS-strict correctness, unfinished responses, loops, and generated-token distributions. Pass@1 and pass@4 require independent seeded samples; greedy duplicates are not a meaningful pass@4 estimate.

MATH-500 and GPQA Diamond will be evaluated with high thinking, alongside Indic mathematics, science, instruction-following, translation, knowledge, customer-support, and tool-use evaluations. Subsampled tasks will be named with their actual denominators, and conditional-on-closure accuracy will not be substituted for full-set accuracy. Ablations should isolate data repair, teacher specialization, online filtering, and forced close wherever compute permits.

## 8. Limitations and unfinished experiments

This manuscript currently establishes implementation and data integrity, not downstream superiority. The three specialist teachers have not completed training, on-policy distillation has not been verified, and no final specialist benchmark result is available. The intended-GPU strict-load/train/resume smoke test remains a launch gate. Production release remains blocked on sufficiently large external evaluations.

The inherited one-million-position configuration is not evidence of trained or measured long-context behavior. Curriculum stage lengths and run-contract token counts must be reported separately. Earlier stock-model, 114K-tokenizer, and current 65K-tokenizer measurements are not interchangeable. Finally, some per-language/mode held-out cells are too small to support fine-grained quality claims even though the complete eligible sets are used for checkpoint selection.

## 9. Conclusion

We have built an evidence-bound foundation for Indic post-training that treats tokenization, labels, rewards, prompts, and run configuration as parts of one reproducible contract. The completed system combines conservative data repair with online specialist optimization and explicit termination-aware evaluation. Its immediate value is methodological: it removes several silent ways in which multilingual training and evaluation can produce persuasive but invalid conclusions. The next stage is to test whether these safeguards translate into measurable improvements over matched supervised and stock-teacher baselines.

## References

[1] Shao, Z. et al. *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models.* arXiv:2402.03300, 2024. Introduces GRPO.

[2] Yu, Q. et al. *DAPO: An Open-Source LLM Reinforcement Learning System at Scale.* arXiv:2503.14476, 2025. Describes clip-higher, token-mean policy gradients, and dynamic-sampling motivation.

[3] Popović, M. *chrF++: Words Helping Character n-grams.* arXiv:1708.02809, 2017. Character/word n-gram F-score used for translation evaluation.

[4] Zhou, J. et al. *Instruction-Following Evaluation for Large Language Models.* arXiv:2311.07911, 2023. Constraint-based instruction-following evaluation.

[5] Hendrycks, D. et al. *Measuring Mathematical Problem Solving with the MATH Dataset.* arXiv:2103.03874, 2021.

[6] Rein, D. et al. *GPQA: A Graduate-Level Google-Proof Q&A Benchmark.* arXiv:2311.12022, 2023.

[7] XHToken. *Spark-X2.6-1.7B Base and accompanying model artifacts.* Model configuration and donor checkpoint used for architecture and vocabulary transplantation.

[8] Sarvam AI. *IndicSQuAD and Indic language data resources.* Source answer/passage evidence used for reading-data alignment.

---

## Internal claim ledger — remove or move to supplementary material before submission

### Completed and directly supported

- 65,536-row graft and plain-mean constituent initialization are implemented.
- The 142,080-row candidate has zero structural-audit errors and verified artifact/tokenizer hashes.
- The three teacher recipes cover 72,426 selected training rows in total; all three configurations pass CPU preflight.
- The standard-library suite has 136 passing tests, with two additional patched-runtime integration tests.
- The A10G/L4 forced-generation throughput microbenchmark is complete.
- The long-generation observations in Section 7.2 are measured on saved partial generations and are labeled accordingly.

### Not yet claims of the paper

- Specialist training has finished or improved any benchmark.
- OPD or a final dense merge has completed.
- The model is release-ready or state of the art.
- The 32K stage validates all longer inherited context settings.
- Earlier tokenizer experiments measure the current 65K model.
- Partial MATH-500, GPQA, AIME, Indic, code, customer, or tool scores are final results.
