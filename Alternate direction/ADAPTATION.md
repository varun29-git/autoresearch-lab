# Dense Indic adaptation and ternary recovery plan

## Decision order and evidence rules

Evaluate A (`Qwen3-1.7B-Base`), then B (`Spark-X2.6-1.7B-Base`), then C (`MiniCPM5-2B-Base`). Use the full checkpoint revisions in `compact/candidates.py`. Publisher scores for post-trained models and the existing B/C post-trained shootout are not Base-model selection evidence.

Each stage compares against the untouched Base checkpoint on the same frozen evaluation manifest. Record per-language results, English, STEM, code, general reasoning, tokenizer fertility, memory, and throughput. Preserve the Base tokenizer, checkpoint, source revision, and every old-ID→new-ID map. A failed arm remains in the experiment registry.

## High-information experiment sequence

### E0 — Base and runtime qualification

1. Verify every checkpoint tensor and tokenizer hash; run official architecture inference on a small CPU smoke set where practical.
2. Measure seven-language and English likelihood/MCQ results, STEM and code likelihood/correctness, tokenizer fertility, and full-model memory. Do not use Wikipedia article openings as an uncontaminated quality benchmark.
3. Convert an unmodified checkpoint to BF16 GGUF, inspect the graph, then run direct `TQ1_0` and `TQ2_0` baselines. Record all tensor fallbacks.
4. Reject a candidate from the 400 MB fully ternary track if its actual required package exceeds the target; do not silently prune layers or change geometry to make the number pass. Keep it in the quality comparison if it remains useful for a larger package.

### E1 — Vocabulary necessity and surgery

Run a no-vocabulary-change control before surgery. A tokenizer with fewer tokens is not automatically better: compare bytes/token, sequence length, target-script fragmentation, English/STEM/code preservation, output-head cost, and downstream loss.

For each proposed 65,536/98,304/131,072 variant:

- Protect byte fallback, special/document-boundary tokens, English, code, mathematics, scientific terms, and all target-script coverage. Do not prune solely on frequency in one corpus.
- Emit and validate the complete old-ID→new-ID map and tokenizer/model hash manifest. Rebuild both input and output matrices; C's untied matrices remain untied.
- Copy retained rows exactly. Initialize new rows by old-tokenizer decomposition means as a simple baseline, with an explicit fallback and deterministic hashes.
- Compare that baseline with a ZeTT-style learned embedding initializer before assuming heuristic initialization is adequate. ZeTT reports recovery with less than 1B continued-training tokens in its own setting, but requires a separately trained hypernetwork for each base model; this is not a free or universally transferable guarantee.
- Run short embedding/head warmup and then full-model recovery. Reject surgery if protected-text token strings change unexpectedly or quality does not recover within the predeclared pilot budget.

B's earlier aggressive dry run reached 82,434 entries, not 65,536. Reaching 65K requires a new evidenced allocation/pruning policy rather than deleting more scripts by assumption.

### E2 — Multilingual continued pretraining pilot

Start with a bounded pilot, not a 200B-token commitment. Use identical data order and batch/schedule for the no-surgery and surgery arms.

Initial mixture hypothesis (to test, not a measured optimum):

- 75% Indic, temperature-balanced across Hindi, Bengali, Marathi, Tamil, Telugu, Kannada, and Gujarati so raw corpus volume does not determine exposure.
- 25% replay comprising English general, mathematics/STEM, and code. Keep general reasoning and technical documents in replay.
- Rewarm and redecay the learning rate; preserve the Base checkpoint and evaluate initial dips as well as final quality. Change only one major factor per arm.

Expand only after the pilot shows target-language gains without unacceptable English/STEM/code regression. Literature supports serious CPT budgets in the tens to hundreds of billions, but does not establish that this model needs 200B. Record actual unique post-tokenizer content tokens, not padded or duplicated counts.

Candidate-specific constraints:

- **A:** retain Q/K RMSNorm semantics and tied input/output storage. This is the only candidate with official coverage claims for the target languages, but per-language Base quality remains unmeasured.
- **B:** preserve fused QKV row ordering, separate Q/K/V logical scale groups where needed, hybrid 512-token/global attention, dual RoPE, GELU, and head-wise sigmoid gates. Do not assume Spark's post-trained reasoning behavior exists in Base.
- **C:** preserve the untied output head; do not tie it merely to reduce package size. Forty-two layers and two large vocabulary matrices create a material package/Compute penalty. Standard Llama support does not remove that penalty.

### E3 — SFT and capability retention

Use commercially usable, manifest-verified Indic alignment data plus English general instruction, verified mathematics, and executable/tested coding data. Freeze separate validation and test partitions and decontaminate all training sources against them. Do not train on GSM8K/Indic-GSM8K and then report those same items as evaluation evidence.

Translation outputs are read-only and enter only with an explicit downstream-use designation, source/completed-output manifests, and verified checksums. English thinking segments, contextual language lines, equations, code, IDs, special tokens, and document boundaries must remain byte-exact under the source schema. Suspected problems are flagged, not repaired here.

Evaluate instruction following separately from Base likelihood tasks. Compare against both the adapted CPT checkpoint and the appropriate post-trained reference without attributing one's results to the other.

## Four matched ternary arms

Use the same adapted BF16 checkpoint, calibration/evaluation partitions, exceptions, group size, and inference graph for all four arms.

### T0 — Direct conversion baseline

Implement TWN-style thresholding with threshold `0.7 * mean(abs(W))` and nonzero-mean scale, and BitNet-style absmean scaling with threshold `scale / 2`. Record per-row and group-128 reconstruction error, zero fraction, outliers, activation error, layer error propagation, and logit KL. Direct rounding is a failure baseline, not an expected production recipe.

### T1 — Calibration-assisted conversion

Include activation-aware scale search and a CAT-Q arm. CAT-Q is **post-training quantization**, not QAT. Its verified algorithm uses:

- Group-128 ternary weights.
- Learnable modulation of weight center/distribution and reconstruction scale/threshold.
- Softened ternarization, transitioning from differentiable mappings to hard ternarization.
- Sliding-layer output reconstruction against high-precision activations.
- The paper's default 512 C4 sequences of length 2048, 60 epochs, soft-stage ratio 0.8, and sharpness constant 30 as starting reference settings.

The official BitTern release currently provides learned parameters, inference/evaluation, and export code, while stating that training code will be released separately. Therefore the exact training pipeline is not yet reproducible from the release alone. Do not call the simple NumPy scale-search implementation “CAT-Q”; label it activation-aware calibration until the actual LM/ST/sliding-layer algorithm is implemented and checked.

Sources: [CAT-Q paper](https://arxiv.org/abs/2606.26650), [official BitTern project](https://github.com/IntelChina-AI/BitTern/tree/main/projects/cat-q). Released Qwen3-1.7B CAT-Q parameters are not parameters for `Qwen3-1.7B-Base` and do not establish seven-language quality.

### T2 — Quantization-aware training

Maintain BF16/FP32 shadow weights, fake-quantize selected matrices in the forward pass, and update with a straight-through estimator. Start with group-128 scales and full quantization strength. Retain the original optimizer only as a separate ablation; unavailable publisher optimizer state is not a blocker.

ParetoQ is a relevant QAT comparison: it reports that lower-bit recovery saturates later than 3/4-bit, uses learnable range/grid settings, and uses about 30B tokens in its ternary experiments. Its reported models and tasks are not evidence for this seven-language adaptation. Start with a short stability/recovery pilot and expand only against measured regression gates. Do not reproduce ParetoQ's common embedding/output exception without also testing the deployment-required ternary-embedding arm.

Source: [ParetoQ](https://arxiv.org/abs/2502.02631). The 16-to-1.58-bit study likewise supports full-precision initialization and finds no lasting benefit from gradual quantization or retained optimizer state in its own 1B setup; it does not prove those findings for these checkpoints ([paper](https://arxiv.org/abs/2502.11895)).

### T3 — QAT with teacher recovery

Match T2 and add KL distillation from the frozen adapted BF16 teacher's logits, optionally with intermediate-layer MSE. Keep ground-truth LM/SFT loss in the objective and record teacher/student temperature and loss weights. Compare against T2 to isolate the teacher contribution. A teacher-guided run must report both distillation loss and actual downstream regression; a lower distillation loss alone is not recovery.

## Promotion gates

A candidate advances only when all relevant evidence exists:

- Statistically reported target-language improvement over untouched Base, with no hidden per-language collapse.
- English, STEM, code, and general-reasoning regressions inside the predeclared experiment acceptance bounds.
- Reversible tokenizer/model artifacts and independent decode/mapping validation.
- Full-model four-arm quantization metrics, not selected-tensor errors alone.
- Actual serialized package size, separate resident/peak/KV measurements, and usable sustained prefill/decode on the target device.
- Commercial-use review covers model, code, tokenizer, and every dataset; “unknown” licenses are not approvals.

The 400 MB target uses actual package bytes. A 4 GB device target additionally includes Android/app/runtime overhead and realistic context. Neither is proved by theoretical weight size, a desktop benchmark, or a single successful batch.
