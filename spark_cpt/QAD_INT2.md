# Spark INT2 distillation implementation

This opt-in path targets the existing **28-layer, 2048-width, 65,536-token Spark**.
It does not change the separate 24-layer Terminus production model or optimizer.
No cloud provisioning or paid launch is performed by these tools. Run from the
repository root; keep configurations, receipts, data and outputs outside Git.

## Research decision

| Primary implementation/evidence | Decision |
| --- | --- |
| [Meta ParetoQ](https://github.com/facebookresearch/ParetoQ), [paper](https://arxiv.org/html/2502.02631v2) | Use its released four-level SEQ quantizer and weight/range backward functions. The paper finds substantially different adaptation behavior at two bits and below; a short conversion run is not evidence of full recovery. |
| [NVIDIA QAD](https://arxiv.org/abs/2601.20088) | Use the selected dense checkpoint as a frozen teacher with full-vocabulary KL. Its reported recovery concerns NVFP4; it does not establish equivalent recovery for our INT2 Spark. |
| [PyTorch TorchAO/PARQ](https://pytorch.org/blog/quantization-aware-training-in-torchao-ii/) | Established alternatives, but the documented accelerated paths and prototype results do not establish an end-to-end INT2 Spark path on MI300X. Do not assume CUDA kernels work on ROCm. |
| [QUASAR released code](https://github.com/vincentcounathe/quasar-qat) | Promising saliency-aware reconstruction challenger. Its reported INT2 results warrant comparison, but its quantizer, native packing and training cost must be qualified before replacing this admitted recipe. It is not included in this implementation. |
| [Low-bit on-policy distillation](https://arxiv.org/abs/2609.26708) | Supports a separate reasoning recovery stage: fixed-prefix QAD can leave long generation failures. Our optional implementation applies teacher KL on quantized-student prefixes; it does not reproduce the paper's combined verifier-reward algorithm or claim its benchmark gains. |

The upstream ParetoQ source is vendored **unchanged**, including its BSD license,
at `4cdfa0f1ae6936565d4043639530baaac7dc316a`. Its checksum is checked at adapter
installation. KL uses the repository's already-vendored Hugging Face TRL loss
with `beta=0`. Distributed reduction is PyTorch DDP, and exact checkpoints reuse
the existing OPD publisher. GGUF serialization/dequantization use upstream
llama.cpp, rather than a new container format or inference kernel.

## What the trained model represents

* Decoder QKV, output, fused gate/up and down projections have four codes.
  Each contiguous 256-weight input block has one learned range.
* The forward reconstruction uses the actual FP16 scale/minimum values written
  to standard `Q2_K`. All sixteen Q2_K subscale/minimum bytes are `0x11`.
  The quantizer's backward remains upstream SEQ through a forward-only adapter.
* **84 bytes per 256 weights = 2.625 effective decoder bits per weight**.
  Two-bit codes do not imply two effective bits for the whole model.
* Tied embeddings/output head, attention gates and normalization remain high
  precision. Their memory, GGUF metadata and KV cache must be counted separately.
* This constrained Q2_K grid is not a general learned 16-weight-subgroup Q2_K
  quantizer. The deployment compatibility tradeoff is explicit.
* Initial clipping picks the lowest block reconstruction MSE among five fixed
  fractions of absolute maximum, evaluated on the native FP16 grid. This cannot
  worsen that weight-MSE baseline; it does not prove better task accuracy.

Training keeps FP32 shadows and AdamW state and runs BF16 matrix operations.
There is **no packed-INT2 training-speed claim**. Dense FP8 forwards that would
bypass quantization are refused. Whole-vocabulary loss is computed in token
chunks with checkpointed recomputation, avoiding a full batch/context/vocabulary
logit allocation. `activation_checkpointing` is optional, not forced on 192-GB GPUs.

## External configuration and data preparation

Create a JSON draft outside the repository. Required fields:

| Field | Meaning |
| --- | --- |
| `init` | Local HF directory containing the selected dense checkpoint, configuration and tokenizer. Student and frozen teacher start from this same checkpoint. |
| `tokenizer`, `tokenizer_sha256` | Exact admitted tokenizer JSON and SHA-256. |
| `train`, `validation` | Separate objects, each with packed `receipts` and shard `root` paths. |
| `output` | New external run directory. |
| `deadline` | Absolute ISO time with explicit timezone, e.g. an approved IST deadline. |
| `source_to_bucket` | Explicit mapping of every source name to one of the five categories below. |

Categories are `math`, `code`, `science`, `agents_and_instructions`, and
`indic_retention`. The default is **20% of scored assistant targets per category**;
an explicit `bucket_shares` mapping may instead set positive shares summing to one
for all five categories. Admission allows two percentage points around those
requested shares. This is a catalog admission condition, not a guarantee
that every individual update has that mix. Every category needs all three modes,
and the catalog must include English. Indic retention requires hi, bn, ta,
te, kn, mr and gu, each in off/low/high modes. English is not native retention.

The CPU audit verifies payloads, tokenizer identity, assistant masks, exact
duplicate views, train/validation ID-or-family overlap, mode/language coverage,
and a nonempty upstream benchmark-exclusion identity. It cannot reconstruct
semantic decontamination or missing original family provenance from metadata.
An exclusion-list hash alone is not proof that every benchmark leak was removed.
The admission tool verifies existing packs. The separate CPU source preparation
and release tools below build packs without loading a model.

```sh
python -m spark_cpt.qad_data \
  --config /data/qad/draft.json \
  --output /data/qad/preparation
```

This writes immutable `data-admission.json`, `config.json` and `preparation.json`.
Training refuses a changed admitted catalog or source classification.

### CPU source selection, release and download

`qad_source_catalog` reconstructs old selected SFT family and response catalogs
from checksum-bound receipts. This establishes catalog overlap, not exactly
which examples a particular saved checkpoint consumed. `qad_exclusions` prepares
public benchmark exclusions; `qad_public_math` reads pinned publisher-verified
math references with an explicitly closed synchronous Parquet reader.

`qad_build5b` takes an external, hash-bound selection configuration. Whole
conversations are selected to exact scored-target budgets, packed into 32K rows,
decoded to check assistant masks, and uploaded with independent SHA verification.
It rejects incomplete tool observations and over-cap turns. Native retention
scores visible Indic answers; English reasoning remains unscored context. Replay
exposures preserve original view/family provenance and share a held-out split.
Code can admit a distinct response to a known problem only with the optional old
response exclusion catalog; new solutions must not be reported as new problems.
`qad_public_code` can fill a measured code shortfall from pinned
OpenCodeReasoning-2 R1 references with publisher pass rate exactly one, a
consistent critique verdict, and an exact match between final code and the
publisher-tested solution. Prompt indices refer only to pinned upstream training
splits. Missing descriptions retain their index position and are skipped; the
reader never executes downloaded programs. These checks do not prove correctness
beyond the publisher's test coverage. A verified resume reconstructs selection
state from immutable receipts and actual tokens before adding distinct responses.
Eligible simple exchanges may be rendered in stock thinking-off mode by removing
explicit thought while preserving the source final answer.

`qad_release` selects completed cells, verifies exact category budgets and mode
coverage, then registers only their receipts. Replaced or incomplete candidates
are excluded. If two-rank alignment needs one more row, `qad_alignment` moves a
whole document and verifies that its inputs and targets are unchanged. The
release manifest, `COMPLETE.json`, and finally `READY` bind the completed catalog.

For the requested first 5B slice, use explicit shares of `0.5` native retention
and `0.125` each for English math, code, science, and agents/instructions. This is
**5B scored targets**, not 5B total input slots: prompts, English thought in the
native slice, and padding add processing cost. The seven Indic languages have
equal target budgets up to integer rounding. English responses are not silently
looped to fill a shortfall. Publisher verification and structural filtering do
not establish factual correctness of every reasoning step or executable code.

Download a completed release outside the repository:

```sh
python -m spark_cpt.qad_materialize --dataset s3://BUCKET/RELEASE_PREFIX \
  --out /data/qad/first5b --metadata-only
python -m spark_cpt.qad_materialize --dataset s3://BUCKET/RELEASE_PREFIX \
  --out /data/qad/first5b
```

The metadata pass checks release identity, receipts and budgets. The full pass
hashes payloads before atomic replacement and reserves 440 GiB by default;
change that reserve only for the intended storage policy. Its generated
`materialization.json` supplies local train/validation paths, source mapping and
category shares for the ordinary admission step. A completed CPU dataset is
not native GPU qualification or permission to start training.

Defaults are conservative starting settings, not tuned claims: LR `1e-5`,
AdamW `(0.9, 0.95)`, zero weight decay, gradient clipping `1`, microbatch `1`,
global input slots `65536`, head chunk `128`, warmup `1M` scored targets,
budget `500M` scored targets with final `100M` cosine decay to 0.1 of peak.
Set the budget from available unique targets and measured time; **500M is not
a demonstrated overnight capacity or a promised sufficient recovery budget**.
The reader stops at one complete catalog pass and does not silently repeat it.

## Two-rank admission and continuation

Use an environment with PyTorch 2.8+ and its matching ROCm stack, NumPy,
safetensors, tokenizers, and the dependencies already required by Spark.
The default training attention uses the existing AITER implementation.
`portable=true` uses the existing portable attention route; qualify whichever
route will actually run. Keep CPU library upgrades out of a live trainer.

```sh
torchrun --standalone --nproc-per-node=2 -m spark_cpt.qad_train \
  --config /data/qad/preparation/config.json --qualify-only

torchrun --standalone --nproc-per-node=2 -m spark_cpt.qad_train \
  --config /data/qad/preparation/config.json --resume
```

Admission performs **two real updates in the final run directory**. It verifies
finite loss/gradients, synchronized parameters, trained Q2_K reconstruction,
quantized-weight English/Hindi decode plumbing, frozen teacher gradients, and
reloads the real model/ranges/optimizer/cursor/RNG checkpoint. The continuation
resumes those updates; it does not throw them away. Admission is a functional
gate, not a benchmark or throughput claim. A failed admission never produces
an affirmative proof for the main campaign.

The contract binds source, dense files, tokenizer, data, hyperparameters,
world size and runtime identity. A single controller owns the output lock.
Training reduces the actual assistant-token denominator across both ranks;
unequal rank masks receive the correct global normalization.

Checkpoints are synchronous and durable, with two rolling resume points and
an explicitly named best-balanced hard link. The existing **440-GiB reserve plus
4-GiB buffer** remains the default; transient space waits are bounded and
respect the deadline. The writer never deletes a previous checkpoint before
a new durable save. It does not remove unrelated files or lower the reserve.
Writes still require space for a new full model/optimizer state.

Create `output/STOP` or send SIGTERM for a boundary stop. The controller drains
before the absolute deadline. Logs include measured scored targets/second,
remaining-budget ETA, cumulative domain/mode/language targets, memory, gradient
norm and held-out teacher KL. Rates include in-process evaluation/checkpoint
time already elapsed; startup, later exports and benchmarks need their own time.

## Optional quantized on-policy reasoning recovery

Decide this in the draft before admission; changing it later changes the run
contract. `on_policy_every=0` is the default. A candidate setting is every fifth
update after update 20, using:

* `on_policy_every=5`, `on_policy_start_update=20`, `microbatch=1`;
* `on_policy_context=32768`;
* `on_policy_caps={"off":8192,"low":16384,"high":16384}`.

On selected updates, math/code prefixes generate from a materialized copy of
the **current quantized** student. The existing Spark sampler, not shadow
weights or dense teacher generations, supplies the continuation. Its entire
completion, including wrong or repetitive tokens, receives frozen-teacher KL.
Other domains retain their admitted corpus targets. Prompts are never silently
truncated to fit; CPU preparation checks prompt plus response-cap capacity.

This route consumes more time and changes actual domain-token shares. Inspect
the logged shares and measured throughput; do not assume a five-way catalog
alone enforces a five-way generated-token schedule. It currently uses the
existing sampler without device graphs/Triton decode kernels and requires
microbatch one. Qualify longer rollouts and memory natively before enabling it
for an unattended run. Its tests establish alignment and gradients, not optimized
MI300X generation performance. Verifier-reward RLVR is a separate phase.

## Native artifact without a second quantization pass

Use a clean llama.cpp checkout at b10829,
`5fdfa6282936576d2f352d4b97f397a109f207a6`, including its Python converter
dependencies. First create a BF16 metadata template with the **official converter**:

```sh
python -m spark_cpt.qad_native --init /data/selected-dense-hf \
  --llama-cpp /opt/llama.cpp --output /data/qad/native-template
```

It validates Spark geometry, local/global attention, RoPE, vocabulary and native
tensor shapes, and binds the template SHA, dense files and tokenizer in an
external receipt. Then export the selected exact QAD state in a fresh process:

```sh
python -m spark_cpt.qad_export \
  --checkpoint /data/qad/run/best-balanced-training-state.pt \
  --template /data/qad/native-template/template.gguf \
  --template-sha256 TEMPLATE_SHA_FROM_RECEIPT \
  --llama-cpp /opt/llama.cpp --output /data/qad/candidate
```

The exporter writes trained codes and FP16 deployment scales directly, splits
the fused gate/up tensors, and replaces every template tensor. It verifies every
tensor with the official independent GGUF decoder before atomic publication.
No round-to-nearest quantization of FP32 shadows occurs at export.

**Exact weight reconstruction is not whole-model arithmetic equivalence.**
BF16 training GEMMs and native GGML activation/matmul arithmetic can differ.
The exporter marks quality and target-device qualification false.

## Quality selection and evidence

Held-out KL selects recovery candidates, not a release winner. Compare the
selected dense teacher, quantized BF16 materialization, and actual Q2_K artifact
on the same held-out math, executable code, science, instruction/tool following,
English and all seven Indic tasks. Keep prompts, modes, sampling and caps equal.
Measure answer correctness, unsupported claims, repetitions, unfinished thinking,
cap-hit rates, latency and memory. Include long high-thinking tasks; a small
short-answer set cannot establish reasoning recovery. Use paired uncertainty
estimates before interpreting small score changes. Preserve the dense release
fallback until the actual artifact meets the approved quality margins.

Distillation can preserve a teacher's confident mistakes. It cannot by itself
establish factual grounding, difficult-code correctness, or agent sandbox success.
Use independently verified targets/rewards for those improvements.

Local validation commands:

```sh
OMP_NUM_THREADS=1 python -m pytest spark_cpt/test_qad_int2.py \
  spark_cpt/test_qad_data.py spark_cpt/test_qad_onpolicy.py \
  spark_cpt/test_qat.py spark_cpt/test_train_distill.py -q
torchrun --nnodes=1 --nproc-per-node=2 --master-addr=127.0.0.1 \
  --master-port=29539 -m spark_cpt.test_qad_int2
```

The distributed test is CPU/Gloo and compares real Spark weight/range gradients
against an unsplit reference with unequal assistant masks. GGUF CPU tests need
the official `gguf` package; a development environment used gguf 0.17.1.
Native admission, full-size ROCm throughput, native inference arithmetic,
end-task quality and target-device performance remain separate required evidence.


## Teacher-first termination repair

The dense checkpoint must be qualified before its logits supervise QAD. The
prepared controller now requires a checksum-bound `spark_teacher_repair_admission_v1`
receipt matching the selected teacher weights and tokenizer. It checks ordinary
unforced decoding and held-out retention; teacher KL is not a termination test.
The original dense checkpoint remains an immutable control. A changed teacher
requires a new native template, source receipt and campaign admission.

A code review found that the saved export defaults to greedy decoding. This can
amplify a learned loop, but changing temperature does not repair the weights.
Spark has distinct end-of-thought (ID 4) and end-of-answer (EOS ID 1) actions. A
repair must preserve the final-answer and EOS path as well as ending thought.
The current full-vocabulary QAD KL objective and default `on_policy_every=0`
do not explicitly teach recovery on a teacher's own repetitive prefixes.

The recommended first training candidate is a small, reference-regularized
teacher stopping-policy adaptation on its own prefixes. Use both continue and
verified stable-answer stop labels, and protect reasoning predictions elsewhere
with a frozen reference. Keep final-answer/EOS supervision and a multilingual,
code and instruction retention panel. Never count a number found only in hidden
reasoning, a manually inserted closing tag, or a capped response as successful
natural termination. Stable agreement alone is not proof of factual correctness.

Relevant primary research:

* [Wait, Wait, Wait...](https://arxiv.org/abs/2512.12895) studies learning errors,
  distillation and self-reinforcing repetition; temperature is a stopgap.
* [Settle](https://arxiv.org/abs/2609.38997) trains the native closing token with
  stop/continue boundary labels and reference KL, deploying merged weights.
  It is a recent preprint, not a measured Spark result. Its loss construction
  excludes boundary positions from reference KL. Adaptation to verified labels
  and the selected Spark runtime must be reviewed as our extension.
* [Concise self-training](https://aclanthology.org/2025.findings-acl.1289/),
  [released code](https://github.com/TergelMunkhbat/concise-reasoning), supplies
  a practical shorter-correct SFT control.
* [Weight-space programming](https://rikiyat.github.io/blog/weight-space-programming/)
  and [Halt Vector](https://arxiv.org/abs/2608.28859),
  [released code](https://github.com/dylanjayabahu/halt-vector), motivate a
  cheap weight-edit challenger. Layer numbers, directions and edit strengths
  from Qwen must not be copied into Spark without matched evidence.
* [ShorterBetter](https://arxiv.org/abs/2504.21370),
  [released code](https://github.com/JingyangYi/ShorterBetter), and
  [S-GRPO](https://arxiv.org/abs/2505.07686) are later RL candidates. Prefer
  correctness-preserving efficiency after obtaining useful natural completions.
  [DAPO](https://arxiv.org/abs/2503.14476) documents the reward noise from treating
  every length-truncated reasoning trace as wrong.

Implementation details matter: this checkpoint's HF attention uses fused
`q_k_v_proj` and `out_proj`, not the common Qwen `q_proj`/`v_proj` names. Its
export wrapper hardcodes eager attention. A generic PEFT recipe or a requested
flash-attention flag therefore does not establish efficient native training.
Use the admitted fast Spark attention path or independently validate an adapter.
No teacher repair weights or native GPU improvement have yet been measured.


The recovered 2026-12-04 Spark weight-edit evidence does not establish a repaired
teacher. The EOS-qualified capture had 11 fitting pairs and two validation
pairs. Its selected two-layer candidate looked good on 32 development problems,
but two completed 125-question MATH-500 shards still report 44% looping and
42% unfinished responses in aggregate. Other shards were incomplete. These
archives do not contain a matching unmodified full holdout baseline, so do not
claim a measured full-benchmark gain or regression from this comparison.
Do not promote that candidate solely on the development screen.


`teacher_stopping.py` now supplies the CPU-tested objective building block:
verified stable-prefix labels, native-token stop/continue BCE, frozen-reference
KL excluding decision boundaries, and optional verified answer/EOS CE. It does
not yet supply an integrated data-collection/training campaign or repaired
weights. Native Spark adapter/attention integration and held-out natural
termination qualification remain required before promotion.
