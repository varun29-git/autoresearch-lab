# Spark INT2 distillation implementation

This opt-in path targets the existing **28-layer, 2048-width, 65,536-token Spark**.
It does not change the separate 24-layer Terminus production model or optimizer.
No cloud provisioning or paid launch is performed by these tools. Run from the
repository root; keep configurations, receipts, data and outputs outside Git.

## Research decision

| Primary implementation/evidence | Decision |
| --- | --- |
| [G²PTQ](https://arxiv.org/abs/2609.31009), [MIT code](https://github.com/G2PTQ/G2PTQ) | Use fresh block gradients and output-group Fisher Hessians, exact trust-region gradient compensation, activation ordering and true-sequential QKV/output/gate-up/down stages on the exact Q2_K grid. The adaptation pins revision `4cae20597cb4bc66c8699adb67b7ff001514c932`; its license is in `_vendor/G2PTQ-LICENSE`. |
| [Qronos](https://arxiv.org/abs/2505.11695), [GPTAQ](https://arxiv.org/abs/2504.02692), [GPTQ](https://arxiv.org/abs/2210.17323) | Use the asymmetric teacher/current-input interpretation and damped Cholesky error diffusion. This corrects accumulated activation drift rather than minimizing weight MSE alone. |
| [Meta ParetoQ](https://github.com/facebookresearch/ParetoQ), [paper](https://arxiv.org/html/2502.02631v2) | Retain its released four-level SEQ weight/range backward for matched recovery. Two-bit adaptation is substantial; initialization alone is not evidence of recovery. |
| [NVIDIA QAD](https://arxiv.org/abs/2601.20088) | Use the selected dense checkpoint as a frozen teacher. Its NVFP4 evidence does not establish equivalent INT2 Spark recovery. |
| [QuIP#](https://arxiv.org/abs/2402.04396), [QTIP](https://arxiv.org/abs/2406.11235), [VPTQ](https://arxiv.org/abs/2409.17066), [AQLM](https://arxiv.org/abs/2401.06118) | Frontier vector/trellis representations and rotations are not drop-in Q2_K. Do not claim their quality or bitrate without a separate Spark graph/kernel qualification. |
| [PV-Tuning](https://arxiv.org/abs/2405.14852) | STE is not assumed globally optimal. Compare equal-budget recovery candidates rather than inferring the best result from initialization. |
| [Low-bit on-policy distillation](https://arxiv.org/abs/2609.26708) | Optional quantized-student-prefix recovery remains separate; the implementation does not reproduce the paper's verifier-reward algorithm. |

The upstream ParetoQ source remains unchanged at
`4cdfa0f1ae6936565d4043639530baaac7dc316a`, including its BSD license. The
current objective is generalized JSD with `beta=0.5`, using the vendored TRL
loss; fields named `teacher_kl` are retained for checkpoint compatibility but
must not be interpreted as pure KL. Distributed reduction is PyTorch DDP, and
exact checkpoints reuse the existing OPD publisher. GGUF
serialization/dequantization uses upstream llama.cpp.

For a linear layer, the initialization targets
\(\|XW-\widetilde XQ\|_F^2/2\), where \(X\) is the teacher input,
\(\widetilde X\) is the current partially quantized input, and \(Q\) lies on
the deployed grid. G²PTQ adds a trust-region-scaled exact gradient term to the
usual \(H^{-1}\) Cholesky compensation. Intermediate stages match teacher block
outputs by MSE; the last block uses full-vocabulary generalized JSD. Alpha is
selected on held-back training rows, never validation rows.

## What the trained model represents

* Decoder QKV, output, fused gate/up and down projections have four codes.
  Each contiguous 256-weight input block has one learned range.
* The forward reconstruction uses the actual FP16 scale/minimum values written
  to standard `Q2_K`. All sixteen Q2_K subscale/minimum bytes are `0x11`.
  The quantizer's backward remains upstream SEQ through a forward-only adapter.
* **84 bytes per 256 weights = 2.625 effective decoder bits per weight**.
  Two-bit codes do not imply two effective bits for the whole model.
* Tied embeddings/output head, attention gates and normalization remain high
  precision. A repaired teacher may instead carry an explicitly **untied** output
  head; both projections remain high precision and are never quantized. Their
  memory, GGUF metadata and KV cache must be counted separately. The original
  dense fallback remains available.
* This constrained Q2_K grid is not a general learned 16-weight-subgroup Q2_K
  quantizer. The deployment compatibility tradeoff is explicit.
* The `weight_mse` control retains the original five-fraction native-grid
  clipping and progressive reconstruction. G²PTQ uses a 31-point
  Hessian-diagonal-weighted range search and compensated rounding. Neither
  weight-MSE result proves better task accuracy.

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

## Standalone G²PTQ initialization

Add these fields to an admitted external configuration; the existing dense,
tokenizer, train/validation, data-admission and output fields remain required:

```json
{
  "ptq_output": "/data/qad/g2ptq-init",
  "init_method": "g2ptq",
  "calibration_rows": 16,
  "autotune_rows": 1,
  "channel_groups": 4,
  "alphas": [0.0, 0.5, 1.0, 2.0, 3.0],
  "true_sequential": true,
  "template": "/data/qad/native-template/template.gguf",
  "llama_cpp": "/opt/llama.cpp"
}
```

Build the native template first as described below. Then, on an existing
non-H100 GPU, invoke (this command performs model computation; it is not a CPU
admission check):

```sh
python -m spark_cpt.qad_ptq --config /data/qad/preparation/config.json
# After an interrupted run with an unchanged contract:
python -m spark_cpt.qad_ptq --config /data/qad/preparation/config.json --resume
```

The driver uses only training rows for calibration and disjoint held-back
training rows for alpha selection. It streams current-layer teacher/student
activations, refreshes statistics at each true-sequential stage, and saves
per-block states plus a source/data/model-bound contract. It emits `state.pt`
with FP32 shadows and native ranges, and optionally a direct GGUF candidate.
Set `init_method=weight_mse` and use a different `ptq_output` for the matched
original initializer. Never compare candidates with different calibration rows
or recovery budgets.

To initialize recovery from the selected result, add this exact binding to a
fresh QAD configuration (a resumed QAD run must retain the same binding):

```json
{
  "ptq_init": {
    "path": "/data/qad/g2ptq-init/state.pt",
    "sha256": "SHA256_OF_STATE_PT"
  }
}
```

Without `ptq_init`, QAD retains the original progressive weight-MSE behavior.
The handoff strictly checks the dense teacher, tokenizer, training-data and
source identities. It does not convert a PTQ state into a fake exact-training
checkpoint; QAD creates its own optimizer and checkpoint boundary.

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
No round-to-nearest quantization of FP32 shadows occurs at export. Standalone
PTQ uses the same `write_gguf` implementation when `template` is configured and
writes a PTQ-specific manifest rather than a QAD training receipt.

**Exact weight reconstruction is not whole-model arithmetic equivalence.**
BF16 training GEMMs and native GGML activation/matmul arithmetic can differ.
The exporter marks quality and target-device qualification false.

## Quality selection and evidence

Held-out generalized JSD selects recovery candidates, not a release winner.
First compare weight-MSE and G²PTQ initialization on identical rows, then run
equal-budget recovery pilots. Use the existing worst-group-relative-JSD then
mean-JSD selection rule with paired uncertainty; never select by training loss
or weight MSE. Compare the selected dense teacher, quantized BF16
materialization, and actual Q2_K artifact on the same held-out math, executable
code, science, instruction/tool following, English and all seven Indic tasks.
Keep prompts, modes, sampling and caps equal. Measure answer correctness,
unsupported claims, repetitions, unfinished thinking, cap-hit rates, latency,
memory and exact artifact bytes/bitrate. Include long high-thinking tasks; a
small short-answer set cannot establish reasoning recovery. Preserve the dense
release fallback until the actual artifact meets the approved quality margins.

Distillation can preserve a teacher's confident mistakes. It cannot by itself
establish factual grounding, difficult-code correctness, or agent sandbox success.
Use independently verified targets/rewards for those improvements.

Local validation commands:

```sh
OMP_NUM_THREADS=1 python -m pytest spark_cpt/test_qad_g2ptq.py \
  spark_cpt/test_qad_ptq.py spark_cpt/test_qad_int2.py spark_cpt/test_qad_untied.py \
  spark_cpt/test_qad_prepare.py spark_cpt/test_qad_data.py spark_cpt/test_qad_onpolicy.py \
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
The current full-vocabulary QAD generalized-JSD objective and default
`on_policy_every=0` do not explicitly teach recovery on a teacher's own
repetitive prefixes.

The 2026-12-06 repaired teacher passed its frozen repair/retention selection and
confirmation gates. Its untied output head is preserved by the Spark loader,
QAD objective, checkpoint inventory and GGUF `output.weight` mapping. Do not
silently re-tie it. A campaign bundle and audit are available with
`python -m spark_cpt.qad_prepare`; that preparation still does not replace the
required two-MI300X native admission or final quality measurements.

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
