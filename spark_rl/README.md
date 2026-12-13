# Spark post-training implementation

Code specialist construction now requires the existing remote gVisor sandbox
through `CI1_CODE_SANDBOX_ENDPOINT`, `CI1_CODE_SANDBOX_TOKEN_FILE` (train role),
and `CI1_CODE_SANDBOX_CA_FILE`. It installs the specialist harness adapter;
patching `spark_cpt.rl_code.run_program` alone does not redirect this harness.
Expected outputs stay outside candidate containers. Sandbox health and native
positive/negative/adversarial qualification remain campaign admission steps.
Unavailable or inconsistent execution verdicts raise instead of becoming
negative model rewards. The legacy local helper is offline compatibility code,
not an admitted execution boundary.

Code RL excludes groups with no closed correct answer and groups that are all
correct. Penalty differences among entirely incorrect programs are not evidence
of outcome learning. Global `code_signal` counters distinguish these groups
from mixed correct/incorrect learning groups. All-wrong problems need verified
bootstrap or teacher repair; these counters do not implement that data pipeline.

This package is separate from the production pretraining architecture in
`production/README.md`. Its shared output projection preserves tied models and
supports an explicitly untied Spark checkpoint. It does not select a new dense
architecture or optimizer recipe.

## Preparation and admission

`python -m spark_rl.cli prepare-data --help` lists source inputs and benchmark
exclusions. Write each preparation into a new external directory. A failed
admission returns exit code 2. The receipt binds dataset bytes; domain admission
checks distinct prompts/families, development coverage, native Indic targets,
repository diversity and cross-domain development exclusions. Minimum counts
are hygiene thresholds, not evidence of model quality. An English prompt list
awaiting translation is not a native Indic dataset.

Consolidation receives training rows only. All seven specialist pools must stay
disjoint from all development prompts/families. Independent final evaluation
tasks must also be disjoint from training and development. Do not repeatedly
tune on the final set.

## Specialist training and recovery

`train-specialist` holds three independent model roles: trainable student,
pinned released-parent reference, and mutable BF16 rollout/feedback copy.
Updating rollout weights never updates the reference. Accuracy and thought
closure are separate measurements.

Fresh runs require an empty checkpoint directory. Exact `--resume` requires
v2 state with identical parent, warm-start bytes, recipe, tokenizer, template,
data receipt, source implementation and runtime. Model and optimizer precision,
data cursor and each rank's Python/NumPy/Torch RNG state are restored together.
For old checkpoints or changed data/code, explicitly use weights-only warm
start in a new directory; this is not exact recovery. Use the same original
`--weights` argument when resuming a run initialized from a warm start.

Checkpoint writes serialize under `CI1_CHECKPOINT_LOCK`, check temporary-file
space and atomically replace after fsync. Set a common lock on the shared
volume and set `CI1_CHECKPOINT_RESERVE_BYTES` to the provider's actual eviction
floor, plus `CI1_CHECKPOINT_BUFFER_BYTES`. The library default does not infer
the provider's eviction policy. Pruning preserves the best checkpoint.

## Distillation and teacher qualification

The shared sampler uses the actual output head in host, static decode, Triton
decode and flash prefill. There is one implementation rather than a separate
specialist copy of these kernels.

Full-vocabulary loss (`--top-k 0`) uses the vendored, attributed TRL generalized
JSD implementation. Reverse KL is the consolidation default. Positive top-K
selects an explicitly approximate, renormalized union. `--kl-cap` is only a
diagnostic threshold: it never clamps away the corrective gradient. The legacy
`trust_reverse_kl` name is an alias and does not implement a trust-region method.
Hidden-state alignment remains disabled by default for independently trained
specialists.

Consolidation requires independently qualified teachers for the five approved
buckets. Target response-token allocation is 20% each for math, code, science,
agent/customer service, and native Indic. Tool calling, multi-turn agents and
long-context agent tasks share the agent fifth. Scheduling corrects actual
trained-token deficits; a finite run can differ by the size of a batch. Saved
domain cursors and token totals prevent replaying half of each adjacent batch
and preserve scheduling on resume.

Run `eval-gate` against the pinned parent and each candidate on an independent
final task directory, then use `python -m spark_rl.teacher_admission --help` to
certify the exact candidate checkpoint bytes. Development checkpoint selection
does not certify a teacher. The admission receipt binds parent, candidate,
training/development/final data and evaluation reports.

The separate `spark_cpt.opd_teacher_filter` qualifies math, science and code
teacher samples by verifier correctness, EOS, thought closure and repetition
checks. An unmeasured prompt cannot inherit a cell's average success. Cached
samples are invalidated by changed teacher/prompt/verifier/budget contracts.
Code qualification requires the approved external sandbox. Unqualified agent
OPD samples are rejected; agent-episode/replay rows retain their separate
environment/replay contracts.

## Evaluation and release

Per-example responses, caps, modes, languages, prompt fingerprints and
checkpoint identity are written to immutable external evidence directories.
Reported accuracy does not credit unfinished code/agent/translation responses.
Safety regression checks and promotion decisions are separate. Promotion
requires strict accuracy improvement, sufficient distinct problem families,
paired evidence, closure/looping floors and no unacceptable domain/language/mode
regression. Correlated modes/translations count once per problem family.

CPU regression checks cover these contracts. They do not establish native
MI300X FP8/kernel parity, two-rank recovery behavior, throughput, independent
benchmark improvement or release quality. Measure those on authorized hardware
before changing a paid campaign. Never use H100 hardware.
