# Specialist RL data and reward handoff

This folder is an isolated replacement for the audited specialist data/reward path. Existing `spark_cpt` files are not edited. The runtime wrappers import and patch those modules in memory only.

No specialist training, GPU scoring, paid teacher generation, or cloud launch is part of this package. Raw corpora, generated candidates, evidence files, and local dependencies are excluded from Git.

## Teacher layout

- **1.7B Indic STEM:** math and science.
- **4B Indic Agent:** customer support and tools, trained separately from the stock English 4B.
- **1.7B Indic Language & Knowledge:** instructions, knowledge/reading, and translation.
- **Stock 4B:** all English routes.

The stock English teacher uses 44,224 original vocabulary rows. Every trained specialist, including the 4B Indic Agent, uses the full 65,536-row vocabulary. Specialist weights are mandatory and must be explicit; missing weights/routes/buckets are errors.

## What is repaired

- Science: terminal `A–J` answers, shuffled options, native answer prefixes, bold/parenthesized labels, raw teacher evidence, duplicate/nonunique choices, and malformed text rejection.
- Math: confirmed false/open/multi-part prompt quarantine without replacing `math_verify` equivalence.
- Indic no-thinking: same-split `off` variants with direct-answer caps.
- Translation: explicit target instruction, gold-language reward target, bidirectional deduplication, and non-translation source removal.
- IF: contradiction checks, supported-language checks, and validation through the actual IFEvalG registry rather than a small hardcoded subset.
- Knowledge: raw answer/passage alignment and Unicode `Nd` normalization in F1/abstention scoring.
- Tools/customer: recursive schema validation, narrow numeric-string normalization, unsupported-target rejection, retry checks, and deterministic action quotas with an explicit feasible total.
- OPD/runtime: strict teacher weights and bucket sets, full-vocabulary Indic-agent distillation, romanized-user metadata, stratified evaluation, and best-checkpoint export on final rollback.
- Native IF: the separate 6,320-row pool is merged only with full benchmark decontamination and deduplication.

## Readiness levels

**Candidate** means the repaired rows pass the structural audit: supported languages, valid golds, valid references, valid schemas, unique IDs, nonempty splits, and split-consistent variants. A structural audit by itself never authorizes training.

**Training-data ready** means a small prepared launch manifest binds the exact train/held-out hashes, row counts, tokenizer hash, structural audits, and difficulty-selection policy. The manifests use relative artifact names and support an explicit `--data-root` after relocation.

Tonight's policy is **`online_zero_variance`**. The trainer samples G rollouts per prompt, drops groups with no reward variance, and retires always-solved clean prompts. This is valid online GRPO difficulty handling; pre-scoring all 123,464 unique base problems eight times (987,712 generations) is not a correctness prerequisite. Optional offline filtering remains available through `finalize`.

**Release ready** is separate and remains false until post-training accuracy, EOS, and loop gates pass per domain/language/mode on sufficiently large external evaluations. Optimizer steps or a small relative SFT improvement do not establish production quality.

## File map

- `stem.py`: STEM evidence parsing and no-thinking variants.
- `language_data.py`: translation, IF, and knowledge repair/rewards.
- `agent_data.py`: recursive tool schemas and customer action mixtures.
- `packed.py`: raw science answer extraction through the current repo selectors.
- `science_evidence.py`: standalone packed-SFT science extraction for the read-only pod.
- `knowledge_evidence.py`: standalone IndicSQuAD alignment extraction.
- `rebuild.py`: candidate build, audit, preparation, and optional offline finalization CLI.
- `romanized.py`: romanized-user annotation and hash recomputation.
- `readiness.py`: portable, tokenizer-bound launch manifests and artifact verification.
- `teachers.py`: three Indic teacher recipes, censuses, and command-spec generation.
- `validate.py`: streaming structural audits.
- `routes.py`: revised teacher routes, exact OPD shares, and absolute release gates.
- `scoring.py`: corrected production scoring with a captured, nonrecursive Spark fallback.
- `training.py`: verified runtime integration, stratified evaluation, resume checks, and best-final safeguards.
- `checkpoint_io.py`: shared-volume write serialization, explicit free-space reserves, and retention after successful commit.
- `learning_metrics.py`: per-prompt outcome variation, all-wrong/mixed-success groups, and penalty-only learning diagnostics.
- `launch_train.py`, `launch_score.py`, `launch_opd.py`: launch wrappers.
- `tests/`: standard-library CPU regression tests plus alternate-environment runtime integration.

## Test

Run the complete suite, including the Torch runtime integration, with the existing alternate environment:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=specialist_rl/.deps \
"Alternate direction/.venv/bin/python" -m unittest discover -s specialist_rl/tests -v
```

The real rebuild additionally requires the isolated dependency directory. If it was removed by the disk-constrained cleanup, restore it before rebuilding:

```bash
"Alternate direction/.venv/bin/python" -m pip install --target specialist_rl/.deps 'pyarrow>=15,<27'
```

## Rebuild the real candidates

The evidence files used here are `inputs/science_answers.json` and `inputs/knowledge_alignment.json`. Science evidence must cover every science row that is to be retained; missing evidence is dropped, never replaced with the old corrupted label. Knowledge evidence must contain source answers and the corresponding passage.

```bash
"Alternate direction/.venv/bin/python" -m specialist_rl.rebuild repair \
  --input specialist_rl/inputs/rl_v4_clean \
  --native-if specialist_rl/inputs/rl_if_indic_v2 \
  --teacher-answers specialist_rl/inputs/science_answers.json \
  --aligned-answers specialist_rl/inputs/knowledge_alignment.json \
  --template specialist_rl/inputs/chat_template.jinja \
  --tokenizer specialist_rl/inputs/tokenizer.json \
  --bench-indic specialist_rl/inputs/bench_indic \
  --bench-text specialist_rl/inputs/bench_text \
  --output specialist_rl/outputs/candidate-v3 \
  --customer-quotas
```

The pipeline curates base rows first and adds `off` variants afterward. This avoids the old user-text deduplicator deleting every no-thinking variant as a duplicate of its thinking source.

For disk-constrained local rebuilds, `SPECIALIST_RL_FREE_COPIES=1` removes reproducible benchmark/native-IF copies and the isolated `.deps` directory after their contents are loaded into memory, then removes the curation temp directory. It never removes the cleaned source, evidence files, final candidates, or tokenizer/template. Restore those copies and reinstall `.deps` before running the full rebuild again.

## Audit an artifact

```bash
"Alternate direction/.venv/bin/python" -m specialist_rl.rebuild audit \
  --input specialist_rl/outputs/candidate-v3 \
  --tokenizer specialist_rl/inputs/tokenizer.json \
  --output specialist_rl/outputs/candidate-v3-audit.json
```

The audit prints structural failures and examples. It does not mark the data launch-ready.

## Add romanized-user metadata

```bash
"Alternate direction/.venv/bin/python" -m specialist_rl.romanized \
  --input specialist_rl/outputs/candidate-v3 \
  --tokenizer specialist_rl/inputs/tokenizer.json \
  --output specialist_rl/outputs/candidate-v3-romanized
```

Only user turns are checked. Tool definitions, system policies, English reasoning, and tool results do not falsely mark a row as romanized.

## Prepare the online training launch

This writes a small manifest, not another dataset copy. It re-audits the real rows and binds their tokenizer:

```bash
"Alternate direction/.venv/bin/python" -m specialist_rl.rebuild prepare \
  --input specialist_rl/outputs/candidate-v3-romanized \
  --tokenizer specialist_rl/inputs/tokenizer.json \
  --output specialist_rl/outputs/indic-teachers-launch.json

"Alternate direction/.venv/bin/python" -m specialist_rl.teachers plan \
  --launch-manifest specialist_rl/outputs/indic-teachers-launch.json \
  --data-root specialist_rl/outputs/candidate-v3-romanized \
  --output specialist_rl/outputs/indic-teachers-plan.json
```

On another host, transfer the candidate and manifest, then pass that host's `--data-root`. Hashes and row counts still have to match. `launch_train` additionally requires `--launch-manifest`; it rejects wrong tokenizers, stale artifacts, empty selected pools/modes, incompatible pack lengths, and unsafe resumes before model construction. Each run writes `launch-preflight.json` with the exact arguments, data-manifest hash, and selected bucket counts.

## Optional offline difficulty filtering

Offline filtering is an optimization alternative, not a prerequisite for online GRPO. Pass-rate JSONL records use `{id, passes, samples}` and cover every **train base ID**; held-out rows are never filtered. Off variants inherit their base problem's rate. Counts must be integers with `samples >= 1` and `0 <= passes <= samples`.

```bash
"Alternate direction/.venv/bin/python" -m specialist_rl.rebuild finalize \
  --input specialist_rl/outputs/candidate-v3-romanized \
  --tokenizer specialist_rl/inputs/tokenizer.json \
  --passrates /external/policy_passrates.jsonl \
  --teacher-passrates /external/teacher_passrates.jsonl \
  --output specialist_rl/outputs/launch-v3
```

Always-solved rows are removed. Every zero-pass row needs a valid teacher record: nonzero teacher reachability rescues it, while zero reachability removes it. Missing evidence, malformed rates, structural errors, or an empty final split stops finalization. Run `prepare` on the resulting offline-filtered candidate to bind its launch manifest.

## Teacher commands and launch wrappers

Generate a command spec without starting training. Use `indic_stem_1p7b`, `indic_language_1p7b`, or `indic_agent_4b`:

```bash
"Alternate direction/.venv/bin/python" -m specialist_rl.teachers command indic_stem_1p7b \
  --init /external/models/1p7b-init \
  --weights /external/checkpoints/final-32k.pt \
  --tokenizer /external/models/tokenizer.json \
  --launch-manifest /external/data/indic-teachers-launch.json \
  --data-root /external/data/candidate-v3-romanized \
  --run-output /external/runs/indic-stem \
  --spec-output /external/indic-stem-command.json
```

The two 1.7B teachers require the final 32k original PyTorch checkpoint. The agent requires the **separate full-vocabulary 4B transplant initialization and original `.pt` weights**, not the 1.7B checkpoint or stock 44,224-row teacher. Converted Hugging Face safetensors are not accepted by the RL `--weights` loader.

Only when the human launches the campaign, execute a verified spec:

```bash
"Alternate direction/.venv/bin/python" - /external/indic-stem-command.json <<'PY'
import json, sys
from specialist_rl.training import train
with open(sys.argv[1]) as handle:
    spec = json.load(handle)
raise SystemExit(train(spec["arguments"]))
PY
```

For the hardware gate, use a separate smoke output and append `--max-steps 1 --eval-per-pool 4 --eval-every 1 --checkpoint-every 1`. Then append `--resume --max-steps 2` for the second invocation. This verifies strict checkpoint loading, a real train step, evaluation, checkpoint writing, and resume before the full run. The full teacher specs use all eligible held-out rows (`eval_per_pool=0`) and evaluate/checkpoint every 50 steps. Resume preserves the complete semantic training configuration; only operational time/eval/checkpoint cadence settings may change.

`launch_score` retains the existing `rl_score` arguments and can score unfinalized candidates. `launch_opd` retains the existing OPD arguments and strict teacher/bucket validation; OPD is not part of tonight's specialist-launch verification.

All specialist checkpoint/model saves acquire a shared filesystem lock. The
default is `<output-parent>/.checkpoint.lock`; set `CI1_CHECKPOINT_LOCK` to the
same absolute path for every writer sharing a volume, including jobs in
different containers. `CI1_CHECKPOINT_RESERVE_BYTES` is the operator's required
free-space floor (default zero); `CI1_CHECKPOINT_BUFFER_BYTES` adds safety
headroom (default 8 GiB). The writer counts unique tensor storages and allows
2% plus 64 MiB for serialization overhead before admitting a temporary file.
Old resume checkpoints are pruned under the lock only after the new atomic
save succeeds. Insufficient space raises an error while retaining the previous
checkpoint. This protects participating writers; unrelated volume users still
require monitoring. Admission receipts live beside the lock in a JSONL file.

Each RL update adds `learning_signal` counters to pool metrics and appends
per-prompt counts to `<output>/learning-groups.jsonl`. These distinguish mixed
scorer-success groups, continuous outcome-score variation, all-wrong groups,
forced-only successes and penalty-only variation. Partial chrF/F1 differences
are outcome signal even when every sample falls below the binary correctness
threshold. Instruction counts inherit the instruction scorer's limitations;
these counters do not certify semantic relevance or reasoning truth. They do
not change sampling, rewards, gradients or checkpoint selection.

## Explicit overnight curriculum phase

`overnight_data` builds a separate, split-preserving candidate from the existing
aligned passage QA, STEM and translation rows. Its instruction pool combines
an exact source answer with plain/JSON/bullet/tag output requirements; missing
passage cases use an explicit native-language abstention answer. This replaces
the free-form instruction reward proxy in this phase, without claiming to
verify arbitrary open-ended instruction quality. Direct-answer replay uses
source references; short worked math replay additionally requires a matching
`math_verify` final answer, closed thinking, no repetition and no detected
standalone numeric contradictions. These screens do not verify every reasoning
step. Both variants and their original source problem retain their split.

`python -m specialist_rl.overnight --config /external/phase.json` verifies the
data, replay and source hashes before GPU construction. A new objective requires
an explicit phase fork, records its old preflight and initialization choice,
resets optimizer/best-selection history, and preserves the last resume point
until the next atomic save. Same-phase resumes retain the phase policy hash.
The existing architecture and optimizer implementation are reused.

The STEM curriculum begins with more low/off thinking, shorter source solutions
and previously mixed-success training examples, then increases hard/high-mode
coverage. Resampling permits at most one replacement pass within the original
aggregate generation-cap budget again. Mean-centered advantages avoid scaling
tiny reward differences to unit size. Every minibatch mixes in two reference
examples at a configured CE weight, providing a gradient on otherwise flat
RL batches. Instruction replay receives half the language replay slots. Pool
regression gates, finite-gradient checks and the existing bounded rollback
policy remain active. Per-step receipts distinguish sampled/selected/unique
prompts, completions, trained completions, replay examples and generated tokens.

One quarter of heldout problem families is reserved for once-only final
selected-versus-SFT evaluation, with the remaining examples used for monitoring.
The final fold does not control the curriculum or in-training checkpoint
selection. `overnight_supervisor` enforces an absolute deadline within 12 hours,
including a reserved final evaluation window. It supervises the training
process, not provider billing. Final selected weights are exposed through a
separate `model-overnight-final.pt` alias, preserving any previous regular
`model-final.pt` artifact. Configuration, generated datasets, receipts and model
artifacts remain outside Git. Starting this entry point requires campaign
authorization; preparing its artifacts does not authorize a paid launch.

The STEM arithmetic extension is built by `arithmetic_curriculum.py`: three
levels of native-language addition, multiplication and multiply-then-subtract
questions with exact integer golds and program-generated numeric worked steps.
Extra artifacts are hash-bound and structurally audited before being added to
training. Their initial sampling share is bounded and decreases with elapsed
time; they never enter the original-domain heldout selection set. The revised
heldout loader preserves quarantine exclusions and can keep legacy monitoring
families out of its final reserved fold. This supplies arithmetic foundations;
improvement on the original math problems must still be measured separately.

Recovery from a GPU fault must also constrain crash artifacts outside the
checkpoint writer. `recovery_entry.py` sets ROCr's
`HSA_DISABLE_COREDUMP_ON_EXCEPTION=1`, routes the dump pattern to `/dev/null`,
sets the inherited CPU core limit to zero, and optionally verifies that the
container root mount is read-only before importing GPU code. The cached ROCr
binary must actually support the selected variable. Working files/caches use
the project mount; temporary storage is separately bounded. A CPU-only helper
must request and limit `amd.com/gpu` to zero explicitly because cluster defaults
may otherwise allocate GPUs. Recovery may select BF16 training and a
`torch_graph` sampler profile: PyTorch graph replay with custom Triton decode
kernels disabled. `torch_no_graph` additionally disables graph replay but needs
its own throughput measurement. These are explicit new runtime contracts;
neither containment nor a successful update diagnoses or proves removal of
the original hardware/kernel fault.

Print the revised teacher configuration:

```bash
python3 -m specialist_rl.rebuild routes
```

## Evidence regeneration

`science_evidence.py` accepts `WANTED_URL` (a small JSON ID list), `GATE_GET_URL`, or `WANTED_JSON` and reads packed SFT read-only. `knowledge_evidence.py` accepts `WANTED_URL` and `LANG_NAME`, and reads raw IndicSQuAD records read-only. Their outputs are evidence maps consumed by `rebuild`; they are not model evaluations.

The current full source evidence contains 9,649 science answers and 19,819 IndicSQuAD alignments. The native IF input contains 6,320 train and 80 held-out rows.

## Current status

The real candidate contains **140,329 train rows and 1,751 held-out rows** (142,080 total), with zero structural errors. Its modes are **45,879 high / 37,917 low / 56,533 off**. Romanized annotation completed with zero detected `romanized_user` rows, leaving the prompt bytes unchanged. Whole-file and recorded row hashes were verified before preparation.

All **140 tests pass** with the alternate-environment discovery command above, including the Torch runtime integration. The runtime tests cover the former reward-recursion bug, repeated patch installation, preflight ordering, command forwarding, and base/off exclusion semantics. Relocation, wrong-tokenizer, stale-hash, malformed-rate, empty-selection, and unsafe-resume cases fail closed.

`outputs/indic-teachers-launch.json` is **training-data ready** under `online_zero_variance`; `release_ready` is false. Offline pass-rate filtering was not run, and no offline difficulty measurements are claimed. The verified teacher plan is `outputs/indic-teachers-plan.json`:

| Teacher | Train rows | Held-out rows | Maximum train prompt + cap |
|---|---:|---:|---:|
| Indic STEM 1.7B | 33,730 | 464 | 8,687 tokens |
| Indic Language & Knowledge 1.7B | 34,325 | 435 | 5,817 tokens |
| Indic Agent 4B | 4,371 | 151 | 6,132 tokens |

All three complete command shapes pass CPU preflight against the real artifacts. The remaining launch-time gates are to supply the verified original checkpoints/model directories and run the intended-GPU one-step/train/resume smoke test. Small per-language/mode evaluation cells remain diagnostic only; they cannot establish production release quality.

The customer/tool rows provide static next-action supervision and rewards. A deterministic executable backend, verified multiturn rollouts, and task-success training are not implemented in this handoff; the Indic Agent must not be described as having completed agentic RL.

No specialist training, additional GPU scoring, paid teacher generation, cloud launch, 32k interruption, or benchmark-instance modification was performed. The local disk is nearly full; do not create another full candidate unnecessarily. Restore the reproducible benchmark/native-IF copies and `.deps` before a full rebuild, not for `prepare`, `audit`, or teacher command generation.
