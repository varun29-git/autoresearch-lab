# Terminus 1.1

Auditable, CPU-tested research implementation for the **joint math + repository coding + general agent + Indic retention** campaign on the existing Spark-based ~1.57B / 32K parent.

**Current status:** core contracts, an optional upstream SWE-bench adapter, named-source converters, a resumable campaign driver and a native two-rank update path are implemented and tested with tiny synthetic artifacts. No real corpus, teacher generation, checkpoint, training run, upstream repository execution, or MI300X qualification has run. Native ROCm behavior, complete rollout orchestration, long-context performance, and model-quality gains remain unvalidated.

This package consumes explicitly supplied open artifacts and student experience only. It does not create a cloud VM, paid API call, external teacher, or training launch.

## Technique

> **Curated RFT bootstrap → selective near-on-policy RL → counterfactual rollout replay (CRR) for local credit → evidence-gated closure/length training → four-domain retention gates.**

The semantic distinctions are deliberate:

- **RFT/CE:** maximum likelihood on admitted trajectory actions; not counterfactual credit.
- **Preference repair:** offline contrast at a shared prefix; not automatically causal RL.
- **CRR:** realized terminal return minus an alternative return from the same certified pre-action state and continuation policy. The alternative is not trained as a “chosen” answer.
- **OPSD:** optional full-vocabulary forward-KL self-distillation pilot, not the existing shared-support reverse-KL OPD objective and not the core recipe.

See `../docs/TERMINUS_1_1_TECHNICAL_CONTRACT_20261207.md` for the mathematical and evidence contract, and `../docs/TERMINUS_1_1_IMPLEMENTATION_STATUS_20261207.md` for the exact reused-system inventory and remaining campaign gaps.

## Joint capability contract

| Domain | Initial assistant-target share |
|---|---:|
| Math and computation, including Indic-native math | 30% |
| Repository coding and recovery | 25% |
| General agent/tool episodes | 20% |
| Indic retention: native math, knowledge, reading, translation, instructions | 15% |
| English/general replay and closure | 10% |

Shares guide scheduling. The initial **joint RL objective** separately averages each domain/language/mode cell over its global assistant-target count, then applies declared cell weights. Task family remains an evaluation key, not a separate gradient objective. This is an experimental balance rule, not proof of unbiased optimization or balanced gradients.

Selection requires math, repository, agentic, Indic, and general evidence. Invalid or missing evidence blocks selection; it never becomes a healthy zero, a negative reward, or a support-loss claim. Each Indic language and off/low/high mode is independently required.

## Context and long-context extension

The Spark backbone is configured for **1,048,576 positions** in `terminus/spark.py`; 32K is the current conservative training/pack contract, not an architectural inference ceiling. The selected parent's documented SFT progression stopped at 32K, so useful 256K behavior is unproven. The dataset plan now includes an optional staged **32K → 64K → 128K → 256K** track with short-task replay and per-length/per-language acceptance gates. It does not authorize 256K-only training or claim 1M effective task behavior. See `../docs/TERMINUS_1_1_DATA_PLAN_20261207.md` §3 and the explicit hour/token allocations in `../docs/TERMINUS_1_1_CAMPAIGN_BUDGET_20261207.md`.

## Open data

- **Math:** `zwhe99/DeepMath-103K` (MIT), `BytedTsinghua-SIA/DAPO-Math-17k` (Apache-2.0), and selected verified `nvidia/OpenMathInstruct-2` examples (CC-BY-4.0).
- **Repository:** `R2E-Gym/R2E-Gym-Lite`, `SWE-bench/SWE-smith`, `SWE-bench/SWE-smith-trajectories` (MIT), with SWE-Gym as a small control. Actual task/image/source licenses and executable controls are checked independently at admission.
- **Agent:** existing deterministic customer worlds and independently verifiable terminal/Python tasks.
- **Optional only with supplied access/license evidence:** SERA, SWE-Lego, Scale-SWE.
- **Evaluation:** SWE-bench Verified and public math/agent suites stay out of training through explicit family/text/near-duplicate exclusions. Global contamination remains **unaudited**, not “decontaminated.”

Adapters read explicitly supplied pinned local JSONL files. They do not silently download datasets. There is no default external teacher.

## Modules

| File | Implemented role |
|---|---|
| `policy.py` | Strict recipe, cell semantics, scheduling, constrained selection, support sets. |
| `schemas.py` | Validated task/decision/trajectory/counterfactual/control records and JSON reconstruction. |
| `sources.py` | Explicit local source adapters and privileged-field-safe solver views. |
| `named_sources.py` | Named Updesh/Aya/BPCC/xLAM/Nemotron/Dolci/repository adapters with revalidation markers. |
| `repo_runtime.py` | Optional upstream SWE-bench execution adapter, patch/test-poisoning admission, strong verdicts and replay protocol. |
| `driver.py` | Resumable bounded RFT/RL phase state, domain-balanced fresh selection and durable-update ledgers. |
| `campaign_runtime.py` | Native multi-update Spark RFT path with injected fresh-rollout RL; still unqualified. |
| `repository_data.py` | Source-only patch controls, history-mining scans, native action/schema checks, turn-aligned retention, recovery masks, and repository diversity caps. |
| `admission.py` | Mandatory executable controls, contamination exclusions, task/trajectory receipts. |
| `objectives.py` | RLOO/centering, adaptive-length rewards, hardened clipped loss, forward-KL pilot helper. |
| `packing.py` | Exact next-token assistant masks, partial spans, logprob projection, cell-homogeneous packing. |
| `environments.py` | Tiny deterministic repository fixture, task-bound snapshots, independent replay certification. |
| `curation.py` | Reference-patch milestones and partial trajectory supervision without solver answer leakage. |
| `rollouts.py` | Exact EOS-terminated decision binding and genuinely different sampled alternative forks. |
| `rl_agent.py` | Exact-state GiGPO-compatible anchors and evidence-gated CRR construction. |
| `pipeline.py` | Whole-group invalidation, selective records, CRR replacement, and cost accounting. |
| `train_rft.py` | Native Spark RFT/replay update with global counts and summed two-rank gradients. |
| `train_rl.py` | Native Spark clipped update, global per-cell normalization, sampler correction, frozen parent KL. |
| `native.py` | One-time forward hooks, MI300X runtime check, exact model/optimizer/RNG persistence. |
| `episode_adapter.py` | Raw native episode conversion with certified pre-action states and action eligibility. |
| `closure.py` | Forced-closure frontier and measured early-closure construction. |
| `evaluation.py` | Missing-evidence-aware cells, paired support, Indic mode coverage, protected selection. |
| `campaign.py` | External-output preparation, immutable campaign identity, receipt validation, and preflight. |
| `tests/` | Tiny standard-library/torch synthetic regression and adversarial tests. |

## Explicit non-goals and current limits

- `repo_runtime.py` adapts the upstream SWE-bench harness when installed, but no real SWE/R2E Docker execution has run here. `LocalRepoEnvironment` remains a **test fixture**, not a production sandbox.
- The native entry points implement model/update mechanics and durable update-boundary checkpoints but have **not been run or qualified on MI300X**. Two-rank numerical parity, memory, sampler integration, exact resume, and wall-clock must be measured before use. A successful update does not print success without a durable model/optimizer/RNG artifact.
- `driver.py` and `campaign_runtime.py` implement bounded multi-update orchestration, but the complete seven-day scheduler, production rollout workers and real evaluation are not validated. Qualification never launches training.
- Current CRR helpers require exact alternative samples and complete independently measured continuations. They do not claim unique causal blame or unbiased better-branch CE.
- All generated corpora, trajectories, configs, receipts, reports, and checkpoints must stay outside Git.
- No H100 path is permitted. No native quality, throughput, or seven-day feasibility claim is made.

## CPU tests

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 -m unittest discover -s terminus_1_1/tests -t . -v
```

The tests cover partial masks, sampler-logprob requirements, whole-group masking, alternative-action identity, snapshot tampering/cross-task restore, CRR replacement, per-cell normalization, invalid-only evaluation, malformed native receipts, and draft-versus-qualified campaign behavior. They do not execute a model, external corpus, paid service, or native GPU.
