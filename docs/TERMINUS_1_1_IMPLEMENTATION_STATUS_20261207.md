# Terminus 1.1 implementation status and external systems

**Status:** Research substrate, not a campaign-ready or state-of-the-art-validated system.

**Bottom line:** the project reuses substantial existing code, but it has **not** yet integrated all of the best available training, repository-execution, evaluation, and long-context systems into one proven pipeline. The current `terminus_1_1/` package has synthetic CPU tests; it has not trained a checkpoint or passed native MI300X qualification. It should not be described as “the best thing” or as production-ready.

## 1. What is actually implemented

| Area | Current implementation | Evidence |
|---|---|---|
| Spark model construction | Existing Spark 28-layer hybrid local/global model, 65,536 tied vocabulary, BF16/FP8 options, custom attention and optimizer integration | Reused from `spark_cpt/train.py` and `terminus/spark.py`; no new native run |
| Native sampling | Existing Spark sampler with prompt-major IDs, temperature-adjusted logprobs, EOS flags, KV caching, optional graph/Triton decode | Reused from `spark_cpt/rollout.py`; native correctness still needs qualification |
| Assistant-only masks | Exact next-token targets, partial spans, sampled-logprob projection, forced-token masks, cell-homogeneous packing | `terminus_1_1/packing.py` and `agent_rl/protocol.py` semantics; synthetic tests |
| Native tool grammar | Existing strict XML tool-call parsing and Spark chat-template boundaries | `agent_rl/protocol.py`, `spark_cpt/sft_render.py`; grammar and argument tests |
| RFT/RFT++ updates | Spark CE update, replay coefficient, global token count, two-rank gradient reduction, finite-target checks | `train_rft.py`, `spark_cpt/rl_loss.py`; native path unrun |
| Selective RL | RLOO/centered groups, clipped surrogate, sampler/training correction, reference KL, global per-cell normalization | `pipeline.py`, `objectives.py`, `train_rl.py`; small-torch tests and direct Spark-loss parity |
| CRR | Certified pre-action snapshot, actual alternative sampled IDs/logprobs, realized-minus-alternative return | `schemas.py`, `rollouts.py`, `rl_agent.py`; no real repository continuation engine yet |
| Recovery | Recovery-start-only supervision and removal of privileged guidance | `repository_data.py`, `episode_adapter.py`; requires external real state evidence |
| Replay and checkpoints | One-time hidden-state hook, exact model/optimizer/rank-RNG persistence, atomic save and config binding | `native.py`, `spark_cpt/opd_checkpoint.py`, `spark_cpt/train.py`; CPU round-trip tests, no two-rank resume |
| Data admission | Source-only patch allowlists, history-mining scans, execution-certificate validation, native action/schema checks, retention/prefix and diversity gates | `repository_data.py`, `admission.py`; these validate supplied evidence, not execute repositories |
| Indic translation | Existing prose/code splitting and math/number/label/script/length checks | Reused approach from `spark_cpt/i5_translate.py` and `i5_shards.py`; no new translation run |
| Evaluation | Outcome taxonomy, whole-group invalidation, paired attempt manifests, support dynamics, per-language/mode evidence coverage | `evaluation.py`, `pipeline.py`; no real benchmark campaign |
| Budget/curriculum | Named source quotas, translation budgets, seven-day hour/token allocations, 32K→64K→128K→256K plan | Planning documents only, not a completed scheduler |
| Synthetic regression suite | 113 tests covering masks, objectives, replay, runtime admission, source adapters, phase ledgers and long-context receipts | All pass on CPU; does not establish model quality or native execution |

## 2. External systems and code actually reused

| System / implementation | How it is used today |
|---|---|
| **Spark-X2.6 / custom Spark trainer** | Parent model architecture, checkpoint mapping, optimizer, FP8/BF16 paths, attention layout and hidden-state extraction. This is the main base, not a rewrite. |
| **Spark native rollout engine** | Student sampling and exact sampled logprobs/EOS records. Avoids requiring vLLM/SGLang for this custom model. |
| **Spark RLVR / RL / OPD code** | Token-logprob computation, clipped surrogate semantics, reference-KL handling, distributed reduction, replay and exact-checkpoint utilities. |
| **Existing `agent_rl` worlds and gateway** | Deterministic multilingual customer/tool behavior, native grammar, environment state and executable agent tasks. |
| **Existing `agent_rl` sandbox/code runner** | Reference for isolated Python/code verification; not yet a full repository-agent runner. |
| **Existing Spark translation workers** | Prose-only translation splitting, math/number/label/script checks and shard resume design for Indic translation. |
| **SWE-bench / R2E-Gym / SWE-smith / SWE-Gym artifacts** | Task/trajectory schemas, F2P/P2P conventions, executable task provenance and evaluation methodology. Their raw `resolved` bits are not treated as final truth. |
| **OpenHands trajectories and conventions** | Real repository trajectory diversity, source patch structure, tool/observation history and recovery examples. No OpenHands runtime is integrated into this package yet. |
| **SWE-Lego / ReTerm techniques** | Per-turn invalid-action masking and recovery-start-only supervision. These are adapted techniques, not imported full trainers. |
| **SERA / Agent Data Protocol techniques** | Turn-aligned retention prefixes and trajectory-conversion invariants. Full converters/runtime are not integrated. |
| **CRR** | Local counterfactual-return-difference estimator, implemented against exact restored states. Not an imported full CRR training system. |
| **GiGPO / GRPO / DAPO / RLOO ideas** | Exact-state anchor grouping, complete-group baselines, token-level clipping and correction. No VERL/AgentRL orchestration runtime is integrated. |
| **DeepCompress / JET / LCPO ideas** | Correctness-conditioned length shaping and forced-closure measurement. The adaptive-length helper is implemented; the complete published training recipes are not. |
| **OPSD** | Optional full-vocabulary forward-KL helper only. The existing shared-support reverse-KL OPD objective is not mislabeled as OPSD. |
| **Indic Translate / IndicTrans2** | Open local translation engines for missing Indic cells, with structural and math/code validation. No paid translation teacher. |

## 3. Strong systems researched but not integrated

These should be adopted deliberately rather than reimplemented casually:

| System | Why it matters | Current gap |
|---|---|---|
| **OpenHands / mini-swe-agent execution loop** | Real repository tools, observations, patch extraction, sandbox lifecycle | `repo_runtime.py` now provides an optional upstream SWE-bench adapter and strict admission/evidence checks. Real Docker execution remains unavailable/unqualified locally; there is still no OpenHands episode runtime or exact container snapshot backend. |
| **SWE-bench current harness and test-poisoning defenses** | Official clean execution, test-state restoration, new-file poisoning controls | `repo_runtime.py` calls upstream `run_instance` when installed and enforces digest-pinned images, source-only patches, new-file collision rejection, autoload-file rejection and exact F2P/P2P statuses. `run_and_verify` additionally requires the upstream test-output status map. No real upstream run has been executed here. |
| **R2E-Gym executable environment** | Executable task instances and reproduction tests | No environment lifecycle or Docker adapter |
| **VERL / AgentRL / GiGPO implementations** | Mature distributed rollout/training orchestration and agent environment interfaces | Current code is a custom two-rank update path, not a complete RL system |
| **GSPO / sequence-level corrections** | Alternative long-trajectory off-policy variance control | Not selected or implemented; requires an admitted comparison |
| **LLaMA-Factory / Axolotl SFT pipelines** | Existing trajectory conversion, masking, curriculum and trainer integrations | Spark custom model prevents drop-in use; only techniques are adapted |
| **Full CRR / Search-Select implementation** | Mature counterfactual replay/search alternatives | Current package has record construction but not a complete rollout engine or matched control |
| **Full ReTerm trainer/data adapters** | Verified recovery dataset ingestion and recovery-index encoding | Recovery mask helper exists; no complete target-environment converter |
| **Current SWE-verifier / mutation / differential evaluation stacks** | False-pass and regression resistance | No production verifier integration |
| **Long-context extension kernels and scheduler** | Efficient 64K/128K/256K training and evaluation | Only staged data/time plan exists; current trainer still requires 32K |

## 4. Missing before a real campaign

1. **Production repository runtime:** sanitized fresh checkout, no future Git history, no network, exact snapshot/restore/fork, source-only patch application, clean-process scoring, immutable tests, full regression and negative controls.
2. **Complete campaign driver:** `driver.py` now implements resumable bounded RFT/RL phase state, domain-balanced fresh selection, zero-signal handling and durable-update requirements; `campaign_runtime.py` loads Spark once and performs multi-update native RFT. Fresh RL requires an injected rollout function; production rollout workers are not implemented. `named_sources.py` adds adapters for the major planned sources, but generic helpers still need production schema validation for every corpus. Remaining gaps are native execution, complete long-context rollout orchestration, and real evaluation.
3. **Dataset-specific converters:** native Spark records for `SWE-rebench`, `R2EGym-SFT`, `SWE-smith xml`, `SWE-Gym`, `Updesh`, `Aya`, `Sangraha`, `BPCC`, `xLAM`, `Nemotron-SFT-Agentic-v2/v4`, `Dolci`, `DeepMath`, `DAPO`, and `ReTerm`. Generic helpers are not a complete corpus build.
4. **Native MI300X acceptance:** actual two-rank forward/backward parity, sampler/logprob correctness, memory, throughput, exact resume, and checkpoint publication. CPU tests do not substitute.
5. **Long-context implementation:** `build_args` and prefix admission now support reviewed 64K/128K/256K configurations with a matching native receipt. Actual native kernels, rollout scheduling, memory/throughput measurements and staged runs remain unqualified; the default is still 32K.
6. **Real evaluation:** exact parent/candidate comparisons at all lengths and all Indic language/modes, new-family support, paired seeds, false-pass/false-negative audits, and native language fidelity.
7. **External-system adapters:** OpenHands/mini-swe-agent or R2E execution, current SWE-bench harness, and an appropriate distributed RL framework if it can support the custom Spark model without changing semantics.

## 5. Honest readiness statement

The useful work completed so far is **an auditable implementation substrate plus data and budget plans**. It avoids writing a new model architecture, sampler, optimizer, or RL theory from scratch. It reuses the existing Spark stack and several existing agent/translation utilities and adapts methods from strong open systems.

It is **not yet** the requested “directly use all the best existing systems, production-ready” implementation. The next engineering priority is to integrate the best **repository runtime and verifier**, then complete the **campaign driver and dataset adapters**, then qualify the whole path on MI300X. Only after those are working should the recipe be compared against strong baselines; “best” is an empirical result, not an architectural label.
