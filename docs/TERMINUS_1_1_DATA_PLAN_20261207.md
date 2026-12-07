# Terminus 1.1 dataset and translation plan

**Status:** Proposed data budget for review; no corpus, translation, or training run has started.

**Objective:** Improve math, repository repair, and general agent behavior on the Spark-based ~1.57B / 32K parent while retaining English and hi/bn/ta/te/kn/mr/gu across off/low/high thinking modes.

## 1. Bottom line

Use a **small, verified, cell-stratified dataset**, not all available rows.

- **SFT/RFT bootstrap:** target **5,800 admitted examples**, then pilot at **500 → 1,000 → 2,000 → 4,000** before scaling further.
- **Prompt-only RL bank:** about **1,400 admitted prompts**, disjoint from SFT where practical, with four rollouts per selected task/update. This is not 1,400 × 4 persistent training examples; zero-variance groups and invalid measurements do not create policy updates.
- **Evaluation:** approximately **2,000–3,000 measured attempts across task/language cells**, held out before data selection. This is an attempt budget, not a claim that thousands of independent task families exist. Public suites are regression diagnostics, not proof of uncontaminated new capability; the strongest new-family evidence needs privately held tasks.
- **Initial Indic quota:** at least **700 native-script math examples** and **1,050 general retention/tool examples** across the seven languages. Allocate per language first, then fill from existing native data or locally produced translations.
- **New external-teacher cost:** **$0**. Existing open artifacts, deterministic verifiers, the student/parent, and a locally run open translation model only. Translation is a preprocessing service, not a deployed teacher.

The quantities below are **starting hypotheses**, not evidence that a larger SFT set improves a 1.57B model. Scale only if held-out execution and retention improve without increased looping or loss of solution coverage.

## 2. Initial admitted SFT budget

| Bucket | Admitted examples | Purpose and sources |
|---|---:|---|
| English/math | 900 | DeepMath-103K, DAPO-Math-17K, independently verified OpenMathInstruct-2 subsets, selected verified student successes. About 60% high-effort, 25% low, 15% direct/off as an initial scheduling hypothesis. |
| Indic-native math | 700 | Exactly 100 per language: 50 high, 30 low, 20 off. Questions and final answers are native-script; reasoning may be native or deliberately mixed. Same gold semantics as the source. |
| Repository repair | 1,500 | Execution-verified R2E-Gym/R2EGym-SFT-Trajectories, SWE-Gym/OpenHands-SFT-Trajectories, selected SWE-smith trajectories, SWE-Gym-Verified where its upstream terms are cleared, and existing licensed student successes. One trajectory per issue and at most three per repository initially. |
| General agent/tool | 1,200 | Deterministic `agent_rl` worlds, verifiable terminal/Python tasks, selected xLAM/APIGen and Dolci Tool Use after local schema revalidation, and admitted multilingual tool workflows. Not all agent examples should be long-horizon. |
| Indic retention and agent | 1,050 | Exactly 150 per language: 50 reading/knowledge, 40 local instructions/generative responses, 30 translation, 30 native-script tool workflows. Use existing native data first. |
| English/general replay | 500 | Parent-consistent instruction following, reading, knowledge, tool behavior, and direct/low/high examples. Preserve existing grammar and language contracts. |
| **Total** | **5,800** | Counted only after license, contamination, context, parser, and execution/verifier admission. |

**Mode allocation:** do not force every source into high effort. Math and repository examples can remain high where the trace is useful; tool calls and native answers need direct and low-effort examples too. Keep actual target-token counts per domain/language/mode and rebalance draws using the reviewed cell scheduler.

**Repository trajectory mix:** initially 70–80% complete verified repairs, 10–20% turn-aligned prefixes with useful intermediate supervision, 5–10% recovery continuations, and 0–10% localization-only examples with restricted targets. Simplify the first pilot to complete repairs plus a small recovery set.

## 3. Prompt-only RL and recovery budget

| Prompt bank | Initial tasks | Rollout/evaluation policy |
|---|---:|---|
| Math, including native-script math | 500 | Four samples/task for selected groups; cap by measured 32K context and completion cost. Retain mixed-outcome groups, and measure pass@k/new/lost support. |
| Repository repair | 300 | Start only after the student produces valid actions and a production snapshot/clean verifier exists. Each candidate gets clean F2P/P2P and regression evidence; no reward from upstream `resolved` alone. |
| General agent/tool | 350 | Deterministic customer/tool and verifiable terminal/Python tasks. Include recovery after injected errors and native-script workflows. |
| Retention/general | 250 | Language fidelity, reading, translation, and instruction tasks with executable or independently scored outcomes where feasible. Do not use a learned judge as the main reward. |
| **Total** | **1,400** | Prompts, not precomputed answers. Generate experience from the student/parent. |

**Recovery:** target about **300–500 verified continuations** drawn from existing open artifacts or student/parent rollouts. Restore the exact failed pre-action state, remove privileged recovery instructions, and supervise only the recovery continuation. No newly commissioned external-teacher repair text.

**CRR:** initially fork at most two uncertain nonterminal decisions per selected trajectory. Each alternative needs actual sampled IDs/logprobs, the same restored pre-action state, the same continuation policy, and a valid terminal outcome. Its compute is charged separately from ordinary rollouts.

## 4. Indic sources, in priority order

### 4.1 Use existing licensed native/parallel artifacts first

| Asset | Role | Handling |
|---|---|---|
| Existing licensed Spark Indic/SFT/translation artifacts | Parent-compatible replay and native tool behavior | Inventory the exact artifact lineage, licenses, and held-out exclusions before reuse. Do not assume prior dataset membership proves present license or decontamination. |
| [CohereLabs/aya_dataset](https://huggingface.co/datasets/CohereLabs/aya_dataset), Apache-2.0 | Human/native instructions, reading, and generative responses | Prefer `original-annotations`; inspect per-language coverage and deduplicate against development/final sets. Re-annotations are lower priority and need provenance checks. |
| [AI4Bharat/sangraha](https://huggingface.co/datasets/ai4bharat/sangraha), CC-BY-4.0 | Native reading passages, knowledge context, language fidelity | Prefer `verified` over synthetic/unverified splits. Construct bounded QA/summarization tasks only when a deterministic answer/grounding check is available. Check upstream content terms per source subset. |
| [BPCC / BPCC-Human](https://github.com/AI4Bharat/IndicTrans2), per-artifact terms | Translation retention and parallel native/English examples | Pin the exact subset and license: newly added BPCC-H-Wiki/Daily are CC-BY-4.0; several mined/seed artifacts are CC0. Do not treat the Hugging Face mirror's blanket metadata as sufficient provenance. |
| Existing deterministic multilingual `agent_rl` worlds | Native tool calls, safe writes, recovery, state tracking | Translate user/customer prose only; tool names, schemas, arguments, observations, state transitions, and expected outcomes remain unchanged and executable. |

**Exclude Updesh from the core plan.** Its [dataset card](https://huggingface.co/datasets/microsoft/Updesh_beta) declares the Microsoft Research License and research-only intended use, not the permissive open-data contract assumed here. Use it only after a separate explicit review clears the intended use. Do not substitute it silently for Aya/BPCC.

### 4.2 Locally translate missing cells

Primary candidate: [`bodhan-ai/indic-translate`](https://huggingface.co/bodhan-ai/indic-translate), run locally with the existing `spark_cpt/i5_translate.py` validation approach. Its Indic Open Model License permits local inference subject to its conditions; record attribution and inspect the full model/base terms before use. Do not use a paid hosted API.

Fallback: [`ai4bharat/indictrans2-en-indic-1B`](https://huggingface.co/ai4bharat/indictrans2-en-indic-1B), MIT model license, with its own inference pipeline and a smaller translation smoke test. If neither model is suitable, retain English/mixed reasoning and use existing native parallel data rather than filling the quota with unreviewed machine translation.

### 4.3 Translation allocation by language

Each language gets **250 core native examples** before optional extra acquisition data:

| Per-language slice | Examples | Primary role |
|---|---:|---|
| Native math | 100 | 50 high, 30 low, 20 off; native question and final response, native or mixed reasoning. |
| Reading/knowledge | 50 | Native passage grounding, answer extraction, summarization, factual QA. |
| Local instructions/generative | 40 | Original/native or high-quality localized instructions and natural responses. |
| Translation | 30 | Both English→Indic and Indic→English, plus code-switched/native-script preservation where appropriate. |
| Tool workflows | 30 | Native user request, exact tool call, deterministic observation, native safe completion. |
| **Total per language** | **250** | **1,750 examples across seven languages.** |

Suggested initial **fill order**, measured per language/cell rather than globally:

1. Existing native human/open artifacts, up to about 40–50% of a cell.
2. Locally translated English source, about 30–50%, after full structural verification.
3. Student/parent verified native or mixed rollouts, about 10–30%.
4. Native Wikipedia/verified Sangraha-derived grounding tasks where exact answers can be checked.

Do not treat a translated example as native natural-language evidence merely because its script is correct. Track `native`, `human_edited`, `machine_translated`, `student_verified`, and `mixed_reasoning` provenance separately.

## 5. Exact translation protocol

### 5.1 Math

Translate the **question** and the **user-facing final response**; keep the authoritative gold answer unchanged and separately stored.

- Preserve every number, variable, unit, relation, option label, equation, set/tuple delimiter, and mathematical span. Normalize native-script digits before comparison.
- Run the same strict math verifier on the original and translated response. Reject on disagreement, missing final answer, ambiguity introduced by translation, or invalid units/domain/branch conventions.
- For low/high modes, allow either native reasoning or a measured mixed form: English/mixed reasoning followed by a native final response. Never force all Indic examples to reason in English.
- Generate student candidates independently on the translated question and keep only independently correct, closed, non-repetitive traces. Translation alone is not a proof that the translated solution is valid.
- Do not use Indic-GSM8K, Indic-MATH-500, AIME, or public evaluation translations as training inputs.

### 5.2 General instructions, reading, and translation

- Preserve constraints that survive translation: JSON structure, counts, required sections, requested output language, and citations/grounding. Drop English-only wordplay, spelling, capitalization, and grammar constraints.
- Prefer original annotations for style and naturalness. Machine translations must pass script/language checks, length sanity, structural checks, and spot review.
- For reading tasks, require answer evidence in the native passage. A fluent but unsupported answer is not accepted.
- Include both translation directions and document-level context where available. Do not reduce translation retention to sentence fragments only.

### 5.3 Repository and tool workflows

Translate **issue/user/customer prose only**. Keep byte-identical:

- source code, patches, file paths, identifiers, stack traces, commands, diffs, tests, expected outputs;
- tool names, schemas, JSON keys, argument values with programmatic meaning, and tool observations;
- parser/EOS/chat boundaries and environment state.

Validate the translated issue independently for specification fidelity. Then rerun the student/parent in the same sanitized environment and keep only trajectories with exact replay, source-only patches, F2P/P2P, regression, and no-history-mining evidence. Never translate the reference patch into the prompt or claim that a translated issue has been solved because the English source trajectory passed.

### 5.4 Quality and acceptance

- Start with **35 examples per language**: 10 math, 10 reading/instruction, 10 tool, 5 repository. Test round-trip structure, numerical equivalence, script fidelity, and execution.
- Review a stratified sample with fluent/native reviewers if available. An LLM judge alone is not a native-naturalness certificate.
- Fail closed on math/number/label mismatch, code/tool mutation, wrong output language, unsupported reading answer, context overflow, or execution mismatch.
- Store accepted and rejected translations, translator/revision hashes, source lineage, quality checks, and license receipts **outside Git**.

## 6. Evaluation and holdout budget

Freeze development and final sets before translating training data. Exclude exact families, repository/fork networks, near duplicates, and their known derivatives from all training channels.

| Track | Starting scale | Purpose |
|---|---:|---|
| Math development | 50–100 tasks per language plus 500–750 English | Accuracy, closure, length, pass@k, native fidelity, new/lost families. Use 4–16 samples depending on task difficulty. |
| Repository development | 96–128 tasks across repository-disjoint and same-repository-future strata | Clean apply, F2P/P2P, broader regression, localization, recovery, looping, patch size. 4 samples/task where affordable. |
| Agent/terminal development | 96–128 tasks plus all seven languages | Tool validity, state, recovery, safe writes, completion, native user-facing language. |
| Indic retention | 200–300 tasks per language across reading, knowledge, instructions, translation, math, tools, and all three modes | Per-language/mode noninferiority against the exact parent. Do not pool languages into one favorable average. |
| Final new-family math | 64 difficult families with up to 64 samples/model | “Not observed at baseline n,” reproducible candidate success, and pass@k coverage—not one lucky response. |
| Translation/dev checks | 35 per language initially; reserve native and translated strata | Translation quality, script fidelity, instruction preservation, and native final-response behavior. |

Evaluation-only resources such as Indic-GSM8K, Indic-MATH-500, IN22, SWE-bench Verified, MMLU/MMLU-Pro/Indic variants, and existing Spark diagnostic suites remain excluded from training and translation-source pools. Public contamination remains unaudited; primary claims need fresh held-out families and reproducible verification.

## 7. Data engineering order

1. **Inventory and license admission:** exact source revision, file hash, upstream license, trajectory/model provenance, and intended-use terms.
2. **Freeze splits:** repository/fork network, task family, time, native/translated derivatives, and final evaluation exclusions.
3. **English/core smoke set:** 500 examples with exact Spark rendering and assistant-only masks.
4. **Indic smoke translation:** 35 per language with automated structural checks and review; reject broken categories rather than filling them blindly.
5. **Admission at scale:** execution, replay, source-only patch, math verification, script/fidelity, 32K context, and contamination gates.
6. **Pilot 500 → 1K → 2K → 4K:** compare plain verified SFT against curated RFT at matched target tokens and wall-clock. Track every language and domain separately.
7. **Selective RL and CRR:** only after the SFT policy produces valid actions and the actual repository/agent verifier works. Compare against the best RFT checkpoint at equal total cost.
8. **Final evaluation:** untouched tasks, fixed decoding/scaffold, paired task/seed comparisons, and per-cell retention gates.

## 8. Practical data target for the first real pilot

A reasonable first campaign artifact is **500 total admitted examples**:

- **100 English/math examples**, with exact gold verification and native 32K rendering.
- **150 repository repair trajectories**, execution verified and source-only.
- **100 general agent/tool examples**, including deterministic recovery.
- **75 Indic retention examples**, distributed as evenly as available across the seven languages and reading/instruction/translation/tool categories.
- **75 English/general replay examples**, with exact parent grammar and off/low/high behavior.

Then use **350 additional Indic examples**—50 per language spanning math, reading, instructions, translation, and tools—as the first explicit per-language acquisition increment. Do not pool them into one multilingual score.

For the 500→1K scaling comparison, add **350–500 repository examples** emphasizing more repository diversity, not more copies of the same issue. Prepare **200 prompt-only math/agent tasks** for measured rollout generation; they are not verified answers in advance. Hold out **35 translation/quality probes per language**, separate from every training source and derivative.

Only expand toward the full 5,800 SFT and 1,400 RL prompt budget after the smoke set demonstrates exact rendering, reliable verifiers, acceptable native fidelity, and measured native throughput/cost. Do not schedule the seven-day training campaign from these raw counts alone.
