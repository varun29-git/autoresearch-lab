# Terminus 1.1 dataset and Indic translation plan

**Status:** Capability-first source and quantity plan; no corpus, translation, or training run has started.

**Selection rule:** choose data for the behavior and quality required, not for convenient licensing or a permissive-sounding name. Record exact revisions and provenance for reproducibility, but do not substitute an easier dataset merely because its terms look simpler.

## 1. Required outcomes and total budget

The target is a Spark-based ~1.57B model that can:

1. solve difficult English and Indic math with correct, bounded closure and preserved pass@k coverage;
2. localize, reproduce, repair, test, and recover on real repository tasks;
3. select tools, supply valid arguments, use observations, recover from errors, and stop accurately;
4. retain natural Hindi, Bengali, Tamil, Telugu, Kannada, Marathi, Gujarati, and English across off/low/high modes.

Start with **5,800 admitted SFT examples**, not all available rows. Pilot **500 → 1,000 → 2,000 → 4,000** before using the full pool. Start with **1,400 prompt-only RL tasks**, sampled from the student/parent rather than relabeled as verified answers. Counts below are quotas after parser, verifier, execution, context, and contamination checks.

New teacher-generation cost is **$0**. Existing teacher-written trajectories are **offline SFT/imitation**, not student RFT. Student RFT and RL use only fresh student/parent experience.

**Context:** `terminus/spark.py` configures **1,048,576 positions**, so 32K is not an architectural ceiling. However, the selected parent's documented SFT progression stopped at 32K. Treat 32K as the initial low-risk training stage, not a permanent inference cap. Establish 64K/128K/256K behavior through the mixed-length extension plan below before claiming or scheduling it.

## 2. Exact SFT sources and quotas

### 2.1 Math: 1,600 examples

| Count | Exact source and subset | What it teaches / selection rule |
|---:|---|---|
| 600 | [`zwhe99/DeepMath-103K`](https://huggingface.co/datasets/zwhe99/DeepMath-103K): `question`, `final_answer`, `difficulty`, `topic`, `r1_solution_1/2/3` | Difficult algebra, calculus, number theory, geometry, probability, and discrete math. Use about 300 high, 180 low, 120 off. Select a verified correct, compact solution for the student; do not automatically choose the shortest or longest. Difficulty 4.5–8.5 for initial learnability, with a smaller harder slice. |
| 150 | [`nvidia/OpenMathInstruct-2`](https://huggingface.co/datasets/nvidia/OpenMathInstruct-2): `train_1M`, fields `problem`, `generated_solution`, `expected_answer`, `problem_source` | Supplementary arithmetic/word-problem coverage and clear low-effort responses. Independently verify `expected_answer` and the solution's final response; majority-voted augmented answers are not correctness proofs. Exclude benchmark-derived overlaps and long unsupported reasoning. |
| 50 | Existing verified Spark math trajectories from the selected parent/student lineage | Preserve current closure, language, and thinking behavior. Keep only independently correct, closed, non-repetitive examples. These are the primary RFT rows. |
| 700 | **Updesh Indic math:** [`microsoft/Updesh_beta`](https://huggingface.co/datasets/microsoft/Updesh_beta), `math/{lang}` for `hin_Deva`, `ben_Beng`, `tam_Taml`, `tel_Telu`, `kan_Knda`, `mar_Deva`, `guj_Gujr`; add selected translations of `DeepMath-103K` and `DAPO-Math-17k` for difficult or missing cells | Exactly 100 per language: 50 high, 30 low, 20 off. Native question and final response; native or measured mixed reasoning. Keep the source gold separately and independently verify it. |
| 100 | **Updesh reasoning:** `analytical_reasoning/{lang}` and `fermi/{lang}`, same seven language splits | Estimation, inference, and non-formulaic reasoning that supplements formal math. Spread roughly evenly across the languages. |
| **1,600** | **Math total** | **900 English + 700 Indic math; the final 100 Updesh reasoning examples count within the English/math bucket.** |

### 2.2 Repository repair: 1,500 trajectories

| Count | Exact source and subset | What it teaches / selection rule |
|---:|---|---|
| 500 | [`nebius/SWE-rebench-openhands-trajectories`](https://huggingface.co/datasets/nebius/SWE-rebench-openhands-trajectories): `trajectory`, `model_patch`, `resolved`, `gen_tests_correct`, `pred_passes_gen_test`; corresponding [`nebius/SWE-rebench`](https://huggingface.co/datasets/nebius/SWE-rebench) environments | Real-world repository and issue diversity, long investigation, testing, and recovery. Prefer `resolved=1`, a useful source-only patch, and complete compact trajectories. Do not reuse its upstream resolution bit without fresh verification. Cap at three trajectories per repository initially. |
| 400 | [`R2E-Gym/R2EGym-SFT-Trajectories`](https://huggingface.co/datasets/R2E-Gym/R2EGym-SFT-Trajectories), backed by [`R2E-Gym/R2E-Gym-Lite`](https://huggingface.co/datasets/R2E-Gym/R2E-Gym-Lite) and its non-overlapping executable subset | Compact reproduction, localization, source edits, and test behavior. Convert exact thoughts/actions to the native Spark grammar; do not supervise observations or blindly reuse its final patch/reward. |
| 300 | [`SWE-bench/SWE-smith-trajectories`](https://huggingface.co/datasets/SWE-bench/SWE-smith-trajectories): **`xml` split**, fields `messages`, `instance_id`, `resolved`, `model`, `traj_id`, `patch`; tasks from [`SWE-bench/SWE-smith`](https://huggingface.co/datasets/SWE-bench/SWE-smith) | Text/XML tool-call behavior most similar to the native protocol. Select `resolved=true`, cap per issue, reject test edits, future-fix mining, and unjustified issue hints. Use `tool`/`ticks` only as grammar-conversion ablations, not mixed-protocol defaults. |
| 200 | [`SWE-Gym/OpenHands-SFT-Trajectories`](https://huggingface.co/datasets/SWE-Gym/OpenHands-SFT-Trajectories), `train.success.oss`; underlying [`SWE-Gym/SWE-Gym`](https://huggingface.co/datasets/SWE-Gym/SWE-Gym) tasks | Small real-repository repair set with explicit source/test behavior. Revalidate all patches and sanitize the known future-Git-history shortcut. |
| 100 | [`SWE-Gym/OpenHands-Sampled-Trajectories`](https://huggingface.co/datasets/SWE-Gym/OpenHands-Sampled-Trajectories): select `resolved=true` with complete `messages`, `tools`, `test_result`, and a valid `git_patch`; or [`Arist12/SWE-Gym-Verified`](https://huggingface.co/datasets/Arist12/SWE-Gym-Verified) tasks with student-generated successful trajectories | Recovery and difficult-case diversity. Require exact pre-error state, no privileged recovery hints, and independently passing recovery. Do not use failed prefixes as positive targets. |
| **1,500** | **Repository total** | Approximately 1,100–1,200 complete verified repairs, 150–250 high-retention prefixes, 75–150 recovery continuations, and 0–150 localization-only examples with restricted targets. |

**Indic repository tasks:** use **200 of the 1,500** slots for translated issue/user prose from `nebius/SWE-rebench`, `R2E-Gym-Lite`, and `SWE-smith`. Allocate roughly 30 per language with the remainder for balanced difficulty. Code, paths, patches, commands, tool calls, tests, and observations stay unchanged. A translated task is admitted only after the student/parent actually solves it in the sanitized environment; the English trajectory does not transfer its success label.

### 2.3 General agent and tool use: 1,150 examples

| Count | Exact source and subset | What it teaches / selection rule |
|---:|---|---|
| 300 | Existing deterministic **`agent_rl` customer/tool worlds** and oracle trajectories in this repository | Exact tool grammar, state tracking, safe writes, customer replies, and completion. Generate multilingual customer/user text while leaving tools, state, observations, and expected outcomes unchanged. |
| 200 | [`Salesforce/xlam-function-calling-60k`](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k): `query`, `tools`, `answers` | Atomic tool selection and valid arguments, including parallel calls. Re-run local function/schema validation; upstream format checks are insufficient. Convert only after proving native round-trip behavior. |
| 200 | [`nvidia/Nemotron-SFT-Agentic-v2`](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Agentic-v2): `data/interactive_agent.jsonl` for customer workflows and `data/tool_calling.jsonl` for multi-step calls | Customer-service state, policy following, and multi-step tool use. Prefer bounded complete traces with grounded final responses and no inconsistent tool usage. |
| 150 | [`nvidia/Nemotron-SFT-Agentic-v4`](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Agentic-v4): `tool_calling` for current tool trajectories and `knowledge_agent` for document-backed tool use | Longer tool planning and grounded knowledge use. Use where its behavior is better than v2, not just newer. Preserve exact tool-call/result links and production reasoning-mode semantics. |
| 150 | [`allenai/Dolci-Instruct-SFT-Tool-Use`](https://huggingface.co/datasets/allenai/Dolci-Instruct-SFT-Tool-Use): 227,579-row `train`, especially `olmo-toolu-sft-mix-T2-S2-f2-bfclv3-decontaminated` | Compact function calls and varied schemas. Use as a grammar-conversion and tool-selection control, with no claim that the native XML and source scaffolds are identical. |
| 100 | Verifiable terminal/Python tasks from the existing sandbox, plus selected recovery examples from [`twothsnd/ReTerm-10K`](https://huggingface.co/datasets/twothsnd/ReTerm-10K) after independent execution in the target environment | Recovery after an actual error, not free-form self-reflection. Loss only on the continuation after `recovery_start_index`; remove rollout-only guidance. |
| 50 | **Updesh agent-like reasoning:** [`microsoft/Updesh_beta`](https://huggingface.co/datasets/microsoft/Updesh_beta), `logical_reasoning/{lang}` and `multihop_reasoning/{lang}` | Native multi-step user reasoning that can be paired with exact deterministic tool workflows. These do not count as repository trajectories. |
| **1,150** | **Agent/tool total** | Approximately 1,000 complete workflows and 150 recovery/repair workflows; cover all seven languages in user-facing text. |

### 2.4 Indic retention: 1,050 examples

Exactly **150 per language** for `hin_Deva`, `ben_Beng`, `tam_Taml`, `tel_Telu`, `kan_Knda`, `mar_Deva`, and `guj_Gujr`.

| Per language | Exact source and subset | What it teaches |
|---:|---|---|
| 50 | [`microsoft/Updesh_beta`](https://huggingface.co/datasets/microsoft/Updesh_beta): **`rc/{lang}`** for reading comprehension, **`multihop_reasoning/{lang}`** for evidence synthesis, **`cultural_multihop_reasoning/{lang}`** for culturally grounded QA | Native passage grounding, knowledge, summarization, and culturally appropriate responses. Reject fluent answers unsupported by the passage. |
| 40 | [`microsoft/Updesh_beta`](https://huggingface.co/datasets/microsoft/Updesh_beta): **`dialog_gen/{lang}`**, **`creative_writing/{lang}`**, **`summarization/{lang}`**, **`logical_reasoning/{lang}`**, supplemented by [`CohereLabs/aya_dataset`](https://huggingface.co/datasets/CohereLabs/aya_dataset), `original-annotations` | Natural instructions, dialogue, local writing, and summarization. Updesh supplies the largest consistent per-language coverage; Aya supplies human/native variety where available. |
| 30 | [`microsoft/Updesh_beta`](https://huggingface.co/datasets/microsoft/Updesh_beta): **`translation_enxx/{lang}`** and **`translation_xxen/{lang}`**, plus selected [`ai4bharat/BPCC`](https://huggingface.co/datasets/ai4bharat/BPCC) Human/Wiki/Daily pairs | Both translation directions, preservation of entities/numbers/structure, and native output. Keep document context rather than using only fragments. |
| 30 | Native versions of the deterministic **`agent_rl` worlds**, selected `xlam-function-calling-60k`, and `Nemotron-SFT-Agentic-v2 interactive_agent` workflows | Native user request, unchanged exact tool arguments/observations, and native safe completion. Every workflow must remain executable. |
| **150** | **Per-language retention total** | **1,050 examples across seven languages.** |

Also use [`ai4bharat/sangraha`](https://huggingface.co/datasets/ai4bharat/sangraha), **Verified** native splits, as the passage source when additional reading/knowledge tasks are needed. Use it for grounded QA/summarization, not unlabeled language-modeling replay that crowds out instruction-following.

### 2.5 English/general replay: 500 examples

| Count | Exact source and subset | What it teaches |
|---:|---|---|
| 200 | [`nvidia/Nemotron-SFT-Instruction-Following-Chat-v2`](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Instruction-Following-Chat-v2): `data/reasoning_off.jsonl` and `data/reasoning_on.jsonl` | Direct and reasoned instruction following with preserved off/low/high contracts. Select constraints that remain verifiable after rendering. |
| 100 | [`allenai/Dolci-Instruct-SFT`](https://huggingface.co/datasets/allenai/Dolci-Instruct-SFT): `Dolci Tülu 3 Precise IF`, `Tulu 3 Persona MATH/GSM`, `OpenAssistant Guanaco`, and selected `SciRIFF` | Instruction constraints, general reasoning, knowledge, and concise responses. Do not import the entire 2.15M-row mixture. |
| 100 | [`nvidia/Nemotron-SFT-Science-v1`](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Science-v1): `data/RQA.jsonl` and selected `data/MCQ.jsonl` | General science/knowledge transfer and reading without turning the campaign math-only. |
| 100 | Parent-consistent Spark English replay from existing general, knowledge, and tool artifacts | Preserve established answers, tool grammar, translation behavior, and closure. |
| **500** | **General replay total** | **5,800 total SFT examples when combined with the preceding buckets.** |

## 3. Mixed-length extension: 32K → 64K → 128K → 256K

### Why not train at 256K immediately?

Architectural capacity is not learned task ability. Full-attention RoPE already supports long positions, but this parent's documented post-training used 4K/8K/16K/32K. A sudden 256K-heavy curriculum risks losing current instruction following, math closure, Indic fidelity, and short-tool behavior—not because 4K necessarily becomes impossible, but because the data/gradient distribution changes and the model may forget it. Long-context studies report both short-task degradation from inappropriate long-only training and benefits from high-quality short+long mixtures; neither result is a guarantee for this model.

**Short-task retention is a first-class constraint.** Evaluate the exact parent and every extension checkpoint at 1K, 4K, 8K, 16K, 32K, 64K, 128K, and 256K. A gain at 256K cannot buy a regression at 4K/32K or in any Indic language/mode.

### Additional long-context data

| Exact source | Target | Why it is useful |
|---|---:|---|
| `nebius/SWE-rebench-openhands-trajectories` | 100 complete-turn trajectories or prefixes at 32–64K, 100 at 64–128K, 50 at 128–256K | Naturally distributed repository investigation, observations, editing, and recovery. Preserve turn boundaries and actual evidence dependencies; do not pad short traces to look long. |
| `nvidia/Nemotron-SFT-Agentic-v2 interactive_agent` and `nvidia/Nemotron-SFT-Agentic-v4 tool_calling/knowledge_agent` | 100 at 32–64K, 100 at 64–128K, 50 at 128–256K | Multi-turn tool state, document-backed grounding, and long-horizon recovery. Keep observations in context but out of loss. |
| `ai4bharat/sangraha Verified` and selected `microsoft/Updesh_beta rc/multihop_reasoning/cultural_multihop_reasoning` | **350 total: 50 per language**, allocated across 32–128K; a small 256K probe only where the native text genuinely supports it | Long native documents, multi-hop evidence, summarization, and native final answers. Do not translate short passages into artificial long documents. |
| Existing Spark long-document/long-conversation replay | 100 at 32–64K and 100 at 64–128K | Preserve the parent's learned long-range and response-mode behavior. Inventory actual lengths rather than assuming all existing replay is short. |
| `DeepMath-103K` and `OpenMathInstruct-2` long solutions | 50 at 32–64K only | Math closure and evidence tracking at moderate lengths. Do not inflate these into 256K examples; long reasoning is not the primary use of the extension track. |

This is a **1,100-example long/mixed candidate pool**, with at most **750 selected for training**, not a replacement for the 5,800 short/mid-length core. Keep the initial extension mixture near **two-thirds ≤32K and one-third >32K**, then adjust from measured outcomes. If the one-week compute budget cannot cover these stages, stop after the successful stage rather than claiming 256K.

### Staged curriculum and acceptance

The authoritative time/token allocation is in `TERMINUS_1_1_CAMPAIGN_BUDGET_20261207.md`.

1. **Baseline:** measure parent at every length before changing data. Include short math, Indic reading, tool calls, repository localization, and truthful completion—not just perplexity or a needle test.
2. **32K qualification:** complete exact-mask, EOS, and native two-rank smoke checks on the current package.
3. **64K stage:** allocate 16.0M supervised tokens over up to 16 hours: 4M ≤32K replay, 4M 32–64K, and 8M 64K-context tasks/prefixes. Evaluate all lengths and retention cells.
4. **128K stage:** allocate 20.0M tokens over up to 14 hours: 4M ≤32K replay, 4M 32–64K, and 12M 64–128K. Compare against the best 64K checkpoint and the parent.
5. **256K stage:** allocate 16.0M tokens over up to 10 hours: 4M ≤32K replay, 3M 32–64K, 5M 64–128K, and 4M genuinely 128–256K tasks. Extend only after 128K passes short-task and Indic constraints.
6. **Consolidation:** finish with short/mid-length math, native instructions, and tool workflows. This is a safeguard, not proof of restoration; if short behavior remains below the parent, roll back to the best checkpoint.

### Long-context evaluation and memory

- **Task metrics:** distant-evidence QA, repository localization and downstream repair, multi-turn tool state, recovery after errors, native final-response fidelity, completion claims, looping, and pass@k.
- **Short metrics:** the full existing 1K/4K/8K/16K/32K math, repository, agent, English, and Indic suites.
- **Controls:** full long context versus deterministic evidence eviction/compact state versus retrieval under the same scaffold. A retrieval system with a smaller prompt is a different system and must not be reported as native 256K model capability.
- **Hardware:** measure actual MI300X KV memory, full-attention activations, prefill time, decode time, snapshot storage, sandbox time, and 32K/64K/128K/256K throughput before scheduling each stage. Two MI300X GPUs for seven days is not proof that 256K full-attention training is feasible.
- **No architectural inflation:** do not claim 1M effective behavior from the `max_seq_len` field alone, and do not silently change RoPE, global attention, or the parent architecture to force a longer context.

## 4. Prompt-only RL and recovery sources

These datasets provide **tasks**, not automatically verified responses.

| Count | Exact source | RL role |
|---:|---|---|
| 300 | `zwhe99/DeepMath-103K`, unused task families | Four fresh student samples per selected task; mixed-outcome groups and hard-family support. |
| 150 | [`BytedTsinghua-SIA/DAPO-Math-17k`](https://huggingface.co/datasets/BytedTsinghua-SIA/DAPO-Math-17k): `data/dapo-math-17k.parquet`, `prompt`, `solution`, `reward_model.ground_truth` | Exact-answer math RL with controlled lengths and a clean reward. Select a disjoint task subset; do not train on the gold solution as if it were a student trace. |
| 50 | `microsoft/Updesh_beta math/{lang}` plus locally translated `DeepMath-103K` questions | Native-script math RL across seven languages, with independent correctness and native final-response checks. |
| 250 | `nebius/SWE-rebench`, `R2E-Gym-Lite`, and `SWE-bench/SWE-smith`, held out from the SFT trajectories | Fresh repository rollouts, clean apply, F2P/P2P, regression, recovery, and CRR after exact snapshot/restore works. |
| 50 | `SWE-Gym/SWE-Gym` or `Arist12/SWE-Gym-Verified` tasks | Small executable repository control; sanitize future Git state. |
| 200 | Existing deterministic `agent_rl` worlds and verifiable terminal/Python tasks | Fresh multi-turn tool/agent rollouts and recovery forks. |
| 100 | `Salesforce/xlam-function-calling-60k`, `Nemotron-SFT-Agentic-v2 interactive_agent`, and `Dolci-Instruct-SFT-Tool-Use` prompts | Atomic and multi-step tool selection/argument evaluation in a local executable adapter. |
| 200 | `Updesh_beta rc`, `translation_enxx/xxen`, `dialog_gen`, and `multihop_reasoning` across seven languages | Native reading, translation, and instruction retention. Use executable/grounded checks where possible; a learned judge alone does not determine positive reward. |
| 100 | `nvidia/Nemotron-SFT-Instruction-Following-Chat-v2` and `Dolci-Instruct-SFT Precise IF` prompts | Verifiable instruction-following and general replay. |
| **1,400** | **Prompt-only RL total** | **500 math, 300 repository, 350 agent/tool, 250 retention/general.** |

Target **300–500 recovery continuations** from existing `ReTerm-10K`, `SWE-rebench-openhands-trajectories`, `SWE-Gym/OpenHands-Sampled-Trajectories`, and new student/parent failures. Restore the exact failed pre-action state and supervise only the independently verified recovery continuation. No newly commissioned external-teacher repairs.

## 4. Indic translation plan for unavailable cells

### 4.1 Fill order by named source

1. **`microsoft/Updesh_beta`** for native math, reading, dialogue, local generation, and translation across all seven languages.
2. **`CohereLabs/aya_dataset original-annotations`** for additional human/native instructions and natural style.
3. **`ai4bharat/sangraha Verified`** for native reading passages and knowledge grounding.
4. **`ai4bharat/BPCC Human/Wiki/Daily`** for parallel translation and reading/grounding tasks.
5. Locally translated **`DeepMath-103K`**, **`DAPO-Math-17k`**, **`OpenMathInstruct-2`**, **`nebius/SWE-rebench`**, **`R2E-Gym-Lite`**, **`SWE-smith`**, **`xlam-function-calling-60k`**, and **`Nemotron-SFT-Agentic-v2 interactive_agent`** only where their capability coverage is missing in the native sources.
6. Fresh student/parent rollouts on those native/translated tasks, retained only after independent verification.

### 4.2 Per-language 250-example core

Each of `hin_Deva`, `ben_Beng`, `tam_Taml`, `tel_Telu`, `kan_Knda`, `mar_Deva`, `guj_Gujr` receives:

| Per language | Exact sources |
|---:|---|
| 100 | `Updesh_beta math` and translated `DeepMath-103K`/`DAPO-Math-17k` difficult math: 50 high, 30 low, 20 off. |
| 50 | `Updesh_beta rc`, `multihop_reasoning`, `cultural_multihop_reasoning`, and `sangraha Verified` grounded reading. |
| 40 | `Updesh_beta dialog_gen`, `creative_writing`, `summarization`, `logical_reasoning`, plus `aya_dataset original-annotations`. |
| 30 | `Updesh_beta translation_enxx`, `translation_xxen`, and selected `BPCC Human/Wiki/Daily` pairs. |
| 30 | Native `agent_rl` workflows plus translated `xlam-function-calling-60k` and `Nemotron-SFT-Agentic-v2 interactive_agent`. |
| **250** | **1,750 Indic examples across seven languages.** |

Initial composition within a cell can be roughly **40% existing native**, **35% locally translated**, and **25% verified student/parent experience**, adjusted by measured quality. Track `Updesh`, `Aya`, `Sangraha`, `BPCC`, `machine_translated`, `native`, `human_edited`, `student_verified`, and `mixed_reasoning` provenance separately. Correct script alone does not prove natural native output.

### 4.3 Local translation engines and exact rules

Primary: [`bodhan-ai/indic-translate`](https://huggingface.co/bodhan-ai/indic-translate), locally run using the structural validation approach in `spark_cpt/i5_translate.py`. Fallback: [`ai4bharat/indictrans2-en-indic-1B`](https://huggingface.co/ai4bharat/indictrans2-en-indic-1B) with its inference pipeline. No paid hosted translation API.

- **Math:** translate questions and user-facing final responses, not the stored gold. Preserve numbers, units, equations, variables, relations, option labels, and delimiters; normalize native digits before comparison. Re-run strict math verification on the translated answer and independently sample the student on the translated question.
- **Indic reasoning:** retain either native reasoning or measured mixed reasoning with a native final response. Do not force English reasoning on every Updesh/DeepMath example.
- **Repository:** translate only issue/user prose from `nebius/SWE-rebench`, `R2E-Gym-Lite`, and `SWE-smith`. Preserve code, identifiers, paths, patches, commands, stack traces, tests, observations, tool arguments, and state byte-for-byte. Re-execute and verify in the sanitized environment.
- **Agent/tool:** translate user/customer prose from `agent_rl`, `xlam-function-calling-60k`, and `Nemotron-SFT-Agentic-v2 interactive_agent`; preserve tool names, JSON keys, arguments, observations, and expected state transitions.
- **General:** preserve JSON structure, section/count/language constraints, and reading evidence. Drop English-only wordplay, spelling, capitalization, and grammar constraints.
- **Quality:** start with 35 translated examples per language: 10 math, 10 reading/instruction, 10 tool, 5 repository. Reject on math mismatch, code/tool mutation, wrong language/script, unsupported reading answer, broken context, or execution mismatch. Use native/fluent review for a stratified sample where possible; an LLM judge alone is not a naturalness certificate.

## 5. Evaluation sources and exclusions

Keep these **out of every training, translation-source, and recipe-selection pool** except a separately declared development split:

- [`ai4bharat/indic-gsm8k`](https://huggingface.co/datasets/ai4bharat/indic-gsm8k)
- [`ai4bharat/indic-math-500`](https://huggingface.co/datasets/ai4bharat/indic-math-500)
- [`ai4bharat/indic-mmlu-pro`](https://huggingface.co/datasets/ai4bharat/indic-mmlu-pro)
- [`ai4bharat/MILU-1.5`](https://huggingface.co/datasets/ai4bharat/MILU-1.5)
- [`ai4bharat/IndicIFEval`](https://huggingface.co/datasets/ai4bharat/IndicIFEval)
- [`ai4bharat/IN22-Gen`](https://huggingface.co/datasets/ai4bharat/IN22-Gen) and `IN22-Conv`
- [`SWE-bench/SWE-bench_Verified`](https://huggingface.co/datasets/SWE-bench/SWE-bench_Verified)
- Public `MATH-500`, GSM8K test, HumanEval, MBPP, BFCL, and existing Spark diagnostic suites.

Use roughly **50–100 math tasks per language plus 500–750 English**, **96–128 repository tasks**, **96–128 agent/terminal tasks**, and **200–300 retention attempts per language across all modes**. A final new-family math bank needs 64 privately held difficult families with up to 64 samples/model. Public scores remain contamination-unbounded diagnostics.

## 6. First real pilot and scaling order

The first **500 admitted examples** are:

- 75 `DeepMath-103K` and 25 verified Spark math examples;
- 75 `nebius/SWE-rebench-openhands-trajectories`, 50 `R2EGym-SFT-Trajectories`, and 25 `SWE-smith-trajectories xml`;
- 50 deterministic `agent_rl`, 25 `xlam-function-calling-60k`, and 25 `Nemotron-SFT-Agentic-v2 interactive_agent` examples;
- 50 `Updesh_beta` and 25 `aya_dataset` native examples spread across the seven languages;
- 50 `Nemotron-SFT-Instruction-Following-Chat-v2` and 25 `Dolci-Instruct-SFT` replay examples.

Then add **350 Indic examples**: 50 per language spanning `Updesh math`, `rc`, `dialog_gen`, `translation_enxx/xxen`, and native `agent_rl` workflows.

For 500→1K scaling, add **350–500 repository examples** emphasizing repository diversity from `SWE-rebench-openhands-trajectories`, `R2EGym-SFT-Trajectories`, and `SWE-smith-trajectories`. Prepare **200 prompt-only math/agent tasks** from `DeepMath-103K`, `DAPO-Math-17k`, `agent_rl`, and `xlam-function-calling-60k` for fresh rollout generation. Hold out 35 translation/quality probes per language separately from all training derivatives.

Scale toward 5,800 SFT examples and 1,400 RL prompts only after exact rendering, reliable execution/math verification, acceptable native fidelity, and measured native throughput are demonstrated. More rows are not a substitute for better task coverage or stronger verification.
