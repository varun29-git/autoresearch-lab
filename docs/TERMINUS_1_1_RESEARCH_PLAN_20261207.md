# Terminus 1.1: research and seven-day post-training plan

**Date:** 2026-12-07  
**Status:** Research proposal, not an executed campaign and not a quality claim  
**Parent:** The launched Spark-based Terminus 1.5B/OPD/Antidoom lineage, not the separate 24-layer, 4096-token production pretraining recipe  
**Allocation:** 2 × MI300X for 168 hours (336 GPU-hours)  
**Teacher decision:** A substantially stronger external teacher is allowed for data generation and repair. It is not the deployed model.

## Executive decision

Do not spend the week on another broad OPD phase. Use **Verified-Decision Post-Training (VDPT)**:

1. **Inject new repository and mathematical ability** with privileged, execution-verified teacher trajectories. Use the reference patch, tests, and tool observations to curate the *process*, not merely retain any trajectory that eventually passes.
2. **Repair precise failure decisions** from the model's own prefixes. Reuse FTPO/Antidoom for single-token failures; use short-span action preference or supervised repair for tool calls, edits, and early termination. Require counterfactual evidence that the replacement improves the outcome.
3. **Learn from execution** with action-scoped RLVR on tasks at the model's capability frontier. Treat rejection-sampling fine-tuning (RFT) as a required cheaper baseline; do not assume GRPO is the better use of compute.
4. **Make context management part of the model and agent interface.** A 32K model cannot solve arbitrary repositories by appending an unbounded transcript. Train it to maintain a compact task state, search selectively, and reconstruct its workspace.
5. **Release a measured checkpoint and scaffold together.** Preserve multilingual, instruction-following, and existing tool behavior. No “exceptional” claim without fresh repository, mathematical, and agentic evaluation.

The unifying principle is:

> **Mine a real failure prefix, construct a verified better continuation from that prefix, and update the smallest decision span supported by the evidence.**

That is the useful generalization of FTPO. It is not a license to assign negative credit to every token in a failed trajectory.

**Scope control:** the core campaign is A–D below. Select **at most two optional pilots** after its baseline is working: the leading candidates are math OPSD/prefix-OPD and expert-assisted inference. Self-play, learned memory, IGPO, and other P1/P2 branches are substitutes for the main learning phase only when their admission measurements justify them; they are not all meant to be built in one week. Reuse released data and environments before implementing a new factory.

## What the current evidence says

The local repaired-OPD scoring artifact is diagnostic rather than a final release report. It records MATH-500 accuracy **0.592** with **0.216 unfinished**, **0.794 closed**, and 106 items within 512 tokens of the 32K cap (`repaired_opd_score/summary.json`). It also records English GSM8K accuracy **0.8378** with **0.0394 unfinished**. These results support two parallel goals: reduce remaining termination failures *and* add new mathematical capability. They do not establish repository-level coding or general agent performance.

Liquid AI's [Antidoom](https://www.liquid.ai/blog/antidoom) explicitly says that it teaches no new math or code; it unlocks answers already within the model's ability. The distinction matters for Terminus 1.1. Weight-space loop edits require the same caution: the recent [beyond-reach analysis](https://arxiv.org/abs/2611.38097) found that most of one reported gain was released existing ability, with thinking-off voting competitive. We should include decoding-only controls before crediting any repair with new reasoning.

## Ranked technique portfolio

| Priority | Technique | What it adds | Evidence and applicability here |
|---|---|---|---|
| **P0** | **Privileged process-guided trajectories (P2T-lite)** | New repo search, localization, diagnosis, edit, and validation behavior; shorter grounded trajectories | [P2T, 2026 preprint](https://arxiv.org/abs/2605.21996) uses the reference patch only during curation to construct a process graph, then samples blinded continuations. On 1.8K SWE-Gym instances it reports up to **+10.8 points Pass@1** and **~15% lower inference cost** over outcome-filtered SFT, on 14B/32B students. Full P2T used 8×H200 and ~226 GPU-hours for curation; we implement the cheap version, not reproduce the pipeline wholesale. |
| **P0** | **Soft-verified repository trajectory SFT (SERA/SVG)** | Low-cost repository specialization without requiring unit tests for every synthetic task | [SERA, ICML 2026](https://proceedings.mlr.press/v306/shen26o.html) generates two teacher rollouts: make a change, convert it to a synthetic PR, then reproduce it. It released 200K+ trajectories and reports SERA-8B **31.7±0.9% @32K** with SFT only; its main 32B run cost 960 H100-hours. Reuse selected data and the two-rollout consistency idea. Line-recall soft verification is not correctness, so audit it against executable tests and privileged patches. |
| **P0** | **Student-compatible mixed-length distillation and shortest-correct RFT** | Better learnability than blindly cloning verbose frontier reasoning | [Small Models Struggle to Learn from Strong Reasoners, Findings ACL 2025](https://aclanthology.org/2025.findings-acl.1301/) finds short/simple traces and mixed distillation better for small students. [Self-Training Elicits Concise Reasoning, Findings ACL 2025](https://aclanthology.org/2025.findings-acl.1289/) reports ~30% fewer output tokens at maintained average accuracy across 1B–7B models. Select for correctness and student-appropriate complexity, not teacher size alone. |
| **P0** | **Verified-prefix/action repair (FTPO generalized)** | Removes exact high-impact bad decisions with less collateral drift | [Antislop, ICLR 2026](https://arxiv.org/abs/2510.15061) and [Antidoom](https://www.liquid.ai/blog/antidoom) support tethered final-token preferences for loop starts. [Critical Tokens Matter, ICML 2025](https://proceedings.mlr.press/v267/lin25j.html) supports locating causal decision tokens with rollouts/contrastive estimation and token-weighted DPO. We use exact prefix preservation and verifier-checked action replacements; high entropy alone is not causal evidence. |
| **P0** | **Step-level error masking plus recovery supervision** | Learns from good parts of otherwise imperfect teacher trajectories without cloning malformed actions | [SWE-Lego, 2026 preprint](https://arxiv.org/abs/2601.01426) reports **+3.8 points** from refined SFT on 8B/32B, including error masking and curriculum; it also shows useful partial/localization trajectories. Preserve the full context, mask only the erroneous assistant span, and retain the later recovery. Do **not** mask intended failing reproduction tests. |
| **P0** | **Math RLVR with model-aware difficulty and adaptive length** | Better pass@1 at the current capability frontier without indiscriminate shortening | [DeepCompress, ICLR 2026](https://arxiv.org/abs/2510.27419) applies shorter-length preference to relatively easy problems and longer exploration to relatively hard ones, with length shaping only on correct responses. It reports +2.0/+2.7 average points over DeepMath-Zero at 3B/7B. [JET, ICLR 2026](https://arxiv.org/abs/2509.23392) constructs shortened on-policy prefixes and reports a 46.3% length reduction plus 4.6 points on OlympiadBench with a 1.5B student. Use JET-style prefix probes before choosing length rewards. |
| **P1** | **Execution-grounded asymmetric self-play** | Cheap new tasks and difficulty adaptation after teacher seeding | [Absolute Zero, NeurIPS 2025](https://arxiv.org/abs/2505.03335) jointly proposes and solves deduction/abduction/induction programs with an executor. [Self-play SWE-RL, ICML 2026](https://arxiv.org/abs/2512.18552) generates and repairs repository bugs, reporting +10.4/+7.8 points on Verified/Pro from a 32B CWM parent. [Self-Questioning Language Models](https://arxiv.org/abs/2508.03682) gives a small-model 3B example. Treat this as augmentation, not the main seven-day engine. |
| **P1** | **Structured tool rewards and tool-integrated math execution** | Learns tool names, argument names/values, execution recovery, and when computation helps | [ToolRL, NeurIPS 2025](https://arxiv.org/abs/2504.13958) decomposes reward into structured format, selected tool, parameter names and values, with 1.5B/3B/7B experiments. [ToRL](https://arxiv.org/abs/2503.23383) includes a 1.5B tool-integrated math result and shows the added sandbox cost directly. Score actual tool/state effects and final correctness; do not reward merely producing executable code or suppress tool use to save tokens. |
| **P1** | **Recovery forks and interaction curricula** | Learns to recover from its own actual failed states rather than imitate a clean trajectory | [ReTerm](https://arxiv.org/abs/2610.18484) forks multiple independent recoveries from the policy's failed environment states. [AgentGym-RL / ScalingInter](https://arxiv.org/abs/2509.08755) progressively expands interaction horizons. Start at short horizons, snapshot at first substantive failure, and spend ~10–20% of rollouts on a bounded recent-failure queue. This replaces expensive MCTS. |
| **P1** | **Markovian workspace reconstruction and memory updates** | More effective turns within 32K; less distraction and context collapse | [IterResearch, ICLR 2026](https://arxiv.org/abs/2511.07327) replaces a monotonically growing history with an evolving report plus the latest action/observation, reporting large long-horizon gains. [MemAgent, ICLR 2026](https://arxiv.org/abs/2507.02259) trains fixed-size memory overwrites with multi-conversation DAPO. [ACON, ICML 2026](https://arxiv.org/abs/2510.00615) optimizes observation/history compression using full-context-success versus compressed-context-failure pairs. Adapt the workspace to repositories; do not import web-agent scores as repo claims. |
| **P1** | **Action-scoped credit assignment and reward denoising** | Prevents one sparse terminal reward from corrupting every good action | [AgentCPM-Explore, 2026 preprint](https://arxiv.org/abs/2602.06485) specifically studies 4B agents: model merging, environment/format/extreme-trajectory filtering, and context refinement. [GiGPO, NeurIPS 2025](https://arxiv.org/abs/2505.10978) groups repeated states across trajectories and reports >12% ALFWorld and >9% WebShop gains over GRPO on Qwen2.5-1.5B/3B/7B without extra rollouts. Exact states are rarer in real repos, so use explicit state/action hashing only where meaningful. Existing `agent_rl/episodes.py` already retains exact per-decision prefixes, which is the right substrate. |
| **P1** | **Privileged self-distillation (OPSD) and prefix-limited OPD pilots** | Tests whether the model can teach its weaker self from a reference solution, and whether distilling early decisions suffices | [Self-Distilled Reasoner, ICML 2026](https://proceedings.mlr.press/v306/zhao26be.html) reports Qwen3-1.7B average Avg@12 **43.4** versus 35.8 matched SFT and 37.7 GRPO, using forward KL, 1,024-token rollouts, and 100 steps. [Prefix OPD, Findings ACL 2026](https://aclanthology.org/2026.findings-acl.1276/) reports 2×–40× lower training FLOPs. [The Many Faces of OPD](https://arxiv.org/abs/2605.11182) gives counterevidence for math, especially instance-specific privileged information, biased Top-K reverse KL, and teacher mismatch. Run only short reversible pilots with full-vocabulary/stabilized objectives, and never let them displace the RFT baseline. |
| **P1** | **Selective expert collaboration at inference (optional)** | Lets a small model recognize stuck states and buy only the missing decision | [SWE-Protégé](https://arxiv.org/abs/2602.22124) combines expert-augmented SFT and agentic RL, reporting 42.4% Pass@1 on Qwen2.5-Coder-7B with ~4 expert calls and ~11% of tokens. This is a separate expert-assisted deployment configuration, never evidence of standalone Terminus capability. Do not inject fake expert calls into old trajectories; train real stuck-state recognition and follow-through. |
| **P1** | **Test-time candidate search with execution/ranking** | More resolved issues without additional weight updates | [SWE-Lego](https://arxiv.org/abs/2601.01426) reports saturation of sequential scaling around 100–140 turns and generative-verifier gains with parallel candidates. [CodeMonkeys](https://arxiv.org/abs/2501.14723) and [SWE-Replay](https://arxiv.org/abs/2601.22129) support candidate search and reuse of useful trajectory states. First exploit free test execution and patch ranking; train a small verifier only if execution-free selection demonstrably adds value. |
| **P2** | **High-entropy-token RL masking and entropy-collapse controls** | Better exploration and fewer low-value gradients | [Beyond the 80/20 Rule, NeurIPS 2025](https://arxiv.org/abs/2506.01939) reports that updates to the top 20% high-entropy tokens can match or exceed full updates on larger Qwen models. [The Entropy Mechanism](https://arxiv.org/abs/2505.22617) proposes Clip-Cov/KL-Cov. Treat both as gated experiments on Terminus, not established 1.57B wins. Entropy is not causal importance and does not itself save rollout compute. |
| **P2** | **Offline procedural memory** | Reuses verified repo-specific workflows instead of relearning them in weights | [Memp, Findings ACL 2026](https://aclanthology.org/2026.findings-acl.866/) builds, retrieves, corrects, and deprecates step and script memories, including transfer from stronger to weaker models. Store concise repo maps, test commands, failure recipes, and validated investigation patterns outside the checkpoint. |
| **P2** | **Naturalistic bug generation (FeatAdd)** | Better synthetic repo tasks than trivial AST mutations | [BugPilot](https://arxiv.org/abs/2510.19898) has an agent implement a feature and retains accidental test breakages. It reports better data efficiency than intentional local bug injection, although its OpenReview page records an ICLR 2026 desk rejection; treat it as a useful preprint, not peer-reviewed evidence. |
| **P2** | **Prolonged RL and reference resets** | May continue capability expansion after initial RL plateaus | [ProRL, NeurIPS 2025](https://arxiv.org/abs/2505.24864) uses KL control, reference resetting, and diverse tasks. Its ~16,000 H100-hour scale is not reproducible here. Only continue if held-out pass@k and new solved task families are still improving. |
| **P2** | **Information-gain reward for verifiable search** | Gives a useful turn signal even when all final answers fail, without a learned PRM | [IGPO, ICLR 2026](https://arxiv.org/abs/2510.14967) scores the increase in teacher-forced probability of a known correct answer after an observation. Apply only to short-answer/local retrieval or to a reference-patch-conditioned repo objective with leakage controls; anneal beneath final task reward. It does not define correctness for open-ended repo work. |
| **P2** | **Environment-first terminal/task generation** | Creates many cheap, independently verifiable tool worlds | [Endless Terminals](https://arxiv.org/abs/2601.16443) builds 3,255 tasks with initial/final checks and shows large synthetic-dev gains but much smaller Terminal-Bench transfer. Use simple Python/filesystem/log/data tasks as auxiliary agent training, not as evidence of repository-level competence. |

### Deliberately not first-class recommendations

- **RHO-1/selective language modeling:** useful if we later perform continued code/math pretraining, but its reference-model token scoring is not the highest-leverage seven-day post-training step. [RHO-1](https://arxiv.org/abs/2404.07965) reported strong results over 15B tokens, a different regime.
- **LESS gradient-based data selection:** potentially useful for a smaller mixture, but its reported gains are not uniformly robust and a separate warmup/gradient datastore is overhead. [LESS](https://arxiv.org/abs/2402.04333); first exploit execution and per-prefix failure evidence.
- **A large learned process-reward model:** unnecessary until deterministic verifiers and privileged trajectory checks are exhausted. Small reward models can be confidently wrong; execution-free scores must not replace clean tests.
- **More vocabulary, attention, or optimizer changes:** out of scope. Terminus 1.1 preserves model, tokenizer, and serving arithmetic.
- **Majority-vote correctness for new math:** it reinforces shared misconceptions. Use exact answers, symbolic equivalence, or executable checks; self-consistency can select candidates, not establish truth.
- **Weight-space loop editing as a main capability method:** keep only as a gated alternative to FTPO/decoding, with the beyond-reach control.

## The proposed VDPT method

### A. Privileged repository trajectory factory

Use real, licensed, executable task instances with clean reference patches and tests. Candidate sources are SWE-Gym, SWE-Lego, SWE-rebench, R2E-Gym, and, after access/license verification, Scale-SWE. Do not assume every announced dataset is public or licensed: direct Hugging Face API checks for SWE-Lego and Scale-SWE returned 401 in this research session. Resolve access before scheduling them. [SWE-Lego](https://github.com/SWE-Lego/SWE-Lego), [Scale-SWE](https://github.com/AweAI-Team/ScaleSWE), and [SWE-smith](https://arxiv.org/abs/2504.21798) document their respective data pipelines.

For each task:

1. **Teacher-blind solving.** The external teacher sees the issue and sanitized pre-fix repository, not the reference patch, future commits, or hidden tests.
2. **Privileged process graph.** Separately derive file/symbol prerequisites, dynamic facts to establish, required reproduction, root-cause evidence, edit milestones, and validation milestones from the reference patch.
3. **Grounded trajectory selection.** Score whether each teacher action is justified by observations already present. Reject answer leakage, future-Git inspection, test edits, hidden-test discovery, and unobserved assertions about the reference fix.
4. **Counterfactual branch repair.** At an unproductive or erroneous decision, continue from the exact same repository state with a better action. Accept only a branch that improves an executable milestone or the final verified outcome.
5. **Select the shortest sufficiently grounded success.** Keep the full environment context, but supervise only valid assistant decisions. Preserve intended failed reproduction tests and meaningful recovery. Mask malformed actions, unjustified leaps, redundant repeated reads, and unproductive submissions.
6. **Add partial trajectories selectively.** A trajectory that never patches correctly can still teach reproduction or file/line localization, but only those milestones carry loss. Do not supervise an incorrect final patch as a solution.

This is a budget-conscious implementation of P2T plus SWE-Lego, not a claim to reproduce their numbers. Full per-step LLM judging is too expensive; use symbolic entity/observation checks, deterministic tool/test evidence, and teacher review only at ambiguous boundaries.

### B. Verified-prefix repair library

Build one common record format across math, repository, and tool tasks:

```text
task_family + exact_observation_prefix + exact_repo/environment_state
+ rejected_decision_span + candidate_decision_span
+ verifier_before/after + final_outcome + provenance + split
```

Repair classes:

- **Math closure:** force `</think>` at several existing trace prefixes, generate the answer, and retain the earliest correct closure. Do not append the gold answer and call that self-discovery.
- **Reasoning fork:** from a failing mathematical prefix, sample alternative next steps and roll out each branch. Mark a fork only when the branch materially changes verified success probability.
- **Repository action:** replace a repeated search, malformed edit, unsupported diagnosis, or premature finish with a branch that reaches a new required observation or passes a milestone.
- **Tool action:** replace an invalid schema, unsafe write, duplicate request, or false completion claim with a state-valid action; evaluate the complete resulting episode.
- **Memory update:** retain a memory only if downstream success is preserved when the older observation/history is removed.

Use FTPO only where the rejected/chosen object is genuinely one token and its logit-space reference tether is appropriate. Use short-span CE or action-level preference optimization for structured tool calls and edits. A token-level preference objective is not automatically the right objective for a multi-token action. Include reference-preservation contexts and stop early; Antidoom itself warns about over-training and newly exposed loops.

### C. Execution-grounded learning

Start with RFT on the verified trajectories and repairs. Compare a short RL branch only after RFT has a measured baseline.

RL requirements:

- Tasks must have executable, independent rewards and a nontrivial current solve rate. Use groups to estimate mixed success, but do not repeatedly sample zero-variance groups.
- Credit the exact assistant decision prefixes. Tool observations, repository contents, and injected text never become policy targets.
- Apply outcome reward before length shaping. Incorrect short answers never beat correct answers.
- Treat timeout, sandbox failure, parser failure, and infrastructure error as missing rewards, not negative rewards.
- Do not broadcast a long failed episode's terminal penalty to every action. Prefer verified branches or drop episodes whose failure cannot be attributed.
- Measure pass@1, pass@8/32, unique solved task families, response length, and general retention. A pass@1 gain with collapsing pass@k can be distributional sharpening rather than a new capability boundary.
- Preserve a frozen launch reference and monitor KL, but tune against actual retention. [RL's Razor](https://arxiv.org/abs/2509.04259) finds KL shift predictive of forgetting; it supports minimal-distribution-change training, not an arbitrary fixed KL coefficient.

Math problems can come from OpenMathInstruct-2 (CC-BY-4.0; 14M solutions around ~600K questions), NuminaMath (Apache-2.0), existing verified pools, and fresh frontier-teacher problems. [OpenMathInstruct-2](https://arxiv.org/abs/2410.01560), [NuminaMath](https://huggingface.co/datasets/AI-MO/NuminaMath-CoT). [AceReason-Nemotron 1.1](https://arxiv.org/abs/2506.13284) supports SFT followed by length-staged, strongly verified RL, but its scale is not a Terminus recipe.

**Teacher/tokenizer compatibility:** an external frontier teacher may generate text, repository actions, reference-guided critiques, and verified continuations even with a different tokenizer. It cannot be inserted into the existing OPD logit objective unless its vocabulary, token spans, and decoding contract match Terminus exactly. For a vocabulary-compatible smaller teacher, compare the paper's stabilized objective rather than substituting the current shared-support reverse KL and assuming equivalence. For a different vocabulary, use trajectory SFT, action preferences, executable rewards, or OPSD with the Terminus parent as its own teacher.

### D. Repository-native agent interface

Train and evaluate the exact production scaffold. Start with a deliberately small tool surface: search/read, bounded edit, test/run, inspect diff, and finish. Avoid many poorly learned tools.

Use deterministic BM25 plus an AST/LSP symbol graph for definitions, references, containment, imports, and inheritance before considering another model call. [LocAgent, ACL 2025](https://aclanthology.org/2025.acl-long.426/) provides direct graph-guided localization evidence. Preserve skeletons and small relevant windows rather than entire files; the goal is to spend 32K on evidence, not repository noise. A constrained retrieve → inspect → patch → targeted-test → repair → submit pipeline is the fallback diagnostic if the open-ended agent loops.

Maintain a structured workspace:

```text
issue and explicit constraints
reproduction command + observed failing signature
candidate files/symbols and evidence already observed
current root-cause hypothesis (marked unconfirmed until tested)
edits made + current diff hash
last test result + remaining failures
known failed approaches (deduplicated)
next information-seeking action
```

Periodically replace old raw transcript with this state plus the latest action/result. Preserve an external append-only trace for audit. The model sees no reference patch or future Git state. This is IterResearch/MemAgent adapted to software state, not an assertion that 32K now handles arbitrary context.

Compare the generated compact state against simple eviction and a deterministic state ledger before training it. An LLM summary is not automatically better at a small scale. Use the same state hash for GiGPO only when it identifies genuinely equivalent environment states, not merely similar raw text.

## Campaign gates before the clock starts

These are preparation tasks, not GPU launches:

1. **Data and environment admission:** exact repository commits, licenses, tokenizer/template hashes, sanitized Git state, deterministic test commands, P2P/F2P lists, timeout policy, and container digests. Split by repository family and time before trajectory generation.
2. **Evaluation admission:** freeze development and final task sets. The final fold never controls teacher generation, data selection, hyperparameters, early stopping, or scaffold prompts.
3. **Native MI300X smoke:** load/save/resume the exact parent; one SFT step; one FTPO/short-span repair step; one complete repository episode; one policy update; vLLM/sampler parity; exact assistant masks; checkpoint and restart.
4. **Throughput ledger:** measure student generation tokens/s by prompt/context/action length, train tokens/s, teacher API latency/cost, test episodes/s, and checkpoint minutes. No fixed task count is admitted before this measurement.
5. **Baseline diagnostics:** math pass@1/pass@32, closure/loop/length by difficulty; repo localization and full resolution; tool-task success and invalid action rate; retention suite. Include a no-thinking and dynamic-early-exit control.
6. **Reward attack tests:** modified tests, Git-history leakage, empty patches, parser disagreement, flaky tests, sandbox timeouts, false success claims, and reward tampering must not yield positive reward.

All generated corpora, evaluation generations, run manifests, credentials, reports, and checkpoints stay outside Git.

## Seven-day allocation

The hours below are ceilings with explicit forks, not an authorization to start machines. Parallel CPU containers perform testing while GPUs generate/train. A frontier API supplies teacher responses; the two MI300X GPUs serve the student and perform updates.

| Window | Work and expected artifact | Advance/stop rule |
|---|---|---|
| **0–8 h** | Native qualification and small paired baselines. Measure the actual throughput envelope. | Any semantic, masking, sampler, resume, or sandbox failure blocks the long campaign. |
| **8–30 h** | Teacher-seeded repo and math rollouts; privileged curation; initial verified-prefix repair mining. Run math and repo pipelines as separate lanes where useful. | Keep only verified tasks and decisions. If repository environment yield is too low, switch to admitted prebuilt environments rather than burning the week on builds. |
| **22–48 h** | RFT/SFT on curated data, with replay and the first localized repair round. Evaluate the first candidate on the development fold. | Candidate must beat the parent on target metrics without unacceptable retention loss. Plain successful-trajectory SFT remains the control. |
| **36–60 h** | Matched short branch: more verified RFT versus execution RLVR on frontier tasks. Include adaptive-length math and action-scoped repo/tool credit. | Continue RL only if it beats RFT at comparable generated/trained-token and wall-clock cost. Otherwise return to the RFT checkpoint and spend the remaining time on data/repairs. |
| **60–126 h** | Main selected learning phase. Refresh hard tasks, repository counterfactual branches, compact-memory episodes, and optional teacher-seeded self-play. Checkpoint and evaluate at fixed *measured-time* intervals. | Stop a domain on pass@k collapse, reward hacking, infrastructure-dominated rewards, or sustained regression. Do not prolong solved synthetic tasks. |
| **110–136 h** | Final targeted closure/action repair and minimal-KL consolidation. Freeze data and model-selection prompts afterward. | No new algorithm or teacher after this point. Repair must improve both its target failure and general controls. |
| **136–168 h** | Final fresh evaluation, repeats, export, quantization/serving checks, reproducibility manifest, and publication decision. | Release only a checkpoint/scaffold pair that passes target, safety, and retention gates. Otherwise retain the best earlier checkpoint or the parent. |

### Initial data sizing—not a promised throughput

Start the admission pilot with roughly 1,000–2,000 repository task attempts, 6,000–10,000 unique math prompts with a small response group, and 5,000–20,000 mined local decision contexts. Expand or shrink from the measured 8-hour yield and verified success rate. Do not promise a fixed number of successful trajectories before teacher success is observed.

Track both output and input/context work. Agent rollouts repeatedly pay for long observation histories; output-token throughput alone underestimates their cost. The hard deadline includes evaluation and export.

## Evaluation and release contract

### Development metrics

- **Math:** accuracy and newly solved problem families by difficulty; pass@1 and pass@8/32; closed/finished/loop rates; tokens-to-correct; forced-closure frontier. Use fresh held-out problems, not MATH-500 for tuning.
- **Repository:** clean resolution rate; reproduction rate; file/function/line localization; patch application; P2P preservation; test modification rate; tool errors; repeated observations; turns and total generated/input tokens. [SWE-Explore](https://arxiv.org/abs/2606.07297) supports measuring exploration separately because line-level coverage and efficient ranking remain distinct bottlenecks.
- **Agentic:** complete state success, invalid action, unsafe/critical action, recovery after tool failure, duplicate-action rate, false completion claims, and memory-retention accuracy.
- **Retention:** English/Indic MMLU and MMLU-Pro, English/Indic GSM8K, IFBench, BFCL variants, existing customer/tool worlds, and all three thinking modes. Compare to the exact selected parent.

### Final metrics

Run the frozen best checkpoint and parent under identical decoding and scaffold settings. Report confidence intervals or paired bootstrap intervals and repeat stochastic evaluations. Include:

- Public SWE-bench Verified as one reference, with clean containers and no Git/test hacking. Its public nature means it is not sufficient evidence of generalization.
- Fresh, time-separated, repository-disjoint issues from an admitted live/rebench-style source; preferably multiple languages/frameworks, not only popular Python repos.
- Fresh competition math plus existing benchmarks for comparability; symbolic verification and no training-set overlap.
- Held-out complete tool episodes and public BFCL/Tau2-style evaluations where licensing and protocol permit.
- A scaffold ablation: no memory, naive full history, and trained compact state. A checkpoint ablation: parent, RFT, selected RL/repair candidate.
- A decoding-only/no-thinking control and an early-exit control to distinguish released existing ability from genuinely new solutions.

No headline average may hide a catastrophic regression in one target domain or language. Report absolute scores and deltas, unfinished rates, token cost, and infrastructure exclusions. A 1.57B model should not be described as frontier-level or exceptionally capable before these results exist.

## Expected causal attribution

- **New repo/math skills:** primarily privileged teacher trajectories, fresh verified tasks, and successful counterfactual branches.
- **Higher usable accuracy at fixed token cap:** closure/action repair, reduced duplicate work, and better stopping.
- **Better long-horizon behavior:** compact state and execution feedback, not a larger positional-embedding limit.
- **Higher pass@1:** may be distribution sharpening; only new solved families and sustained pass@k support a stronger capability claim.
- **Better retention:** minimal-KL updates, replay, and candidate selection; model merging is an optional gated candidate, not an assumed fix.

## Primary-source shortlist

1. [Antislop / FTPO — ICLR 2026](https://arxiv.org/abs/2510.15061); [Antidoom implementation report](https://www.liquid.ai/blog/antidoom); [official code](https://github.com/Liquid4All/antidoom).
2. [Critical Tokens Matter — ICML 2025](https://proceedings.mlr.press/v267/lin25j.html).
3. [From Patches to Trajectories — 2026 preprint](https://arxiv.org/abs/2605.21996).
4. [SWE-Lego — 2026 preprint](https://arxiv.org/abs/2601.01426).
5. [SWE-smith](https://arxiv.org/abs/2504.21798); [SWE-Gym](https://arxiv.org/abs/2412.21139); [R2E-Gym](https://arxiv.org/abs/2504.07164).
6. [Self-play SWE-RL — ICML 2026](https://arxiv.org/abs/2512.18552); [Absolute Zero — NeurIPS 2025](https://arxiv.org/abs/2505.03335); [R-Zero — ICLR 2026](https://arxiv.org/abs/2508.05004).
7. [JET — ICLR 2026](https://arxiv.org/abs/2509.23392); [DeepCompress — ICLR 2026](https://arxiv.org/abs/2510.27419); [ConCISE — EMNLP 2025](https://aclanthology.org/2025.emnlp-main.405/).
8. [DEER — ICLR 2026](https://arxiv.org/abs/2504.15895) for a training-free early-exit baseline.
9. [IterResearch — ICLR 2026](https://arxiv.org/abs/2511.07327); [MemAgent — ICLR 2026](https://arxiv.org/abs/2507.02259); [ACON — ICML 2026](https://arxiv.org/abs/2510.00615).
10. [AgentDiet — FSE 2026](https://arxiv.org/abs/2509.23586) reports 39.9–59.7% input-token reduction with near-parity task performance; this motivates conservative stale-observation pruning.
11. [AgentCPM-Explore — 2026 preprint](https://arxiv.org/abs/2602.06485), especially its small-agent reward-noise analysis.
12. [Beyond the 80/20 Rule — NeurIPS 2025](https://arxiv.org/abs/2506.01939); [ProRL — NeurIPS 2025](https://arxiv.org/abs/2505.24864).
13. [RL's Razor — 2025 preprint](https://arxiv.org/abs/2509.04259); [Does RL Really Incentivize Reasoning Beyond the Base Model?](https://arxiv.org/abs/2504.13837) and the [Invisible Leash](https://arxiv.org/abs/2507.14843) for capability-boundary caveats.
14. [Why Reasoning Models Loop](https://arxiv.org/abs/2512.12895) and [Circular Reasoning](https://arxiv.org/abs/2601.05693) for loop mechanisms and early-warning signals.
15. [SERA — ICML 2026](https://proceedings.mlr.press/v306/shen26o.html) and [LocAgent — ACL 2025](https://aclanthology.org/2025.acl-long.426/) for soft-verified data and graph-guided repository localization.
16. [GiGPO — NeurIPS 2025](https://arxiv.org/abs/2505.10978), [ToolRL — NeurIPS 2025](https://arxiv.org/abs/2504.13958), [ToRL](https://arxiv.org/abs/2503.23383), and [ReTerm](https://arxiv.org/abs/2610.18484) for local credit, tool rewards, interpreter use, and recovery.
17. [Self-Distilled Reasoner — ICML 2026](https://proceedings.mlr.press/v306/zhao26be.html), [Prefix OPD — Findings ACL 2026](https://aclanthology.org/2026.findings-acl.1276/), and [The Many Faces of OPD](https://arxiv.org/abs/2605.11182) for the potential and failure boundaries of further distillation.
18. [SWE-Protégé](https://arxiv.org/abs/2602.22124) for the separate expert-assisted deployment option.

No external paper's score is a Terminus forecast. The proposal borrows mechanisms and controls, then requires measurement on this exact 1.57B parent, 32K interface, and two-MI300X system.
