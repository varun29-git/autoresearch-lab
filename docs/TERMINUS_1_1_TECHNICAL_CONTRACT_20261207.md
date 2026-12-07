# Terminus 1.1: technical and mathematical contract

**Status:** Research revision for the implementation; no GPU campaign has run

**Inputs:** Existing checkpoint and open artifacts only; no paid teacher

**Companion:** `TERMINUS_1_1_RESEARCH_PLAN_20261207.md`

## 1. The objective is not “more distillation”

Terminus 1.1 must do three things without destroying the parent:

1. Learn useful repository investigation and recovery behavior from open trajectories.
2. Increase the probability of independently correct math/code/tool outcomes from its own state distribution.
3. Preserve the parent's languages, tool grammar, response modes, and general behavior.

Offline successful-trajectory SFT supplies initialization. It cannot establish that the policy can recover from *its own* bad state distribution, and counterfactual imitation is not automatically valid credit assignment. The correct core is:

> **Curated RFT bootstrap → near-on-policy RL with executable outcome rewards and explicitly counterfactual credit → retention- and capability-boundary-gated selection.**

No external teacher logits are needed. The teacher in data is fixed evidence, not an additional deployed model.

## 2. Separate objectives; do not conflate them

### 2.1 Offline trajectory imitation (RFT)

For an accepted trajectory action \(a\) from state \(s\),

\[
\mathcal L_{\mathrm{RFT}}(\theta)=-\sum_{(s,a)\in\mathcal D_{\mathrm{verified}}}
 w(s,a)\log \pi_\theta(a\mid s).
\]

This is supervised learning. \(w\) may encode milestone, masking, and student-learnability decisions; it is not an RL advantage. Accepted trajectories may come from a different policy, so off-policy CE has no counterfactual value interpretation.

Use RFT for:

- Valid tool/action grammar and the exact production interface.
- Grounded repository investigation, localization, patch, and test behavior.
- Concise verified math solutions with appropriate complexity.
- Recovery actions from *real, independently verified* trajectories.

Reference patches guide labels and masks, never the solver-visible prompt. RFT must include replay and a measured KL/retention budget.

### 2.2 Counterfactual preference/prefix repair

For two decisions \(a^+,a^-\) from identical state \(s\), a DPO-family loss is

\[
-\log\sigma\left(\beta\left[\log\frac{\pi_\theta(a^+|s)}{\pi_{\rm ref}(a^+|s)}
-\log\frac{\pi_\theta(a^-|s)}{\pi_{\rm ref}(a^-|s)}\right]\right).
\]

This is offline preference learning, not policy gradient with a valid per-step advantage. Use it sparingly for verified, structurally meaningful action pairs. Generic DPO can lower the chosen likelihood and harm reasoning, so use FTPO for true single-token repairs or a short action-level margin with reference anchoring, not ordinary full-trajectory DPO everywhere.

### 2.3 On-policy/counterfactual RL

For a sampled terminal outcome \(R\), the token-level clipped loss is

\[
-\sum_t\min\left(r_t(\theta)A_t,
 \operatorname{clip}(r_t(\theta),1-\epsilon_l,1+\epsilon_h)A_t\right),
 \qquad r_t(\theta)=\frac{\pi_\theta(y_t|s_t)}{\pi_{\theta_{\rm old}}(y_t|s_t)}.
\]

At a selected repository decision, Counterfactual Rollout Replay (CRR) restores \(s_t\), samples \(\tilde a_t\ne a_t\), follows the current policy, and computes

\[
A_t^{\mathrm{CRR}}=R(\tau)-R(\tilde\tau_t).
\]

Keep the realized trajectory. At unselected steps use the ordinary centered episode advantage. **Do not replace that with CE on the better branch.** See [CRR](https://arxiv.org/abs/2609.33875).

CRR's fixed-index estimand is proposal-dependent:

\[
Q^{\pi_\theta}(s_t,a_t)-
\mathbb E_{\tilde a_t\sim q_{\neg a_t}}Q^{\pi_\theta}(s_t,\tilde a_t).
\]

It is not the classical \(Q-V\) advantage unless \(q=\pi_\theta\) permits the realized action. Entropy-based selection induces a selector-weighted objective. Fork count, continuation stochasticity, and replay cost must be reported. CRR's reported 14B gains are evidence for the mechanism, not a Terminus forecast.

### 2.4 OPSD/distillation is a separate experimental objective

OPSD conditions the frozen parent on a privileged solution while the student sees only the task. Main reported formulation uses forward KL at student-visited states:

\[
D_{\mathrm{KL}}(p_T(\cdot|q,a^\star)\,\Vert\,p_S(\cdot|q)).
\]

It is not the current shared-support reverse-KL objective. [OPSD, ICML 2026](https://proceedings.mlr.press/v306/zhao26be.html) reports 1.7B gains from a 100-step/1024-token pilot, while [The Many Faces of OPD](https://arxiv.org/abs/2605.11182) documents failures for instance-specific privileged information and biased Top-K reverse KL. Therefore OPSD is an optional small reversible pilot only, never a prerequisite.

## 3. Mathematical choices for the small aligned model

### 3.1 Advantage normalization is an experiment, not dogma

GRPO's per-question std normalization can overweight near-constant reward groups; Dr. GRPO removes it. Per-response length normalization changes the effective objective. Lite PPO finds that group mean plus batch std and token-level aggregation behave differently between base and aligned models. GSPO uses a length-normalized sequence likelihood ratio and sequence-level clipping, mainly with MoE evidence.

Terminus is aligned and uses variable-length traces and different response caps. Compare two bounded variants:

- **Primary:** complete-group RLOO \(A_i=\frac{G}{G-1}(R_i-\bar R)\), with zero-variance groups skipped and the whole group masked on invalid evidence. This differs from plain group centering only by its deterministic \(G/(G-1)\) scale.
- **Control:** group mean with batch std (bounded floor) and the same cell-stratified loss normalization.

For each observed normalization cell \(c=(\text{domain},\text{language},\text{mode})\), let \(N_c\) be its **global assistant target count across both ranks**. The initial joint surrogate is

\[
\mathcal L=\sum_c w_c\frac{\sum_{(i,t)\in c}\ell_{i,t}}{N_c},
\qquad \sum_c w_c=1.
\]

The family remains a separate evaluation key, not a per-family gradient objective. Initially the five domain shares are split uniformly across the observed language/mode strata within each domain. A joint update lacking any of math, repository, agentic, Indic retention, or general replay is rejected; specialist updates are separately labeled phases rather than silently changing the joint estimand. This per-cell token mean is an experimental balance choice, not an unbiasedness theorem or a guarantee against gradient interference.

The BF16 sampler and the training forward are distinct distributions. Keep the old-model policy ratio \(r_t=\exp(\log\pi_\theta-\log\pi_{\rm old})\), and apply the detached bounded correction \(\min(T,\exp(\log\pi_{\rm old}-\log\pi_\mu))\) to the surrogate and reference KL. Inserted closure tokens require an explicit forced mask and unit correction. Missing sampler logprobs are invalid for RL, not zeros.

Do not silently switch to sequence-level loss, full DAPO, or GSPO based on another model family's results. Record effective gradient magnitude and entropy, not just reward.

### 3.2 Negative credit requires attribution

For RL, terminal failures are not guaranteed per-token wrong labels. Minimal-RL finds indiscriminate negative updates harmful; RFT converges quickly but can collapse entropy. Use:

- Mixed-success groups for informative updates.
- Zero-variance group removal with bounded resampling.
- Real counterfactual branches where possible.
- Reference replay to preserve ability.
- No negative reward assigned to infrastructure uncertainty.

All-wrong groups are eligible for recovery forks or checked replay, not automatically negative gradients on every token. A timeout, parser failure, or unavailable verifier is missing evidence only when environment-caused. A model timeout, repeated loop, oversized command, or invalid output is a genuine negative/censored decision and must not be hidden as “infrastructure.”

### 3.3 Adaptive length has a different estimand from shortest-correct RFT

Shortest-correct RFT optimizes concision among already-correct answers. It does not optimize new solution coverage and can shrink exploration. DeepCompress instead conditions length reward on correctness and uses model-relative difficulty:

\[
\beta_i=P_g(x_i)-\bar P_b,\qquad
R=R_o+\alpha\,\mathrm{sigmoid}(-\beta_i z_i),
\]

where \(z_i\) is standardized length. Use an EMA batch pass ratio, correct-answer-only shaping, and track pass@k. Do not encourage longer wrong answers or assume all short answers are better. [DeepCompress](https://arxiv.org/abs/2510.27419).

JET's forced-closure construction is different again: it inserts a closing marker at an existing prefix and generates an answer. Train that marker with a valid on-policy/censored-mask treatment; do not call a gold-answer-appended trace self-discovery. Measure Accuracy Retention Ratio and Error Correction Rate at 25%, 50%, and 75% before using length rewards. [JET](https://arxiv.org/abs/2509.23392).

L1/LCPO-Max is useful if explicit length control matters: multiplicative correctness × bounded budget reward, not additive penalties that can collapse thinking. [LCPO](https://arxiv.org/abs/2503.04697).

### 3.4 KL/retention is not a free fixed coefficient

Rejection sampling is the minimum-forward-KL distribution conditional on acceptance; on-policy methods also bias toward nearby policies. But pure RFT can reduce exploration and overly large KL coefficients can block new capability. [RL's Razor](https://arxiv.org/abs/2509.04259) measures forward KL from base on the new task, not an arbitrary universal coefficient.

Use a frozen parent for KL measurement, a low initial coefficient with a measured retention suite, and accept candidates by the actual Pareto frontier. Do not drop KL based solely on 32B R1-Zero recipes.

## 4. Data and curriculum choices

### 4.1 Math

- **DeepMath-103K:** questions/golds and up to three existing R1 traces. Do not blindly choose longest or shortest. Use gold verification, difficulty, topic, length, and student comprehension buckets.
- **DAPO-Math-17K:** integer-answer RL bank, useful for exact reward and controlled comparisons.
- **OpenMathInstruct-2:** only selected validated solutions for supplementary SFT; avoid training-set overlap with final benchmarks.
- **Difficulty selection:** actual current pass rate, not only dataset labels. Mixed successes get the highest learning priority; solved problems retire; impossible problems receive reference/RFT support or leave the RL pool.

### 4.2 Repository

- **R2E-Gym first:** 4,578 executable task records with commit metadata, test expectations, and reference artifacts. Start with a small admitted pool; no assumption that metadata alone constitutes an executable environment on the training host.
- **SWE-smith for diversity:** task records plus MIT-licensed trajectory files (`SWE-bench/SWE-smith-trajectories`). Filter per-repository and trajectory ID, preserve source grammar only after mapping it exactly to the production interface.
- **SWE-Gym as a small control:** 2,438 task instances and 491 trajectories.
- **Optional adapters only:** SERA, SWE-Lego, Scale-SWE when user-provided with licenses/access. They are not prerequisites.

### 4.3 Agent/tool

Use the existing deterministic customer worlds, terminal/Python tasks, and tool schemas. Build recovery from environment states, not invented free-form reflection. Auxiliary synthetic tasks are not evidence of repo-level coding ability.

## 5. Admission and verifier contract

### 5.1 Every repository task requires

- Immutable task/repository commit and licensed source.
- Sanitized solver view: no future commits, reference patch, hidden tests, or privileged issue hints.
- Independently qualified F2P/P2P tests and parser; exact immutable test files at grading time.
- Oracle patch passes all tests; empty/no-op patch fails the required F2P set.
- Initial P2P pass set is nonempty where regression safety matters.
- Container digest, resource/timeout policy, and reproducible package cache.
- Replay fidelity: identical state after restore and repeated-run verdicts. A flaky task is censored, never a negative training label.
- Split by repo family and time before teacher/student trajectories are allowed.

### 5.2 Every trajectory/action requires

- Exact prompt, sampled action IDs and log probabilities, and loss spans.
- Exact environment snapshot before action, and restoration fidelity.
- Independent final verdict and intermediate milestone evidence where available.
- No forged tool schemas, assistant boundaries, special tokens, or tool results.
- No test-file mutation, hidden-test reading, Git answer mining, or unobserved reference claims.
- For repair, actual alternative outcome from the same state—not a narrative that another action “would be better.”

### 5.3 Every math item requires

- Parseable authoritative gold with bounded `math_verify` equivalence.
- No last-number fallback and no majority-vote correctness.
- Held-out-family and near-duplicate exclusion, not just dataset-name decontamination.
- Valid closed reasoning/answer boundary for the chosen thinking mode.
- The answer is not used as an input hint unless this is explicitly an OPSD/privileged-distillation example.

## 6. Execution architecture

### 6.1 Core pipeline

1. **Data admission and tiny baselines.** Measure current pass@1/pass@k, localization, action errors, and retention. Freeze dev/final splits before rollouts.
2. **RFT bootstrap.** Curated open trajectories with error masks, milestone labels, replay, and student-appropriate lengths. Compare plain successful-trajectory SFT.
3. **Selective RL.** Start with math and deterministic agent worlds, then admitted repositories. Small groups, near-on-policy updates, bounded generation caps, and mixed-outcome tasks.
4. **CRR/recovery.** Select up to a few nonterminal uncertain actions; snapshot and compare alternative continuations. Use CRR advantages on the realized trajectory.
5. **Closure/consolidation.** Measure forced closure and repair only if useful. Finish with minimal-KL updates and retention checks.
6. **Final independent evaluation.** Frozen model/scaffold; no new algorithm, task, or prompt changes.

### 6.2 State, memory, and context length

The Spark backbone's configuration supports 1,048,576 positions. The current 32K recipe is a conservative initial training and qualification contract, not an architectural ceiling or evidence that the parent has learned reliable 256K task behavior. Context extension must be a separate reviewed curriculum: 32K → 64K → 128K → 256K, with short/mid-length replay, actual long-evidence tasks, and acceptance at every length. Do not train predominantly at 256K and assume 4K/32K behavior will survive unchanged. See `TERMINUS_1_1_DATA_PLAN_20261207.md` §3 and `TERMINUS_1_1_CAMPAIGN_BUDGET_20261207.md` for the hour/token caps.

State is not raw text similarity. It contains:

- Sanitized repository commit/tree plus working diff.
- Exact available tools and policy/schema version.
- Issue/constraints and observed evidence pointers.
- Reproduction command/result, edits, test failures, and failed approaches.
- Complete prior assistant decisions in canonical form where required for logprob evaluation.

GiGPO may group states only when this structured state is genuinely equivalent and returns are comparable. Use exact deterministic anchors, not fuzzy embeddings or raw observation similarity. No repeated anchor means no micro advantage.

### 6.3 Resource accounting

Record separately:

- Sampled generation tokens and prefill/context tokens.
- Teacher/learner forward and backward compute.
- Counterfactual rollouts and snapshot materialization time.
- Sandbox CPU time, test time, failures, and storage.
- Unique tasks and repeated epochs, not just generated rows.
- RFT and RL wall-clock in the same comparison ledger.

RL wins only if it improves outcomes at comparable wall-clock cost. CRR must beat extending vanilla GRPO with the same total budget, not just the same number of trajectories.

## 7. Required ablations and kill criteria

| Question | Minimum comparison | Kill/revert condition |
|---|---|---|
| Is curation useful? | Plain successful-trajectory SFT vs masked/milestone RFT at matched labels/tokens | No repo/action improvement or retention regression |
| Is RL worth it? | Best RFT checkpoint vs bounded selective RL at matched total budget | No outcome improvement, pass@k collapse, or excessive wall time |
| Is normalization suitable? | Group centering vs group mean + bounded batch std | Instability or meaningful degradation |
| Does CRR help? | Outcome-only GRPO vs CRR vs Search-Select at equal wall clock | No net gain after replay overhead or replay unreliability |
| Is closure training useful? | Baseline vs forced closure at fixed budgets | Hard-problem accuracy/retention worsens |
| Does length shaping preserve coverage? | Adaptive vs no length reward, pass@1/pass@k and new solved families | Coverage shrinks or wrong-answer length grows |
| Is OPSD useful? | Short forward-KL parent-conditioned pilot vs matched RFT | Any repetition, instability, or loss on final reserved math |
| Does compact state help? | Simple eviction vs deterministic ledger vs learned summary | Lost evidence causes lower execution success |

Final folds never control any of these choices. Development and final splits are different artifact families, not repeated benchmark evaluation.

## 8. Final measurement

- **Math:** pass@1 and pass@8/32, newly solved and newly lost problem families, forced-closure frontier, length-conditioned correctness, loop/unfinished rates.
- **Repo:** F2P/P2P resolution, file/function/line coverage, context efficiency, patch application, recovery, repeated reads, turns/tokens, test tampering.
- **Agent:** task-state success, invalid action, unsafe write, recovery from identical failed state, duplicate action, false completion, memory retention.
- **Retention:** exact parent comparison on English/Indic MMLU/MMLU-Pro, English/Indic GSM8K, IF/BFCL, all thinking modes, and existing deterministic worlds.
- **Ablations:** parent, RFT, selected RL, final; full history, eviction, compact state; decoding-only/no-thinking/early-exit controls.

An average score cannot hide a domain/language regression. No exceptional-capability claim is made without independent fresh tasks, paired uncertainty, and support/coverage evidence.

## 9. Joint math, code, agentic, and Indic objective

Terminus 1.1 is a general model, not a repository specialist with a math add-on. The objective is a **constrained multi-domain Pareto problem**, not a single global token-mean score.

### 9.1 Required capability cells

| Domain | Target capabilities |
|---|---|
| **Math** | Difficult problem solving, computation/tool use, adaptive length, new solution coverage, closure and non-repetition. |
| **Repository code** | Grounded localization, patch generation, tests, recovery, compact repository state, and efficient exploration. |
| **Agentic** | Correct tool name/arguments, multi-turn state tracking, recovery, memory, safe writes, completion claims, and stopping. |
| **Indic retention** | Native-script math, agent/tool workflows, instruction following, translation, reading, knowledge, native fluency, and all off/low/high thinking modes across hi/bn/ta/te/kn/mr/gu. |

English general instruction, knowledge, and tool behavior receive the same protection. Retention is not a final CE replay patch: every candidate is constrained at every selection point.

### 9.2 Joint optimization and gradient balance

Mixing heterogeneous domains can overweight high-gradient tasks, and larger gradients do not imply larger learning gains ([Imbalanced Gradients, Findings EACL 2026](https://aclanthology.org/2026.findings-eacl.164/). Use:

- **Cell-relative baselines:** center rewards within each task family and language/mode cell, preventing the global reward scale and domain mixture from setting all advantages.
- **Separate outcome accounting:** task accuracy, F2P/P2P, valid action, recovery, closed/finished, native language fidelity, and pass@k by cell. Never hide them inside a global mean.
- **Bounded mixture scheduling:** draw complete compatible cells with target shares, then adjust from measured transfer and retention—not from raw gradient magnitude. A transfer-aware curriculum can use projected-gradient cosine alignment as a secondary signal ([TAC](https://arxiv.org/abs/2606.25178)).
- **Sequential specialization only with retention:** math/repo stages may specialize, but native replay and constraints are active throughout, and no domain is allowed to purchase another domain's regression.
- **Multi-reward decoupling:** correctness, format, length, and language fidelity remain separately normalized where needed; scalarizing them before comparison can erase distinctions ([GDPO, ICML 2026](https://proceedings.mlr.press/v306/liu26aa.html)).

The actual update is a sum of cell-conditioned policy losses with independently reported cell statistics, not a claim that one normalization produces balanced learning. Gradient sketching and per-cell wall-clock must be audited before a long joint run.

### 9.3 Indic-native capability is a target, not a constraint only

Preserve English, native, and mixed reasoning rather than imposing English reasoning universally. AdaMame progressively aligns reasoning language to the query and reports joint gains in accuracy, language fidelity, and token efficiency ([AdaMame, EMNLP 2026](https://aclanthology.org/2026.emnlp-main.796/). Keep the existing user-facing language contract; allow the established mixed reasoning form where it is beneficial, and qualify native-script math/tool examples in every thinking mode.

Initial target assistant-target shares for the seven-day campaign (not fixed forever):

- 30% math and computation, including Indic-native math.
- 25% repository coding and recovery.
- 20% general agent/tool episodes, including multilingual workflows.
- 15% Indic retention across native math, knowledge, reading, translation, and instructions.
- 10% English/general replay and closure.

These are **assistant-target**, not input-token shares; per-cell mean target length corrects the draw. They do not determine gradient weights. Long English math responses cannot be allowed to dominate updates just because they contain more tokens.

### 9.4 Hard selection constraints

- A math gain cannot purchase a repo, agentic, or Indic regression.
- A repo gain cannot purchase a math, general-tool, or Indic regression.
- A candidate cannot pass with lower native language fidelity, increased unfinished/repetition, or loss of a thinking mode.
- Each language/mode cell requires enough evidence to distinguish regression from noise. Use paired family comparisons and confidence intervals; small cells remain diagnostic, never automatic proof of retention.
- Any new specialist stage must have a consolidation evaluation against the exact parent and previous best. Model merging is optional only if it wins the same complete suite, not an assumed solution.

## 10. Bottom line for implementation

The best-supported core is not a kitchen-sink VDPT objective. It is:

> **Curated RFT for usable behavior → selective on-policy RL with executable rewards → CRR for counterfactual credit → adaptive closure/length only after evidence → retention/support-gated selection.**

Every other mechanism is optional and must win an admission experiment. The implementation should be small enough to audit: data admission, snapshot replay, exact assistant masks, advantage construction, budget ledger, and checkpoint selection are more important than adding more algorithm names.

## 11. Implementation status and native acceptance boundary

The isolated `terminus_1_1/` package contains the following reviewable implementation substrate:

- strict task/decision/trajectory schemas and exact partial assistant masks;
- external source adapters with privileged fields excluded from solver views;
- mandatory executable-task controls and explicit contamination exclusions;
- independently certified pre-action snapshots and exact alternative-action fork records;
- complete-group RLOO, whole-group invalid-measurement masking, and selected-decision CRR replacement;
- cell-stratified token-mean objectives and hardened sampler/old/reference logprob handling;
- Spark model/optimizer update integration with global two-rank count/gradient reduction;
- durable model, unmodified optimizer, rank-RNG, state, and config-identity checkpoints;
- forced-closure bookkeeping, paired evidence manifests, support dynamics, and retention coverage reports.

The current tests use tiny synthetic tasks and small CPU torch tensors. They do **not** establish model quality or native correctness. Before a paid campaign, the operator must separately measure and record:

1. Two MI300X ROCm/RCCL construction, forward/backward, gradient-count parity, and exact resume on the intended checkpoint.
2. Native sampler behavior-policy logprobs, EOS/finish semantics, and the forced-closure correction at the actual production closing cue.
3. Real repository snapshot/restore, clean-process scoring, immutable tests, negative controls, and whole-group infrastructure masking.
4. Memory and wall-clock for 32K packs, rollout groups, snapshots, reference forwards, checkpoint publication, and test execution.
5. Exact optimizer/RNG continuation across a two-rank interruption and restart.

A draft campaign config cannot execute. A native acceptance receipt is bound to the immutable model/source/execution campaign identity and records exact booleans, two MI300X device identities, finite measurements, assistant-mask correctness, snapshot replay, and resume evidence. Authorization is a separate envelope; qualification never launches a job. A successful update must durably publish its checkpoint and event before it can be treated as a training result.

The package is therefore a **research implementation with unqualified native execution**, not a completed production handoff or a measured seven-day result.

## 12. Repository trajectory acceptance and scaling boundary

Open repository trajectories are candidate evidence, not verified truth merely because an upstream record says `resolved`. The acceptance layer requires:

- Production native tool parsing plus explicit argument types and required fields.
- A complete changed-file list, including untracked files, restricted to an explicit source allowlist. Existing test edits, nested test directories, evaluation configuration, and new files shadowing official test patches are rejected.
- Detection of answer-mining behavior through git history/reflog/tag/remote/object access and external retrieval. Repository sanitization must additionally make those answers physically unreachable; scanning alone is insufficient.
- Fresh-process clean application and explicit test discovery, with intended base F2P failures, base P2P passes, complete gold passes, no-op F2P failures, complete candidate F2P/P2P verdicts, and no candidate-only regression. Empty or missing test evidence is never a pass.
- Exact environment/evaluator hashes and replay evidence stored with the external artifact. A certificate generated from metadata alone is not an execution certificate.
- Complete-turn rendering inside the native 32K context. Retention is measured in both messages and actual rendered tokens; arbitrary mid-turn token truncation is prohibited. Initial retention thresholds of 0.88 and 0.95 are pilot hypotheses, not universal optima.
- Recovery supervision restricted to the verified continuation. Failed history stays as context, rollout-only privileged guidance is removed, and the source must be an existing open artifact, the student, or the parent—not newly commissioned external-teacher text.

Initial corpus selection should optimize repository diversity and behavioral coverage rather than raw trajectory count. One trajectory per issue and at most three per repository are the initial caps. Pilot at 500, 1K, 2K, and 4K admitted examples, with a rough initial pool goal of 2–6K only if enough examples pass the full execution and hygiene gates. These are experimental choices, not evidence that larger SFT improves this 1.57B model.

Each scaling decision must measure held-out execution, clean-apply/source-only rate, F2P/P2P behavior, broader regressions, parser failures, repeated actions, empty patches, context/step-limit exits, and general/Indic retention. Use repository/time-disjoint evaluation and at least three seeds. Small effects remain inconclusive when paired uncertainty is too wide. Scale only when outcomes improve without increased looping, support loss, or protected-language regression.
