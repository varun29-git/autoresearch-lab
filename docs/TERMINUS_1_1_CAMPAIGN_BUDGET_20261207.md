# Terminus 1.1 campaign budget and staged context plan

**Status:** Proposed seven-day budget; no GPU campaign or paid data generation is authorized by this document.

**Parent:** Spark-based ~1.57B model. The architecture supports 1,048,576 positions; reliable post-trained behavior beyond the parent's documented 32K progression is unmeasured.

**Rule:** every stage has both a **wall-clock cap** and an **assistant-supervised-token cap**. Stop at the first cap reached. These are budget ceilings, not predictions of MI300X throughput or quality. Count actual Spark-tokenized assistant spans during admission; never substitute English-character estimates for this accounting.

## 1. Seven-day allocation

| Step | Hours | Work and data | Assistant-token cap | Exit evidence |
|---|---:|---|---:|---|
| 0. Parent baseline and native admission | 0–12 | License/provenance inventory; exact source revisions; freeze train/dev/final families; parent evaluation at 1K/4K/8K/16K/32K; native two-rank smoke, memory, sampler, EOS, snapshot/replay, exact-resume test | No training | Native receipt, measured baseline and actual throughput. Do not proceed with unverified repository environments. |
| 1. First 500-example SFT pilot | 12–24 | 75 `DeepMath-103K`, 25 verified Spark math, 75 `SWE-rebench-openhands`, 50 `R2EGym-SFT`, 25 `SWE-smith xml`, 50 `agent_rl`, 25 `xLAM`, 25 `Nemotron-SFT-Agentic-v2 interactive_agent`, 50 `Updesh`, 25 `Aya`, 50 `Nemotron-SFT-IF-Chat-v2`, 25 `Dolci-Instruct-SFT` | **0.75M** | Exact masks and grammar; native learning signal; no pathological loss/loop increase; short parent-retention report. |
| 2. 1K core + explicit Indic increment | 24–36 | Add 350–500 repository-diverse examples and **350 Indic examples: 50 per language** from `Updesh math/rc/dialog_gen/translation` and native `agent_rl` | **1.5M** | Per-language native fidelity and short math/agent results; no missing language or thinking mode. |
| 3. 2K curated core | 36–48 | Add approximately 300 `DeepMath-103K`, 300 repository trajectories, 200 `Nemotron-SFT-Agentic-v2/v4`, 100 `xLAM`/`Dolci Tool Use`, 100 `Updesh rc/multihop` | **2.0M** | 500 vs 1K vs 2K comparison at matched target accounting; retain only mixtures that improve execution/support without protected regressions. |
| 4. Complete 5.8K curated SFT | 48–66 | Fill the named 5,800-example plan: 1,600 math, 1,500 repository, 1,150 agent/tool, 1,050 Indic retention, 500 English/general | **20.0M** | Best short/mid-length checkpoint by math, repo, agent, English, and every Indic cell. Save plain-SFT versus curated-RFT matched control. |
| 5. Selective RL, recovery, CRR pilot | 66–84 | 1,400 prompt-only tasks, four samples/selected task: 500 math, 300 repo, 350 agent/tool, 250 retention/general. Use only mixed-outcome valid groups; CRR at most two forks/selected trajectory | **6.0M trained assistant tokens**, plus separate rollout cap **1.5M generated tokens** | RL beats the best RFT checkpoint at matched wall-clock and retains pass@k/support. Otherwise discard RL and keep RFT. |
| 6. 64K context extension | 84–100 | Mixed core replay plus long `SWE-rebench`, `Nemotron-SFT-Agentic-v2/v4`, `Sangraha Verified`, `Updesh`, Spark replay, selected long math | **16.0M**: 4M ≤32K replay, 4M 32–64K, 8M 64K-context tasks from long artifacts or evidence-preserving prefixes | 64K task gains without 4K/32K/Indic/agent regression. Otherwise return to best 32K checkpoint. |
| 7. 128K context extension | 100–114 | Continue from best 64K checkpoint with actual 64–128K repository/agent/native reading dependencies | **20.0M**: 4M ≤32K replay, 4M 32–64K, 12M 64–128K | 128K task gains without short-task or protected-language regression. Otherwise stop at best 64K checkpoint. |
| 8. Optional 256K context extension | 114–124 | Small, genuinely 128–256K evidence-dependent subset only; no padding | **16.0M**: 4M ≤32K replay, 3M 32–64K, 5M 64–128K, 4M 128–256K | Only after 128K passes. 256K task gains with all short/Indic constraints retained; otherwise stop at best 128K checkpoint. |
| 9. Short-context consolidation | 124–136 | Best short math, native instructions, reading, translation, and tool workflows; no 256K-heavy annealing | **3.0M** | Recheck 1K/4K/8K/16K/32K and all languages/modes. This is a safeguard, not a guaranteed repair. |
| 10. Final frozen evaluation | 136–160 | Frozen model/scaffold, paired seeds, math pass@k/new/lost, repo execution/regression, agent recovery, native reading/translation/instructions, and every length actually claimed | No training | Final evidence report with invalid-measurement rates and confidence limits. |
| 11. Contingency and publication reserve | 160–168 | One bounded retry of a failed stage, extra repository tests, checkpoint export, final audit | **3.0M maximum contingency** | Do not exceed the hard seven-day deadline. Unused reserve remains unused. |
| **Total** | **168h** | **85.25M planned assistant-supervised tokens plus 3M contingency, with separate generation/evaluation accounting** | **85.25M + 3M reserve** | Best validated checkpoint, not necessarily the longest-context checkpoint. |

## 2. Long-context data allocation

The **1,100-example long/mixed candidate pool** is allocated by actual rendered length, not padded tokens. At most **750** are selected for training:

| Source | 32–64K | 64–128K | 128–256K | Use |
|---|---:|---:|---:|---|
| `nebius/SWE-rebench-openhands-trajectories` | 100 | 100 | 50 | Repository investigation, testing, and recovery with distant evidence. |
| `nvidia/Nemotron-SFT-Agentic-v2 interactive_agent` and `v4 tool_calling/knowledge_agent` | 100 | 100 | 50 | Long tool state and document-backed workflows. |
| `ai4bharat/sangraha Verified` and `microsoft/Updesh_beta rc/multihop_reasoning/cultural_multihop_reasoning` | **350 total: 50 per language**, allocated across the first two bands where the native text genuinely supports it | Included in the 350 total; no artificial 256K padding | Native long reading, multi-hop QA, summarization, and native final responses. |
| Existing Spark long-document/long-conversation replay | 100 | 100 | 0 | Parent-compatible long-range and response-mode retention. |
| `DeepMath-103K` and `OpenMathInstruct-2` long solutions | 50 | 0 | 0 | Moderate-length math closure only; do not inflate math into 256K. |
| **Candidate pool** | **700 total: 100 repository + 100 agent + 50 math + 100 Spark replay + 350 Indic** | **300 additional non-Indic examples plus part of the 350-example Indic pool** | **100** | **1,100 unique candidates; at most 750 selected for training.** |

**Exact unique-source accounting:** 250 repository + 250 agent + 350 Indic + 200 Spark replay + 50 math = **1,100 unique examples**. The 32–64K band has **700** candidates: 100 repository + 100 agent + 50 math + 100 Spark replay + 350 Indic. The 64–128K band has **300 additional non-Indic candidates**: 100 repository + 100 agent + 100 Spark replay. The 128–256K band has **100** candidates: 50 repository + 50 agent. The Indic pool is distributed across the first two bands rather than duplicated. Training selects at most **750** of these candidates, with the actual selection determined by measured long-evidence quality and native throughput.

At 64K, do not feed a 128K/256K artifact unless a production renderer produces an evidence-preserving complete-turn prefix that fits 64K. At 128K and 256K, reserve enough prompt headroom for the actual response and tool boundaries. Prefix selection is not allowed to discard the only meaningful edit, distant evidence, or final verification.

## 3. Per-stage optimizer/update budgets

Use the existing Spark post-training optimizer semantics. Do not replace them with a different optimizer merely because another project uses one. The initial RL rate in `terminus_1_1/policy.py` is **5e-7**; RFT uses a separately reviewed SFT-compatible rate, not an imported teacher-project default.

| Stage | Epochs / updates | Initial update allocation |
|---|---|---|
| 500-example pilot | One pass only | Approximately 16–32 trajectories/global batch, adjusted to actual 32K pack occupancy. |
| 1K and 2K stages | One pass over new data per stage | Keep the same optimizer and global token normalization so scaling comparisons are interpretable. |
| 5.8K SFT | Up to two passes; second only if held-out execution improves | Save every epoch and select by outcomes, not training loss. |
| RL | One update per fresh rollout batch initially | No replay epochs on stale rollouts; report ratio quantiles, correction ESS, entropy, and cell token counts. |
| 64K/128K/256K | One pass per stage, then evaluate | No extra epoch merely because a long stage is expensive. Long-stage LR starts conservatively from the selected SFT recipe and is reviewed independently of RL. |
| Consolidation | One short pass at most | Short/mid-length retention only; stop if it does not restore or preserve the best checkpoint. |

## 4. Generation, rollout, and evaluation budgets

Assistant-supervised-token caps do not include inference or verifier work. Record these separately:

| Work | Initial cap |
|---|---:|
| Selective RL generation | **1.5M generated tokens**, including failed/censored generations but excluding reference forwards |
| CRR alternatives | **0.35M generated tokens**, counted separately from ordinary RL generation |
| Parent/student baseline evaluation | Up to 4 samples/task for math/repo/agent and 1 deterministic sample for retention probes; adjust only after measuring cost |
| Development math support | Up to 16 samples/task on a smaller difficult subset; 64 on the reserved new-family bank |
| Repository verification | Every passing candidate gets fresh clean F2P/P2P and broader regression checks; failed candidates receive a stratified false-negative audit |
| Long-context evaluation | Measure prefill/decode separately at every claimed length, with the same task and seed across parent/candidate |

The actual rollout cap must shrink if measured 32K/64K/128K/256K inference exceeds the time allocation. Do not hide evaluation or translation compute inside “training time.”

## 5. Stop/go and rollback rules

1. **Do not launch long training** until 32K native qualification, exact masks, snapshot replay, and exact resume pass on the intended MI300X pair.
2. **Stop SFT scaling** when 2K does not beat 1K in execution/support, when repository looping increases materially, or when any Indic language/mode regresses beyond the declared tolerance.
3. **Discard RL** if it does not beat the best RFT at matched total wall-clock or if pass@k/new-family support shrinks.
4. **Stop at 64K** if 128K hardware measurement does not fit or if 64K already hurts short performance. Do not buy 256K at the expense of 4K.
5. **Stop at 128K** if the 256K stage exceeds its 16M token or 10-hour cap, if useful 256K data is unavailable, or if short/Indic constraints fail.
6. **Always retain the best earlier checkpoint.** A longer context is optional; the base math/repo/agent/Indic objective is not.
7. **Report a shorter model honestly.** If only 64K or 128K passes, publish that as the measured useful context, not as 256K or 1M capability.

## 6. Expected resource trade-off

The 32K core gets the largest guaranteed share of the campaign: baseline plus SFT/RL through hour 84. Long-context stages receive hours 84–124, at most **52M assistant-supervised tokens**, and can be discarded without sacrificing the core result. The final 44 hours are reserved for short consolidation, final evaluation, and contingency.

This allocation deliberately avoids the common failure mode of spending most of the week proving a context headline while degrading the actual math, repository, agent, and Indic capabilities the campaign is meant to improve.
