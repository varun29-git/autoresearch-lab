# Measured Raw Scores — Clean Suite

All raw scores from the clean natural-completion suite in [`repaired_opd_score/fetched_clean/`](file:///Users/varundaiya/CI-1/repaired_opd_score/fetched_clean), [`repaired_opd_score/fetched_indic_suite/`](file:///Users/varundaiya/CI-1/repaired_opd_score/fetched_indic_suite), [`repaired_opd_score/AB_RESULTS.json`](file:///Users/varundaiya/CI-1/repaired_opd_score/AB_RESULTS.json), and [`repaired_opd_score/FINAL_STATUS.md`](file:///Users/varundaiya/CI-1/repaired_opd_score/FINAL_STATUS.md).

## English, Reasoning, Instruction-Following & Tool Use

| Benchmark | Repaired | Baseline |
|---|---:|---:|
| **MATH-500** | 58.40% | 52.20% |
| **GSM8K** | 83.02% | 75.06% |
| **IFBench (strict)** | 31.00% | 24.00% |
| **IFEval (strict)** | 79.11% | 47.69% |
| **BFCL (official AST)** | 82.19% | 81.87% |
| **Sampled MATH (pass@1)** | 54.25% | 57.75% |

## Indic Benchmarks (7 Languages)

### Repaired (`release`)
| Language | MILU (`n=1000`) | ARC-Indic (`n=1150`) | Belebele (`n=900`) | Indic-ARC-Challenge (`n=1172`) | Indic-AIME-2026 (`n=30`) | Indic-HumanEval (`n=164`) | Indic-MBPP (`n=500`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Hindi (`hi`)** | 49.80% | 68.26% | 76.44% | 86.09% | 10.00% | 64.02% | *(running)* |
| **Bengali (`bn`)** | 52.40% | 71.83% | 75.44% | 85.49% | 6.67% | 62.80% | *(running)* |
| **Tamil (`ta`)** | 45.60% | 73.83% | 74.89% | 85.07% | 16.67% | 62.80% | *(running)* |
| **Telugu (`te`)** | 49.60% | 74.52% | 73.33% | 83.53% | 6.67% | 64.02% | *(running)* |
| **Marathi (`mr`)** | 50.50% | 73.48% | 77.22% | 83.02% | 10.00% | 59.76% | 49.80% |
| **Gujarati (`gu`)** | 57.10% | 69.04% | 76.00% | 83.19% | 3.33% | 58.54% | 50.80% |
| **Kannada (`kn`)** | 57.90% | 68.17% | 76.56% | 84.13% | 13.33% | 58.54% | 50.80% |
| **Shard A avg (`hi,bn,ta,te`)** | 49.35% | 72.11% | 75.03% | 85.05% | 10.00% | 63.41% | *(running)* |
| **Shard B avg (`mr,gu,kn`)** | 55.17% | 70.23% | 76.59% | 83.45% | 8.89% | 58.94% | **50.47%** |
| **7-lang overall** | **51.84%** | **71.30%** | **75.70%** | **84.36%** | **9.52%** | **61.50%** | *(pending Shard A)* |

### Baseline (Only ARC-Indic Shard B completed)
| Language | ARC-Indic (`n=1150`) |
|---|---:|
| **Marathi (`mr`)** | 73.83% |
| **Gujarati (`gu`)** | 76.00% |
| **Kannada (`kn`)** | 77.39% |
| **Shard B avg (`mr,gu,kn`)** | 75.74% |

> **Baseline Indic is still running.** The 75.74% is ARC-Indic Shard B only.
> The repaired ARC-Indic Shard B is 70.23%, a provisional 5.51-point regression
> on that cell. ARC-Indic Shard A, Belebele A/B, and MILU A/B are pending.
> Do not compare 75.74% to 84.36%: the latter is Indic-ARC-Challenge, a
> different benchmark.
