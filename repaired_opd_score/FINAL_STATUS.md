# AntiDoom evaluation status and shutdown summary

## Shutdown completed

- All active campaign A10G instances were terminated on 2026-12-07.
- `clean-ab-scheduler`, `clean-ab-persist`, and `repaired-opd-artifact-persist`
  are paused.
- No training was started and no H100 was used.
- Final artifacts were mirrored to:
  `s3://sias-indic-pipeline/eval-artifacts/repaired-opd-ab-20261207/`.
- Legacy artifacts remain mirrored separately under
  `eval-artifacts/repaired-opd-antidoom-20261207/`.
- The remaining unfinished Indic baseline jobs are **missing results**, not
  zero scores. They must not be included as complete A/B cells.

## Clean paired A/B completed

Natural completion is the primary endpoint. These runs use no forced
`</think>`, no repetition detector, full raw generations and complete
row/sample identifiers.

| Task / metric | Baseline | Repaired | Delta | McNemar p |
|---|---:|---:|---:|---:|
| MATH-500 raw | 52.2% | 58.4% | +6.2 pp | 0.000572 |
| MATH-500 stop-gated | 45.8% | 56.2% | +10.4 pp | <0.001 |
| GSM8K raw | 75.06% | 83.02% | +7.96 pp | <0.001 |
| GSM8K stop-gated | 73.01% | 82.87% | +9.86 pp | <0.001 |
| IFBench raw strict | 24.0% | 31.0% | +7.0 pp | 0.012694 |
| IFBench stop-gated strict | 9.67% | 28.0% | +18.33 pp | <0.001 |
| BFCL raw, official AST | 81.87% | 82.19% | +0.32 pp | 0.768083 |
| BFCL stop-gated, official AST | 78.44% | 82.03% | +3.59 pp | 0.004334 |
| IFEval raw strict | 47.69% | 79.11% | +31.42 pp | <0.001 |
| IFEval stop-gated strict | 31.05% | 76.71% | +45.66 pp | <0.001 |
| Sampled MATH raw pass@1 | 57.75% | 54.25% | −3.50 pp | 0.034808 |
| Sampled MATH stop-gated pass@1 | 53.75% | 51.00% | −2.75 pp | 0.085813 |

### Natural-completion effects

| Task | Baseline completion | Repaired completion | Delta |
|---|---:|---:|---:|
| MATH-500 | 59.2% | 79.2% | +20.0 pp |
| GSM8K | 80.44% | 95.60% | +15.16 pp |
| IFBench | 14.0% | 71.0% | +57.0 pp |
| IFEval | 33.09% | 89.46% | +56.38 pp |
| BFCL | 96.41% | 99.84% | +3.44 pp |

Average generated tokens fell substantially on these tasks: MATH-500 −5,141,
GSM8K −2,134, IFBench −6,572, IFEval −8,099, BFCL −538.

## Interpretation

The clean evidence supports a **real repair of termination and stop-gated
performance**, with statistically significant raw accuracy improvements on
MATH-500, GSM8K, IFBench and IFEval. BFCL raw correctness did not improve;
its gain is primarily natural completion and fewer capped generations.

The matched sampled-MATH result is a **negative result**: repaired raw pass@1
was lower (54.25% vs 57.75%, p=0.0348), with a weaker negative stop-gated
trend (p=0.0858). The repair must not be described as a universal capability
improvement or as solving sampling robustness.

## Indic status

Release-side Indic generations completed across all seven supported
languages. Baseline coverage is incomplete and the jobs were stopped before
final results were available.

Valid repaired-only results:

| Task | Languages | Raw | Stop-gated | Finished |
|---|---|---:|---:|---:|
| MILU | hi,bn,ta,te | 49.35% | 44.20% | 80.83% |
| MILU | mr,gu,kn | 55.17% | 51.37% | 86.43% |
| ARC-Indic | hi,bn,ta,te | 72.11% | 70.39% | 94.72% |
| ARC-Indic | mr,gu,kn | 70.23% | 68.87% | 94.75% |
| Belebele | hi,bn,ta,te | 75.03% | 73.94% | 95.22% |
| Belebele | mr,gu,kn | 76.59% | 75.63% | 96.19% |

One baseline ARC shard completed:

- ARC-Indic baseline, mr,gu,kn: raw **75.74%**, stop-gated **69.16%**,
  finished **81.42%**.
- Corresponding repaired shard: raw **70.23%**, stop-gated **68.87%**,
  finished **94.75%**.

That partial comparison suggests a raw-accuracy decrease despite better
completion on this shard. It is **not a complete seven-language A/B** and
must be labeled as such.

## Checkpoint audit

The released input embedding is bit-identical to the baseline embedding. The
released output head has two substantive changed vocabulary rows:

- token 104: `{`
- token 11587: ``` (code fence)

The remaining differences are at BF16 rounding scale. Recovering the
intermediate untied-head checkpoint is still required to attribute these
changes specifically to the final format FTPO stage rather than an earlier
repair stage.

## Harness corrections and validation

Committed fixes include:

- no-op MILU/ARC/Belebele task filtering removed from the clean path;
- BFCL zero-row crash fixed and official AST checker integrated;
- full raw text/token IDs, EOS flags and stop-gated metrics persisted;
- protocol-bound checkpoints and immutable code hashes;
- false completion receipts fixed;
- paired transition analysis and full-coverage Indic aggregation;
- atomic, retry-safe artifact downloads and durable S3 mirroring.

All committed work is confined to `repaired_opd_score/`.

## Remaining work

1. Finish baseline MILU, ARC and Belebele shards before claiming a complete
   Indic A/B.
2. Resolve the intermediate untied-head lineage if available.
3. Publish `AB_RESULTS.json`, `REPORT.md`, `CHECKPOINT_AUDIT.json`, this
   status file and the durable S3 artifact links.
4. Use the sampled-MATH regression and the partial ARC raw decrease to guide
   any future, separately authorized FTPO research. Do not start another
   training campaign based only on the aggregate improvements.
