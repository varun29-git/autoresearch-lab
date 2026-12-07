# AntiDoom clean A/B report

> Natural completion is the primary endpoint. This report is generated from
> full raw generations; no forced closure or repetition-assisted scores are
> used in the clean comparison. Missing pairs are reported, never imputed.

## Status

The clean campaign is still in progress until every listed baseline has a
validated final artifact. Legacy-assisted results are documented separately
in `LEGACY_RESULTS.md`.

## Paired results

| Task / metric | Baseline | Repaired | Delta | McNemar p | Transition notes |
|---|---:|---:|---:|---:|---|
| math500:raw | 0.5220 | 0.5840 | +0.0620 | 0.0006 | +56 / -25 |
| math500:stop_gated | 0.4580 | 0.5620 | +0.1040 | 0.0000 | +70 / -18 |
| gsm8k:raw | 0.7506 | 0.8302 | +0.0796 | 0.0000 | +171 / -66 |
| gsm8k:stop_gated | 0.7301 | 0.8287 | +0.0986 | 0.0000 | +189 / -59 |
| ifbench:raw | 0.2400 | 0.3100 | +0.0700 | 0.0127 | +46 / -25 |
| ifbench:stop_gated | 0.0967 | 0.2800 | +0.1833 | 0.0000 | +66 / -11 |
| bfcl:raw | 0.8187 | 0.8219 | +0.0032 | 0.7681 | +24 / -22 |
| bfcl:stop_gated | 0.7844 | 0.8203 | +0.0359 | 0.0043 | +44 / -21 |
| sampled-math:raw | 0.5775 | 0.5425 | -0.0350 | 0.0348 | +15 / -29 |
| sampled-math:stop_gated | 0.5375 | 0.5100 | -0.0275 | 0.0858 | +15 / -26 |
| ifeval:raw | 0.4769 | 0.7911 | +0.3142 | 0.0000 | +191 / -21 |
| ifeval:stop_gated | 0.3105 | 0.7671 | +0.4566 | 0.0000 | +260 / -13 |

## Interpretation rules

- `gained_correct / lost_correct` counts are paired transitions, not aggregate
  differences from unequal subsets.
- Raw extraction and stop-gated correctness are shown separately by the analyzer.
- A positive accuracy delta without natural-completion evidence is not called a
  repair win.
- No result is called proved solely because it is numerically positive; paired
  uncertainty and generation-level transitions are required.

## External comparison (published context only)

No external model was run through our clean harness. The numbers below are
vendor- or third-party-published values, collected in
`external/EXTERNAL_BENCHMARKS.json` and rendered in
`external/EXTERNAL_TABLES.md`. They are context, not matched results. We do not
claim wins or losses against them.

The protocol gap is large enough to matter: two third-party tables disagree by
up to 18 points on the same model and benchmark (Qwen3.5-2B MATH-500: 67.8 vs
85.8), and Param2's ARC-Indic is 90.1 on the card vs 36.37 in a BharatGen blog.
Every row is traceable to a fetched model card; eight claims that could not be
traced were excluded and are listed in the manifest.

For orientation only:

- **GSM8K:** our clean 83.02 sits between the published values: above Qwen3.5-2B
  (76.2), Param2 (57.32), Krutrim-2 (71.0), and BharatGPT-3B (31.4); below
  Gemma 4 E2B (90.1) and MobileLLM-R2 (91.9).
- **MATH-500:** our clean 58.4 is below every published general value (Qwen
  67.8, Gemma 77.4, MobileLLM 91.0, MiniCPM5 94.6) and below the math
  specialists (DeepSeek-R1-Distill 83.9, Sarvam-30B 97.0). Because the protocols
  differ, this is a flag for a future matched run, not a settled loss.
- **IFEval:** our clean 79.11 is close to Qwen3.5-2B's published 78.6 and above
  Gemma 4 E2B (31.4), Param2 (34.05), and Krutrim-2 (73.0); below LFM3-1.7B
  (96.66) and MiniCPM5-2B (86.7).
- **IFBench:** our clean 36.0 loose is above Gemma 4 E2B (25.7) but below
  Qwen3.5-2B (41.3), LFM3-1.7B (73.03), Granite 4.2 3B (74.33), Nanbeige4.2-3B
  (54.6), and MiniCPM5-2B (66.3).
- **BFCL:** our 82.19 is BFCL v3 multiple/parallel/irrelevance, not BFCL v4
  overall. It is not comparable to the published v4 numbers and is not used as a
  comparison.
- **Indic:** our clean 7-language results are MILU 51.84, ARC-Indic 71.30,
  Belebele 75.70, Indic-ARC-Challenge 84.36, Indic-AIME-2026 9.52,
  Indic-HumanEval 61.50, and Indic-MBPP 50.47 (Shard B only). The baseline
  Indic run is still in progress; the only landed cell is ARC-Indic Shard B,
  75.74 vs our 70.23 (provisional). The other baseline cells are pending.

### Dhīr (ZenteiQ) comparison

ZenteiQ's Dhīr 2B (2.03B dense) and Dhīr 5B MoE (5.09B total / 1.79B active)
are the closest published Indic models. Their card reports MILU 41.6 (5B),
Belebele 60.1 (5B) / 53.6 (2B), IFEval strict 70.6 / 70.4, GSM8K 70.8 / 61.3,
and BFCL v3 AST 76.3 / 72.4.

Our clean numbers are MILU 51.84, Belebele 75.70, IFEval strict 79.11, GSM8K
83.02, BFCL v3 multiple/parallel/irrelevance 82.19, Indic-ARC-Challenge 84.36,
Indic-AIME-2026 9.52, Indic-HumanEval 61.50, and Indic-MBPP 50.47 (Shard B
only). On every benchmark both sides report, our clean number is higher, but
the protocols are not matched: our MILU is 7-language 5-shot generation, our
Belebele is 7-language 0-shot, and our BFCL category set differs from Dhīr's
AST checker. These are encouraging, not settled wins.

Correction to my earlier note: **84.36 is real**, but it is
**Indic-ARC-Challenge**, not ARC-Indic. Our clean ARC-Indic is 71.30. The two
are separate benchmarks and must not be merged in the deck. The BFCL correction
stands: our clean BFCL is **82.19**, not 88.0–90.5; the higher figures are not
in the clean artifacts and need a subset label if they are used.

The baseline Indic run is still in progress. Only ARC-Indic Shard B has landed:
**75.74 vs our 70.23**, a provisional 5.51-point regression on that cell. The
other baseline cells (ARC-Indic Shard A, Belebele A/B, MILU A/B) are pending.
Do not treat the regression as final, and do not describe the Indic result as a
clean sweep.

The memory claim also needs care. The released OPD checkpoint is BF16 (3.4 GB).
The "under 400 MB via 1.58-bit ternary weights" figure belongs to the planned
Terminus ternary-QAT path, not to this release; `spark_paper/PAPER_COMPLETION.md`
explicitly says the Spark-derived model does not claim ternary QAT. Do not put
the 400 MB figure next to Dhīr's 1.21 GB 4-bit footprint unless a ternary export
is produced and measured.

The rerun spec in `external/rerun_specs.json` is retained for future work but
was not executed. No GPU was launched, and no training or H100 is involved.

## Checkpoint and legacy evidence

See `CHECKPOINT_AUDIT.json` for the tensor audit and `LEGACY_RESULTS.md` for the
assisted-run limitations and the historical frozen-gate evidence.
