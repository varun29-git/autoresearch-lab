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

## External comparison (published context)

Published numbers for the comparison set are collected in
`external/EXTERNAL_BENCHMARKS.json` and rendered in
`external/EXTERNAL_TABLES.md`. They are context, not matched-harness results:
vendor protocols differ, and two third-party tables disagree by up to 18 points
on the same model and benchmark (Qwen3.5-2B MATH-500: 67.8 vs 85.8). Every row
is traceable to a fetched model card; eight claims that could not be traced were
excluded and are listed in the manifest.

What the published context supports:

- **GSM8K:** our 83.02 is above Qwen3.5-2B (76.2), Param2 (57.32), Krutrim-2
  (71.0), and BharatGPT-3B (31.4), but below Gemma 4 E2B (90.1) and
  MobileLLM-R2 (91.9).
- **MATH-500:** our 58.4 is below every general model that publishes a number
  (Qwen 67.8, Gemma 77.4, MobileLLM 91.0, MiniCPM5 94.6) and below the math
  specialists (DeepSeek-R1-Distill 83.9, Sarvam-30B 97.0). This is a real loss,
  not a protocol artifact.
- **IFEval:** our 79.11 is narrowly above Qwen3.5-2B (78.6) and clearly above
  Gemma 4 E2B (31.4), Param2 (34.05), and Krutrim-2 (73.0), but below LFM3-1.7B
  (96.66) and MiniCPM5-2B (86.7).
- **IFBench:** our 36.0 loose is above Gemma 4 E2B (25.7) but below Qwen3.5-2B
  (41.3), LFM3-1.7B (73.03), Granite 4.2 3B (74.33), Nanbeige4.2-3B (54.6), and
  MiniCPM5-2B (66.3).
- **BFCL:** our 82.19 is BFCL v3 multiple/parallel/irrelevance, not BFCL v4
  overall. It is not comparable to the published v4 numbers and is not used as a
  win.
- **Indic:** our MILU 51.84 and ARC-Indic 71.30 are below the larger upper
  bounds (Sarvam-30B MILU 76.8, Gnani 78.74, Param2 ARC-Indic 90.1). We beat
  Param2, Krutrim-2, and BharatGPT-3B on GSM8K and IFEval. No vendor in this set
  publishes Belebele, so that comparison is ours alone.

Matched-harness reruns are required before any of these become claims. The
machine-readable spec is `external/rerun_specs.json`; `external/plan_rerun.py`
validates it and prints dry-run commands. Of 77 model-task runs, 16 are ready on
one A10G, 20 need vLLM architecture verification, 15 need a BFCL or
completion-style adapter, 3 need INT4, 9 need 4x A10G, and 14 are blocked on
gated HF repos. Sarvam-M and IndicGemma have no published benchmark table, so
they appear only in the rerun spec. No GPU has been launched for that plan; the
human authorizes paid evaluation instances, and no training or H100 is involved.

## Checkpoint and legacy evidence

See `CHECKPOINT_AUDIT.json` for the tensor audit and `LEGACY_RESULTS.md` for the
assisted-run limitations and the historical frozen-gate evidence.
