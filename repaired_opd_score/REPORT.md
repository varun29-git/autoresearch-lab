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

## Checkpoint and legacy evidence

See `CHECKPOINT_AUDIT.json` for the tensor audit and `LEGACY_RESULTS.md` for the
assisted-run limitations and the historical frozen-gate evidence.
