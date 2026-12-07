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
| No complete paired results yet | — | — | — | — | — |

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
