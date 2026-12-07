# Legacy result classification

The original campaign is preserved for diagnosis only. It is not mixed into the
clean A/B verdict.

## Legacy-assisted

These results contain one or more interventions: forced `</think>`, repetition
termination, continuation into an answer phase, or answer extraction from an
unfinished trace.

- MMLU-Indic / MMLU-Pro-Indic: zero-shot, two-stage generation with forced
  closure and repetition detection. Exact forced-close and repetition-stop
  counts were not persisted and are therefore unknown.
- GSM8K / Indic GSM8K: raw answer extraction with forced-closure-capable
  thinking path. Full repaired English GSM8K is 83.78%; the clean rerun is the
  only valid comparison with the paired baseline.
- MATH-500 greedy 32K: raw 59.2%, stop-gated 56.4%; 14 capped rows contributed
  raw correct answers.
- IFEval: raw strict 48.06%, stop-gated strict 30.50% at the legacy cap.
- IFBench: raw strict 25.0%, stop-gated strict 10.0% at 4K.
- GPQA-Diamond: the reported 27.27% uses only 22 closed rows; all-row score is
  6/198 = 3.03% and is not a valid headline accuracy.
- Sampled MATH: repaired 100 x 4 and baseline 200 x 1 use different subsets
  and sample counts and are not a paired comparison.

## Invalid / not run

- `indic-nlu-a`, `indic-nlu-b`, `belebele-a`, `belebele-b`: no examples were
  evaluated because the thinking task filter only accepted MMLU tasks.
- `bfcl-extra`, `bfcl-extra-baseline`: `BFCL_LIMIT=0` selected zero examples;
  the empty-summary code crashed. These runs have no BFCL score.
- `reasoning-a` first attempt and `reasoning-b` first attempt: crashed on a
  missing `lm_eval` dependency; partial artifacts are not complete suites.

## Historical release evidence

The frozen release gate remains useful but narrow evidence: on its independent
80-prompt confirmation set, loops fell 16 to 1, cap failures 21 to 4, and valid
completions increased 47 to 56. It is not a production-quality claim and does
not replace the clean paired benchmark.

## Checkpoint audit

The released input embedding is bit-identical to the baseline embedding. The
released head has two substantive vocabulary-row changes: token 104 (`{`) and
token 11587 (```), with the remaining differences at BF16 rounding scale.
Recovering the intermediate untied-head checkpoint is required to attribute
these changes to the final format FTPO stage specifically.
