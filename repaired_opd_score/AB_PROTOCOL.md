# Clean AntiDoom A/B protocol

## Scope

Evaluation only. No training, no H100, no model or tokenizer mutation. The
baseline is the original tied-head OPD export; the release is the selected
AntiDoom-repaired untied-head export. Model and tokenizer SHA256 values are
verified in every VM.

## Primary endpoint

Natural completion is primary. A generation is naturally complete only when
vLLM reports `finish_reason=stop` and the final generated token is EOS. A
second, less strict completion field retains vLLM's stop flag. Every benchmark
row remains in the denominator.

Raw answer extraction is retained as a diagnostic. Stop-gated correctness is
raw correctness AND natural vLLM completion. Unfinished generations are never
counted as successful completed answers.

## Prohibited interventions

No forced `</think>`, no repetition detector, no continuation into a second
answer phase, no hidden cap override, no dropping unfinished rows, and no
resume under a changed protocol.

## Prompt and decoding

All tasks use the checkpoint's own chat template, thinking enabled and
reasoning effort high. Greedy tasks use temperature 0 and top_p 1. Sampled MATH
uses temperature 1.0, top_p 0.95, four independent draws on the first 100
MATH-500 problems, with seeds derived from dataset row and sample IDs.

MATH-500 uses a 32,768-token context. Other primary thinking-heavy tasks use
16,384. Code uses the established 8,192 budget. The effective cap is always
min(requested cap, context - prompt tokens - 1).

## Coverage

Tier 1 pairs repaired and baseline checkpoints on MATH-500, full GSM8K,
IFEval, IFBench, sampled MATH and official BFCL AST scoring. Indic coverage
uses MILU, ARC-Challenge-Indic and Belebele across exactly hi, bn, ta, te, mr,
gu, kn. Missing cells fail the run rather than silently reducing a mean.

The old MILU/ARC/Belebele jobs are invalid because the previous thinking
runner filtered them out. Old BFCL-extra runs are invalid because they selected
zero rows and crashed. They are excluded from this A/B.

## BFCL

Native Spark tool calls are parsed into official BFCL representation and
scored by the official AST checker vendored in `vendor/bfcl_ast_checker.py`.
The checker source SHA256 is
`2aae7a68461a8f76c0be3894c8901b66b56967a1989d3ab066051e3fb97f1538`.
The dataset repository and any available revision are recorded. This is an
official-checker evaluation with native prompting, not a claim of complete
leaderboard reproduction.

## Statistical analysis

`analyze_ab.py` pairs rows and samples by stable IDs. It reports transition
matrices, McNemar tests for correctness, bootstrap intervals for completion,
cap and token-length deltas, and both raw and stop-gated rates. Conclusions
are marked proved, directional/inconclusive or disproved based on these
results, not on aggregate accuracy alone.

## Legacy results

The earlier assisted runs remain preserved but are labeled legacy-assisted.
Their forced-closure, repetition-assisted and unfinished-extraction rates are
not used as evidence of natural completion. Incomplete and no-op runs are
explicitly excluded.
