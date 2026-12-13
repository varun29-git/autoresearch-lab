"""Count outcome learning separately from formatting/repetition shaping."""
from __future__ import annotations


def code_group_signal(results):
    if len(results) < 2:
        raise ValueError('code learning requires at least two outcomes')
    if any(r.score not in (0., 1.) for r in results):
        raise ValueError('code outcome must be binary')
    if any(r.correct and r.score != 1. for r in results):
        raise ValueError('correct code requires all tests to pass')
    semantic = sum(r.score == 1. for r in results)
    correct = sum(bool(r.correct) for r in results)
    # An all-wrong group can have different shaped rewards. That does not
    # establish a successful program to reinforce. Route it to teacher repair.
    learning = 0 < correct < len(results)
    return dict(groups=1, learning_groups=int(learning),
                all_wrong_groups=int(correct == 0),
                all_correct_groups=int(correct == len(results)),
                semantic_passes=semantic, closed_correct=correct,
                candidates=len(results))
