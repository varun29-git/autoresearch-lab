"""Forced-closure frontier and evidence-gated early stopping."""
from __future__ import annotations

from .schemas import Decision


def boundary_indices(ids, tokenizer, *, start=1):
    """Semantic line boundaries before a reasoning trace closes."""
    result = []
    for index in range(start, len(ids)):
        text = tokenizer.decode(ids[:index], skip_special_tokens=False)
        if text.endswith(("\n", "\r", ".", "?", "!")):
            result.append(index)
    return result or list(range(start, len(ids)))


def closure_candidates(decision, tokenizer, close_token, *, fractions=(.25, .5, .75)):
    """Construct prefixes with the exact production closing cue appended."""
    if not decision.action_ids:
        raise ValueError("closure requires a generated reasoning prefix")
    close_ids = tokenizer.encode(close_token, add_special_tokens=False).ids
    if len(close_ids) != 1:
        raise ValueError("closing cue must be exactly one token for this repair")
    boundaries = set(boundary_indices(decision.action_ids, tokenizer))
    output = []
    for fraction in fractions:
        target = max(1, min(len(decision.action_ids) - 1, round(len(decision.action_ids) * fraction)))
        index = min(boundaries, key=lambda x: (abs(x - target), -x))
        ids = decision.action_ids[:index] + (close_ids[0],)
        output.append(Decision(prompt_ids=decision.prompt_ids, action_ids=ids,
                               logp=decision.logp[:index] + (0.0,),
                               loss_spans=((len(decision.prompt_ids),
                                           len(decision.prompt_ids) + len(ids)),),
                               snapshot=decision.snapshot,
                               metadata=dict(decision.metadata, closure_fraction=fraction)))
    for item in output:
        item.metadata["forced_indices"] = [len(item.action_ids) - 1]
    return output


def closure_frontier(full_correct, outcomes):
    """ARR/ECR from independently generated answers at fixed closure points.

    ``full_correct`` is the original full trace verdict. ``outcomes`` maps a
    fraction to a list of independently sampled answer verdicts, so a lucky
    final answer cannot be treated as guaranteed success.
    """
    if not isinstance(full_correct, bool):
        raise ValueError("full-trace correctness must be boolean")
    rows = []
    for fraction, verdicts in sorted(outcomes.items()):
        if not verdicts or any(type(v) is not bool for v in verdicts):
            raise ValueError("closure outcomes require independent verdicts")
        rate = sum(verdicts) / len(verdicts)
        rows.append(dict(fraction=fraction, answer_rate=rate,
                         accuracy_retention=rate if full_correct else None,
                         error_correction=rate if not full_correct else None,
                         samples=len(verdicts)))
    return rows


def admissible_closures(frontier, *, min_accuracy_retention=.9, min_error_correction=0.0):
    rows = []
    for row in frontier:
        arr, ecr = row["accuracy_retention"], row["error_correction"]
        if arr is not None and arr < min_accuracy_retention:
            continue
        if ecr is not None and ecr < min_error_correction:
            continue
        rows.append(row["fraction"])
    return rows


def earliest_correct_closure(decision, tokenizer, close_token, *, max_answers=4):
    """Select the earliest admissible verified closure from measured outcomes.

    This constructs a short action example; it does not assign causal negative
    credit to tokens after that point.
    """
    if not 1 <= max_answers <= 32:
        raise ValueError("closure answer budget must be in [1,32]")
    outcomes = decision.metadata.get("closure_outcomes", {})
    admissible = admissible_closures(closure_frontier(
        bool(decision.metadata.get("full_correct", False)), outcomes))
    if not admissible:
        return None
    fraction = min(admissible)
    return closure_candidates(decision, tokenizer, close_token, fractions=(fraction,))[0]
