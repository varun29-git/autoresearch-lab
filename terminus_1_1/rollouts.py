"""Exact native-decision records and independently restored counterfactuals."""
from __future__ import annotations

from copy import deepcopy

from .schemas import Decision


def decode(tokenizer, ids):
    return tokenizer.decode(list(ids), skip_special_tokens=False)


def decision_from_result(prompt_ids, result, snapshot, *, metadata=None):
    """Bind sampled IDs/logprobs to their exact *pre-action* certified state."""
    snapshot.validate()
    ids, logp = result.get("ids"), result.get("logp")
    if (not isinstance(ids, (list, tuple)) or not ids
            or not isinstance(logp, (list, tuple)) or len(ids) != len(logp)):
        raise ValueError("nonempty aligned sampler IDs/logprobs required")
    if result.get("finished") is not True:
        raise ValueError("training decisions require an EOS-terminated sample")
    decision = Decision(prompt_ids=tuple(prompt_ids), action_ids=tuple(ids),
                        logp=tuple(logp),
                        loss_spans=((len(prompt_ids), len(prompt_ids) + len(ids)),),
                        snapshot=snapshot,
                        metadata=dict(metadata or {}, eos_finished=True))
    return decision.validate()


def execute_decision(environment, decision, structured_action):
    """Execute a previously sampled decision and retain exact before/after states."""
    decision.validate()
    environment.restore(decision.snapshot)
    observation = environment.step(deepcopy(structured_action))
    after = environment.snapshot()
    return observation, after


def fork(environment, realized_decision, alternative_result, structured_action):
    """Execute a genuinely different sampled action from the same restored state.

    The alternative result is produced by the sampler at the realized decision's
    exact visible prefix. This helper does not fabricate logprobs, accept a
    capped action, or copy realized IDs into an alternative record.
    """
    realized_decision.validate()
    snapshot = realized_decision.snapshot
    alternative = decision_from_result(realized_decision.prompt_ids, alternative_result,
        snapshot, metadata=dict(realized_decision.metadata, branch="alternative"))
    if alternative.action_ids == realized_decision.action_ids:
        raise ValueError("counterfactual action must differ from the realized action")
    environment.restore(snapshot)
    observation = environment.step(deepcopy(structured_action))
    after = environment.snapshot()
    return dict(realized=realized_decision, alternative=alternative,
                observation=observation, post_action_snapshot=after,
                pre_action_snapshot=snapshot)


def recovery_forks(environment, decision, alternatives):
    """Independently restore the pre-action state for every proposed branch."""
    if not alternatives:
        raise ValueError("recovery requires at least one alternative action")
    results = []
    for alternative_result, structured_action in alternatives:
        branch = fork(environment, decision, alternative_result, structured_action)
        results.append(branch)
    environment.restore(decision.snapshot)
    return results
