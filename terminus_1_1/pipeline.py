"""Joint rollout-group assembly, selective RL records, and CRR attribution.

This module is sampler- and trainer-agnostic. It operates on exact Trajectory
and CounterfactualBranch records and never turns unavailable evidence into a
negative reward.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

from .objectives import rloo_advantages
from .policy import cell_key, normalization_cell
from .schemas import (CHEAT, INVALID_ENV, INVALID_VERIFIER, MODEL_FAIL,
                      VERIFIED_PASS, Trajectory)


def task_cell(task):
    return cell_key(dict(domain=task.domain, lang=task.lang,
                         mode=task.mode, family=task.family))


def validate_group(trajectories):
    if not isinstance(trajectories, (list, tuple)) or len(trajectories) < 2:
        raise ValueError("a complete multi-rollout group is required")
    for trajectory in trajectories:
        if not isinstance(trajectory, Trajectory):
            raise ValueError("Trajectory records required")
        trajectory.validate()
        if not trajectory.decisions:
            raise ValueError("policy groups require at least one certified action per rollout")
    cells = {task_cell(trajectory.task) for trajectory in trajectories}
    identities = {trajectory.task.id for trajectory in trajectories}
    if len(cells) != 1 or len(identities) != 1:
        raise ValueError("rollout group must share one task and capability cell")
    return cells.pop()


def group_outcome(trajectories):
    """Whole-group censoring prevents selective baseline/reward renormalization."""
    cell = validate_group(trajectories)
    outcomes = [trajectory.outcome for trajectory in trajectories]
    invalid = any(outcome in (INVALID_ENV, INVALID_VERIFIER) for outcome in outcomes)
    rewards = None if invalid else [trajectory.reward for trajectory in trajectories]
    eligible = [not invalid] * len(trajectories)
    return dict(cell=cell, invalid=invalid, outcomes=outcomes,
                rewards=rewards, eligible=eligible,
                status="INVALID_GROUP" if invalid else "MEASURED")


def group_policy_records(trajectories, *, use_rloo=True, max_decisions=None):
    """Apply one terminal-return advantage to eligible realized decisions.

    All-correct/all-wrong groups are retained for diagnostics but produce no
    policy-gradient records. A model-caused unfinished or invalid decision must
    be filtered by its rollout admission before constructing the trajectory.
    """
    summary = group_outcome(trajectories)
    if summary["invalid"]:
        return [], dict(summary, advantages=None, records=0, reason="invalid_measurement")
    rewards, eligible = summary["rewards"], summary["eligible"]
    advantages, keep = rloo_advantages(rewards, eligible) if use_rloo else (None, None)
    if not use_rloo:
        from .policy import cell_center
        advantages, keep = cell_center(rewards, eligible)
    records = []
    counts = []
    for trajectory, advantage, use in zip(trajectories, advantages, keep):
        decisions = trajectory.decisions if max_decisions is None else trajectory.decisions[:max_decisions]
        if not use:
            counts.append(0)
            continue
        for decision in decisions:
            if (decision.metadata.get("eos_finished") is not True
                    or decision.metadata.get("structured_action_valid") is not True):
                raise ValueError("uncertified decision cannot enter policy loss")
            if decision.metadata.get("crr") is True:
                continue
            records.append(decision.training_record(advantage))
        counts.append(len(decisions))
    return records, dict(summary, advantages=advantages, keep=keep,
                         decisions_per_rollout=counts, records=len(records),
                         zero_variance=not any(keep))


def merge_crr_records(trajectories, branches, *, episode_advantage=True):
    """Use CRR on selected realized decisions and centered credit elsewhere.

    The alternative is evidence for the return contrast, not a supervised chosen
    trajectory. Multiple branches for one realized decision are rejected rather
    than silently averaged with different estimands.
    """
    realized = {id(decision): (trajectory, decision)
                for trajectory in trajectories for decision in trajectory.decisions}
    selected = {}
    for branch in branches:
        branch.validate()
        identity = id(branch.realized)
        if identity not in realized or identity in selected:
            raise ValueError("CRR must identify exactly one realized decision in the group")
        selected[identity] = branch
    output, summary = [], group_outcome(trajectories)
    if summary["invalid"]:
        return [], dict(summary, records=0, crr_decisions=0,
                        reason="invalid_measurement")
    advantages, keep = rloo_advantages(summary["rewards"], summary["eligible"])
    ordinary = 0
    crr_count = 0
    for trajectory, advantage, use in zip(trajectories, advantages, keep):
        for decision in trajectory.decisions:
            if (decision.metadata.get("eos_finished") is not True
                    or decision.metadata.get("structured_action_valid") is not True):
                raise ValueError("uncertified decision cannot enter CRR policy loss")
            identity = id(decision)
            if identity in selected:
                record = decision.training_record(selected[identity].advantage)
                record["credit"] = "CRR_REALIZED_MINUS_COUNTERFACTUAL"
                output.append(record)
                crr_count += 1
            elif use:
                record = decision.training_record(advantage)
                record["credit"] = "RLOO_TERMINAL_RETURN"
                output.append(record)
                ordinary += 1
    summary.update(records=len(output), crr_decisions=crr_count,
                   ordinary_records=ordinary, advantages=advantages,
                   keep=keep, zero_variance=not any(keep))
    return output, summary


@dataclass(frozen=True)
class OutcomeBudget:
    """Separate generation, verification, counterfactual, and training cost."""
    sampled_tokens: int = 0
    prefill_tokens: int = 0
    counterfactual_tokens: int = 0
    sandbox_seconds: float = 0.0
    wall_seconds: float = 0.0
    snapshot_seconds: float = 0.0
    train_seconds: float = 0.0

    def validate(self):
        for name in self.__dataclass_fields__:
            value = getattr(self, name)
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value < 0):
                raise ValueError("invalid campaign cost: " + name)
        return self

    def __add__(self, other):
        if not isinstance(other, OutcomeBudget):
            raise TypeError("OutcomeBudget required")
        return OutcomeBudget(**{name: getattr(self, name) + getattr(other, name)
                                for name in self.__dataclass_fields__}).validate()

    def as_dict(self):
        self.validate()
        return {name: getattr(self, name) for name in self.__dataclass_fields__}
