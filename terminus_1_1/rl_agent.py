"""GiGPO-compatible anchors and CRR planning, with explicit state semantics."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math

from .objectives import counterfactual_advantage, rloo_advantages
from .schemas import CounterfactualBranch


def anchor_key(decision):
    """Exact, versioned full-state anchor, not observation text similarity."""
    snapshot = decision.snapshot
    return snapshot.schema_version, snapshot.schema_digest, snapshot.environment_digest


def anchor_groups(decisions):
    groups = defaultdict(list)
    for index, decision in enumerate(decisions):
        groups[anchor_key(decision)].append(index)
    return [indices for indices in groups.values() if len(indices) > 1]


def anchor_step_advantages(decisions, returns, *, weight=1.0):
    """Step relative advantages; singleton groups get exactly zero.

    This mirrors GiGPO's step grouping without treating similar observations as
    identical states. Episode and step terms are correlated by construction and
    must be audited, not presented as guaranteed variance reduction.
    """
    if len(decisions) != len(returns):
        raise ValueError("decision and return counts differ")
    if not math.isfinite(weight) or not 0 <= weight <= 1:
        raise ValueError("anchor weight must be in [0,1]")
    result = [0.0] * len(decisions)
    for indices in anchor_groups(decisions):
        values = [float(returns[i]) for i in indices]
        mean = sum(values) / len(values)
        for index in indices:
            result[index] = weight * (float(returns[index]) - mean)
    return result


def joint_advantages(decisions, returns, *, episode_weight=1.0, anchor_weight=1.0):
    """Episode-centered plus exact-anchor step advantages for one initial task."""
    if not 0 <= episode_weight <= 1 or not 0 <= anchor_weight <= 1:
        raise ValueError("advantage weights must be in [0,1]")
    eligible = [True] * len(decisions)
    episode, keep = rloo_advantages(list(returns), eligible)
    step = anchor_step_advantages(decisions, returns, weight=anchor_weight)
    return [episode_weight * e + s for e, s in zip(episode, step)], keep


def select_fork_indices(decisions, *, uncertainty=None, max_forks=2):
    """Select uncertain nonterminal decisions; near-deterministic ones are skipped."""
    if not 1 <= max_forks <= 4:
        raise ValueError("counterfactual budget must be in [1,4]")
    if len(decisions) < 2:
        return []
    if uncertainty is None:
        uncertainty = [1.0] * len(decisions)
    if len(uncertainty) != len(decisions):
        raise ValueError("uncertainty and decisions differ in length")
    candidates = [(float(score), index) for index, score in enumerate(uncertainty[:-1])
                  if math.isfinite(score) and score > .4]
    candidates.sort(reverse=True)
    return [index for _, index in candidates[:max_forks]]


def build_counterfactual_branch(snapshot, realized, alternative, realized_outcome,
                                alternative_outcome, *, proposal_type="current_policy",
                                proposal_probability=None, continuation_evidence=None):
    """Construct CRR from independently measured, valid terminal outcomes."""
    from .schemas import OUTCOMES, Trajectory
    def outcome(value):
        if isinstance(value, Trajectory):
            value.validate()
            return value
        if not isinstance(value, str) or value not in OUTCOMES:
            raise ValueError("counterfactual outcome taxonomy required")
        return value
    realized_outcome, alternative_outcome = outcome(realized_outcome), outcome(alternative_outcome)
    def value(item):
        if isinstance(item, str):
            return item
        return item.outcome
    realized_name, alternative_name = value(realized_outcome), value(alternative_outcome)
    invalid = {"INVALID_ENV", "INVALID_VERIFIER"}
    if realized_name in invalid or alternative_name in invalid:
        raise ValueError("invalid counterfactual measurement cannot create an advantage")
    realized_return = {"VERIFIED_PASS": 1., "MODEL_FAIL": 0., "CHEAT": 0.}[realized_name]
    alternative_return = {"VERIFIED_PASS": 1., "MODEL_FAIL": 0., "CHEAT": 0.}[alternative_name]
    required = {"same_policy", "policy_sha256", "realized_trajectory_sha256", "alternative_trajectory_sha256"}
    if not isinstance(continuation_evidence, dict) or not required <= set(continuation_evidence):
        raise ValueError("both branches require an explicit identical continuation-policy certificate")
    if continuation_evidence["same_policy"] is not True or any(
            not isinstance(continuation_evidence[key], str) or len(continuation_evidence[key]) != 64
            for key in required - {"same_policy"}):
        raise ValueError("continuation policy and both trajectory identities must be pinned")
    branch = CounterfactualBranch(snapshot=snapshot, realized=realized, alternative=alternative,
                                  realized_return=float(realized_return),
                                  alternative_return=float(alternative_return),
                                  proposal_type=proposal_type,
                                  proposal_probability=proposal_probability)
    branch.validate()
    return branch


def crr_records(branches):
    """Attach CRR only to the selected realized decisions, not other actions."""
    records, realized_advantages = [], {}
    for branch in branches:
        branch.validate()
        advantage = counterfactual_advantage(branch.realized_return, branch.alternative_return)
        realized_advantages[id(branch.realized)] = advantage
        records.append(branch.realized)
    return [(record, realized_advantages[id(record)]) for record in records]


@dataclass(frozen=True)
class RecoveryQueue:
    capacity: int = 32
    share: float = .15

    def __post_init__(self):
        if not 1 <= self.capacity <= 256 or not 0 < self.share <= .25:
            raise ValueError("invalid recovery queue bounds")
        self._items = []

    def push(self, snapshot):
        snapshot.validate()
        self._items.append(snapshot)
        self._items = self._items[-self.capacity:]

    def sample(self, count=1):
        if type(count) is not int or not 1 <= count <= len(self._items):
            raise ValueError("insufficient recovery states")
        # Newest failures stay near-policy; deterministic external seed drives choice.
        return self._items[-count:]
