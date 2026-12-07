"""Convert exact native episode logs into certified Terminus 1.1 trajectories.

Raw Spark episode logs may contain unfinished or malformed decisions for
observability. Those records are never blindly promoted into RL targets.
Production callers provide a gateway implementing ``snapshot``, ``restore`` and
``fresh`` in addition to the existing reset/step/finalize operations.
"""
from __future__ import annotations

from .environments import ReplayCertificate
from .schemas import (CHEAT, INVALID_ENV, INVALID_VERIFIER, MODEL_FAIL,
                      OUTCOMES, VERIFIED_PASS, Decision, Trajectory)
from .policy import cell_key


def convert_episode(task, raw, environment, *, decision_certificates=None):
    """Bind a native episode to certified pre-action states.

    ``raw['decisions']`` follows the existing Spark episode format: ``ids`` is
    exact prompt + sampled IDs, with one sampled loss span and aligned logprobs.
    ``raw['pre_action_snapshots']`` must be supplied by an exact-state gateway;
    the older reset/step gateway alone is insufficient for CRR admission.
    """
    if environment.task_id != task.id:
        raise ValueError("episode environment/task identity mismatch")
    raw_decisions = raw.get("decisions", [])
    snapshots = raw.get("pre_action_snapshots")
    if not isinstance(snapshots, list) or len(snapshots) != len(raw_decisions):
        raise ValueError("exact pre-action snapshots required for every raw decision")
    certificates = decision_certificates or raw.get("decision_certificates")
    if not isinstance(certificates, list) or len(certificates) != len(raw_decisions):
        raise ValueError("per-decision EOS/action certificates required")
    outcome = raw.get("outcome")
    if outcome not in OUTCOMES:
        raise ValueError("final independently measured outcome taxonomy required")
    decisions = []
    cell = cell_key(dict(domain=task.domain, lang=task.lang,
                         mode=task.mode, family=task.family))
    for index, (record, snapshot, certificate) in enumerate(zip(raw_decisions, snapshots, certificates)):
        certified = ReplayCertificate.verify(environment, snapshot)
        ids, spans, logp = record["ids"], record["loss_spans"], record["logp"]
        if len(spans) != 1:
            raise ValueError("native decision must contain one exact sampled span")
        lo, hi = spans[0]
        prompt, action = ids[:lo], ids[lo:hi]
        if len(prompt) + len(action) != len(ids) or len(logp) != len(action):
            raise ValueError("native prompt/action/logprob alignment changed")
        if certificate.get("prompt_sha256") is not None:
            from .policy import identity
            if certificate["prompt_sha256"] != identity(prompt):
                raise ValueError("certificate visible prefix changed")
        decision = Decision(prompt_ids=tuple(prompt), action_ids=tuple(action),
            logp=tuple(logp), loss_spans=((lo, hi),), snapshot=certified,
            metadata=dict(capability_cell=cell,
                eos_finished=certificate.get("eos_finished") is True,
                structured_action_valid=certificate.get("structured_action_valid") is True,
                episode_index=index))
        decision.validate()
        if decision.metadata["eos_finished"] and decision.metadata["structured_action_valid"]:
            decisions.append(decision)
    if outcome == VERIFIED_PASS and not decisions:
        raise ValueError("verified pass has no admissible sampled decisions")
    return Trajectory(task=task, decisions=tuple(decisions), outcome=outcome,
        metadata=dict(stop_reason=raw.get("stop_reason"),
                      excluded_decisions=len(raw_decisions) - len(decisions),
                      source="native_episode_adapter_v1")).validate()
