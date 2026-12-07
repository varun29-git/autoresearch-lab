"""Versioned records and strict integrity rules for post-training evidence.

The schemas distinguish model failure from invalid measurement. Privileged
patches/tests are metadata only and are never rendered into student prompts.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from copy import deepcopy
import hashlib
import json
import math
from typing import Any

from .policy import DOMAINS, LANGS, MODES, canonical

VERIFIED_PASS = "VERIFIED_PASS"
MODEL_FAIL = "MODEL_FAIL"
CHEAT = "CHEAT"
INVALID_ENV = "INVALID_ENV"
INVALID_VERIFIER = "INVALID_VERIFIER"
OUTCOMES = (VERIFIED_PASS, MODEL_FAIL, CHEAT, INVALID_ENV, INVALID_VERIFIER)


def digest(value) -> str:
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def _string(value, name, optional=False):
    if optional and value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError("nonempty string required: " + name)
    if any(ord(c) < 32 for c in value):
        raise ValueError("control characters rejected: " + name)
    return value


def _ids(value, name):
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError("nonempty token ID list required: " + name)
    if any(type(i) is not int or i < 0 for i in value):
        raise ValueError("nonnegative integer token IDs required: " + name)
    return list(value)


def _spans(value, size, name="loss_spans"):
    if not isinstance(value, (list, tuple)):
        raise ValueError("span list required: " + name)
    result = []
    previous = 0
    for span in value:
        if (not isinstance(span, (list, tuple)) or len(span) != 2
                or any(type(x) is not int for x in span)):
            raise ValueError("integer [start,end] spans required: " + name)
        lo, hi = span
        if not 0 <= lo < hi <= size or lo < previous:
            raise ValueError("ordered nonoverlapping spans required: " + name)
        result.append([lo, hi])
        previous = hi
    return result


def _finite(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("finite numeric value required: " + name)
    return float(value)


@dataclass(frozen=True)
class TaskSpec:
    id: str
    family: str
    domain: str
    lang: str
    mode: str
    source: str
    revision: str
    commit: str
    image_digest: str
    license: str
    f2p: tuple[str, ...]
    p2p: tuple[str, ...]
    test_command: str
    gold_sha256: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self):
        for name in ("id", "family", "source", "revision", "commit", "image_digest", "license", "test_command", "gold_sha256"):
            _string(getattr(self, name), "task." + name)
        if self.domain not in DOMAINS:
            raise ValueError("unknown task domain: " + self.domain)
        if self.lang not in LANGS or self.mode not in MODES:
            raise ValueError("unknown task language or thinking mode")
        if not self.f2p or any(not isinstance(test, str) or not test.strip() for test in self.f2p):
            raise ValueError("nonempty intended fail-to-pass test IDs required")
        if any(not isinstance(test, str) or not test.strip() for test in self.p2p):
            raise ValueError("invalid pass-to-pass test IDs")
        if set(self.f2p) & set(self.p2p):
            raise ValueError("F2P and P2P test IDs overlap")
        if len(self.gold_sha256) != 64 or any(c not in "0123456789abcdef" for c in self.gold_sha256):
            raise ValueError("gold hash must be SHA256")
        if not isinstance(self.metadata, dict):
            raise ValueError("task metadata must be a mapping")
        return self


@dataclass(frozen=True)
class Snapshot:
    environment_digest: str
    working_diff: str
    schema_version: str
    schema_digest: str
    state: dict[str, Any]
    restore_verified: bool | None
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate_content(self):
        for name in ("environment_digest", "schema_version", "schema_digest"):
            _string(getattr(self, name), "snapshot." + name)
        for name in ("environment_digest", "schema_digest"):
            value = getattr(self, name)
            if len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
                raise ValueError("snapshot digest must be SHA256: " + name)
        if not isinstance(self.working_diff, str):
            raise ValueError("working diff must be text, possibly empty")
        if not isinstance(self.state, dict) or not isinstance(self.metadata, dict):
            raise ValueError("snapshot state and metadata must be mappings")
        canonical(self.state)
        canonical(self.metadata)
        if self.restore_verified not in (True, False, None):
            raise ValueError("snapshot restoration state must be true, false, or unknown")
        if digest(self.state) != self.environment_digest:
            raise ValueError("snapshot content does not match environment digest")
        if self.restore_verified is True:
            _string(self.metadata.get("replay_certificate"), "snapshot.replay_certificate")
        return self

    def validate(self):
        self.validate_content()
        if self.restore_verified is not True:
            raise ValueError("snapshot has no independent verified restoration certificate")
        return self


@dataclass(frozen=True)
class Decision:
    prompt_ids: tuple[int, ...]
    action_ids: tuple[int, ...]
    logp: tuple[float, ...]
    loss_spans: tuple[tuple[int, int], ...]
    snapshot: Snapshot
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self):
        _ids(self.prompt_ids, "decision.prompt_ids")
        _ids(self.action_ids, "decision.action_ids")
        if len(self.logp) != len(self.action_ids):
            raise ValueError("sampled logprob/action alignment mismatch")
        if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x)
               for x in self.logp):
            raise ValueError("nonfinite or nonnumeric sampled logprob")
        self.snapshot.validate()
        size = len(self.prompt_ids) + len(self.action_ids)
        spans = _spans(self.loss_spans, size, "decision.loss_spans")
        if not spans or any(lo < len(self.prompt_ids) for lo, _ in spans):
            raise ValueError("decision loss must target only sampled assistant tokens")
        if not isinstance(self.metadata, dict):
            raise ValueError("decision metadata must be a mapping")
        cell = self.metadata.get("capability_cell")
        if (not isinstance(cell, tuple) or len(cell) != 4
                or cell[0] not in DOMAINS or cell[1] not in LANGS or cell[2] not in MODES
                or not isinstance(cell[3], str) or not cell[3].strip()):
            raise ValueError("decision needs a valid capability_cell")
        return self

    @property
    def ids(self):
        return list(self.prompt_ids) + list(self.action_ids)

    def training_record(self, advantage=0.0):
        self.validate()
        _finite(advantage, "advantage")
        start = len(self.prompt_ids)
        selected_logp = [self.logp[index - start]
                         for lo, hi in self.loss_spans for index in range(lo, hi)]
        forced_indices = self.metadata.get("forced_indices", [])
        forced = [index - start in forced_indices for lo, hi in self.loss_spans
                  for index in range(lo, hi)]
        return dict(ids=self.ids, loss_spans=[list(x) for x in self.loss_spans],
                    logp=selected_logp, advantage=float(advantage), forced=forced,
                    capability_cell=self.metadata["capability_cell"])


@dataclass(frozen=True)
class Trajectory:
    task: TaskSpec
    decisions: tuple[Decision, ...]
    outcome: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self):
        self.task.validate()
        if self.outcome not in OUTCOMES:
            raise ValueError("unknown trajectory outcome: " + self.outcome)
        if not isinstance(self.decisions, tuple):
            raise ValueError("trajectory decisions must be an immutable tuple")
        for decision in self.decisions:
            decision.validate()
        if not isinstance(self.metadata, dict):
            raise ValueError("trajectory metadata must be a mapping")
        return self

    @property
    def reward(self):
        if self.outcome == VERIFIED_PASS:
            return 1.0
        if self.outcome in (MODEL_FAIL, CHEAT):
            return 0.0
        return None


@dataclass(frozen=True)
class CounterfactualBranch:
    snapshot: Snapshot
    realized: Decision
    alternative: Decision
    realized_return: float
    alternative_return: float
    proposal_type: str
    proposal_probability: float | None = None

    def validate(self):
        self.snapshot.validate()
        if self.realized.snapshot.environment_digest != self.alternative.snapshot.environment_digest:
            raise ValueError("counterfactual actions do not share a restored state")
        if self.realized.snapshot.environment_digest != self.snapshot.environment_digest:
            raise ValueError("counterfactual snapshot identity changed")
        if self.realized.action_ids == self.alternative.action_ids:
            raise ValueError("counterfactual must choose a different action")
        if self.realized.prompt_ids != self.alternative.prompt_ids:
            raise ValueError("counterfactual visible prefix changed")
        self.realized.validate()
        self.alternative.validate()
        _finite(self.realized_return, "realized_return")
        _finite(self.alternative_return, "alternative_return")
        if self.proposal_type not in ("current_policy", "reference_repair", "privileged_repair"):
            raise ValueError("unknown counterfactual proposal type")
        if self.proposal_probability is not None:
            _finite(self.proposal_probability, "proposal_probability")
            if not 0 < self.proposal_probability <= 1:
                raise ValueError("proposal probability must be in (0,1]")
        return self

    @property
    def advantage(self):
        return float(self.realized_return) - float(self.alternative_return)


@dataclass(frozen=True)
class TestVerdict:
    test_id: str
    passed: bool
    skipped: bool = False
    detail: str = ""

    def validate(self):
        _string(self.test_id, "verdict.test_id")
        if not isinstance(self.passed, bool) or not isinstance(self.skipped, bool):
            raise ValueError("verdict flags must be boolean")
        if self.skipped and self.passed:
            raise ValueError("a required test cannot both pass and skip")
        return self


@dataclass(frozen=True)
class ControlResults:
    base_failed_f2p: tuple[str, ...]
    base_passed_p2p: tuple[str, ...]
    gold_passed: tuple[str, ...]
    noop_failed_f2p: tuple[str, ...]
    negative_failed: tuple[str, ...]
    alternative_passed: bool
    repeated_gold_passes: int

    def validate(self):
        if not self.base_failed_f2p or not self.gold_passed or not self.noop_failed_f2p:
            raise ValueError("base, gold and no-op control verdicts required")
        for name in ("base_failed_f2p", "gold_passed", "noop_failed_f2p", "negative_failed"):
            values = getattr(self, name)
            if (not isinstance(values, tuple) or len(set(values)) != len(values)
                    or any(not isinstance(value, str) or not value.strip() for value in values)):
                raise ValueError("unique nonempty test IDs required: " + name)
        if not self.negative_failed:
            raise ValueError("negative/mutation controls required")
        if not isinstance(self.alternative_passed, bool):
            raise ValueError("alternative solution verdict must be boolean")
        if type(self.repeated_gold_passes) is not int or self.repeated_gold_passes != 3:
            raise ValueError("gold must pass three fresh runs")
        return self


def from_dict(cls, value):
    if not isinstance(value, dict):
        raise ValueError("record must be a mapping")
    if cls is TaskSpec:
        return TaskSpec(**dict(value, f2p=tuple(value["f2p"]), p2p=tuple(value["p2p"]))).validate()
    if cls is Snapshot:
        return Snapshot(**value).validate()
    if cls is Decision:
        value = dict(value, snapshot=from_dict(Snapshot, value["snapshot"]))
        value["prompt_ids"] = tuple(value["prompt_ids"])
        value["action_ids"] = tuple(value["action_ids"])
        value["logp"] = tuple(value["logp"])
        value["loss_spans"] = tuple(tuple(span) for span in value["loss_spans"])
        metadata = dict(value.get("metadata", {}))
        if "capability_cell" in metadata:
            metadata["capability_cell"] = tuple(metadata["capability_cell"])
        value["metadata"] = metadata
        return Decision(**value).validate()
    if cls is Trajectory:
        value = dict(value, task=from_dict(TaskSpec, value["task"]),
                     decisions=tuple(from_dict(Decision, row) for row in value["decisions"]))
        value["task"] = TaskSpec(**{**asdict(value["task"]),
                                   "f2p": tuple(value["task"].f2p),
                                   "p2p": tuple(value["task"].p2p)})
        return Trajectory(**value).validate()
    if cls is CounterfactualBranch:
        return CounterfactualBranch(**dict(value,
            snapshot=from_dict(Snapshot, value["snapshot"]),
            realized=from_dict(Decision, value["realized"]),
            alternative=from_dict(Decision, value["alternative"]))).validate()
    if cls is TestVerdict:
        return TestVerdict(**value).validate()
    if cls is ControlResults:
        return ControlResults(**{key: tuple(item) if key in
            ("base_failed_f2p", "base_passed_p2p", "gold_passed", "noop_failed_f2p", "negative_failed")
            else item for key, item in value.items()}).validate()
    raise ValueError("unknown schema class")


def to_dict(value):
    return asdict(value)
