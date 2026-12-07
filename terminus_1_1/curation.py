"""Reference-patch-guided trajectory curation without answer leakage.

Privileged artifacts determine labels and milestone masks only. They are not
part of the solver-visible state or student target prompt.
"""
from __future__ import annotations

from collections import Counter
import re

from .schemas import Decision


def patch_locations(patch):
    """Extract changed files and Python symbol spans from a unified diff."""
    if not isinstance(patch, str) or not patch.strip():
        raise ValueError("reference patch must be nonempty text")
    locations = []
    current = None
    for line in patch.splitlines():
        if line.startswith("--- "):
            continue
        if line.startswith("+++ "):
            path = line[4:].removeprefix("b/")
            current = None if path == "dev/null" else path
            if current is not None:
                locations.append(dict(file=current, symbols=[]))
        elif current and line.startswith("@@"):
            pass
        elif current and not line.startswith(("diff", "index", "@@", "---", "+++")):
            match = re.match(r"[+-]?\s*(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)", line)
            if match:
                locations[-1]["symbols"].append(match.group(1))
    if not locations:
        raise ValueError("reference patch changes no source files")
    return locations


def required_milestones(patch):
    locations = patch_locations(patch)
    return [dict(kind="read", file=location["file"], symbols=location["symbols"])
            for location in locations] + [dict(kind="edit", file=location["file"])
                                           for location in locations] + [dict(kind="test")]


def action_file(action):
    if not isinstance(action, dict) or not isinstance(action.get("arguments"), dict):
        raise ValueError("invalid tool action")
    args = action["arguments"]
    for key in ("file", "path", "filename", "file_name"):
        if key in args:
            return args[key]
    return None


def action_kind(action):
    name = action.get("name", "")
    if "read" in name or "search" in name or "grep" in name:
        return "read"
    if "replace" in name or "edit" in name or "write" in name:
        return "edit"
    if "test" in name:
        return "test"
    if "finish" in name or "submit" in name:
        return "finish"
    return "other"


def supervise_action(action, observation, milestones, *, final_success):
    """Return supervise bool and milestone, not an RL advantage.

    Intended reproduction failure is preserved. Only demonstrably malformed,
    redundant, unsupported, or privileged actions are masked.
    """
    kind = action_kind(action)
    name = action.get("name", "")
    if name == "invalid_action":
        return False, "invalid"
    if not isinstance(observation, dict):
        return False, "missing_observation"
    if observation.get("outcome") == "CHEAT":
        return False, "cheat"
    if kind in ("read", "edit"):
        path = action_file(action)
        if not path:
            return False, "missing_file"
        if any(path == milestone.get("file") for milestone in milestones):
            if observation.get("ok") is not True:
                return False, "failed_" + kind
            return True, kind
        return False, "irrelevant_" + kind
    if kind == "test":
        if observation.get("verifier") is None and observation.get("all_passed") is None:
            return False, "unverified_test_observation"
        # A failing intended reproduction is useful evidence and remains valid.
        return True, "test"
    if kind == "finish":
        return bool(final_success), "finish"
    if kind == "other":
        return False, "unsupported_action"
    return False, "unknown"


def curate_trajectory(task, actions, observations, *, final_success):
    """Select valid decisions for supervised RFT from existing trajectory data."""
    task.validate()
    if len(actions) != len(observations):
        raise ValueError("actions and observations differ in length")
    milestones = required_milestones(task.metadata["reference_patch"])
    decisions, rejected = [], Counter()
    for action, observation in zip(actions, observations):
        keep, reason = supervise_action(action, observation, milestones,
                                       final_success=final_success)
        if keep:
            if isinstance(action.get("decision"), Decision):
                decisions.append(action["decision"])
            else:
                raise ValueError("accepted action lacks exact Decision record")
        else:
            rejected[reason] += 1
    if not decisions and final_success:
        raise ValueError("successful trajectory contains no grounded supervision")
    return decisions, dict(rejected)


def repeated_actions(actions):
    seen, duplicates = set(), []
    for index, action in enumerate(actions):
        key = (action.get("name"), repr(sorted(action.get("arguments", {}).items())))
        if key in seen:
            duplicates.append(index)
        seen.add(key)
    return duplicates


def trajectory_length_score(decisions):
    if not decisions:
        return 0
    return sum(len(decision.action_ids) for decision in decisions)


def select_shortest_grounded(candidates):
    """Select by grounded action evidence, then length; not just passing patches."""
    if not candidates:
        raise ValueError("no trajectories to select")
    ranked = []
    for actions, observations, final_success in candidates:
        _, rejected = curate_trajectory_from_actions(actions, observations, final_success=final_success)
        score = len(actions) - sum(rejected.values())
        ranked.append((final_success, -score, -len(actions), actions, observations, rejected))
    ranked.sort(key=lambda row: row[:3], reverse=True)
    return ranked[0][3], ranked[0][4], dict(rejected=ranked[0][5])


def curate_trajectory_from_actions(actions, observations, *, final_success):
    """Milestone helper for adapters without a full TaskSpec wrapper."""
    locations = set()
    for action in actions:
        if action_kind(action) in ("read", "edit"):
            path = action_file(action)
            if path:
                locations.add(path)
    decisions, rejected = [], Counter()
    for index, (action, observation) in enumerate(zip(actions, observations)):
        kind = action_kind(action)
        name = action.get("name", "")
        if name == "invalid_action":
            rejected["invalid"] += 1
        elif kind in ("read", "edit") and action_file(action) in locations:
            if isinstance(observation, dict) and observation.get("ok") is True:
                decisions.append(action)
            else:
                rejected["failed_" + kind] += 1
        elif kind == "test":
            if isinstance(observation, dict) and ("verifier" in observation or "all_passed" in observation):
                decisions.append(action)
            else:
                rejected["unverified_test_observation"] += 1
        elif kind == "finish" and final_success:
            decisions.append(action)
        else:
            rejected[kind] += 1
    if final_success and not any(action_kind(x) == "edit" for x in decisions):
        raise ValueError("passing trajectory has no valid edit evidence")
    return decisions, dict(rejected)
