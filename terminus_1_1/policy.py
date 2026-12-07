"""Validated joint objective and scheduling contract for Terminus 1.1.

This is a recipe for a gated small campaign, not a promise of task quality or
hardware throughput. The recipe carries no dataset, credential, or checkpoint.
"""
from __future__ import annotations

import hashlib
import json
import math
from typing import Mapping

SCHEMA_VERSION = "terminus_1_1_recipe_v1"
DOMAINS = ("math", "repo", "agentic", "indic_retention", "general_replay")
LANGS = ("en", "hi", "bn", "ta", "te", "kn", "mr", "gu")
MODES = ("off", "low", "high")
TARGET_SHARES = dict(math=.30, repo=.25, agentic=.20, indic_retention=.15,
                     general_replay=.10)
MODE_SHARES = dict(off=.25, low=.25, high=.50)
RECIPE = dict(
    schema=SCHEMA_VERSION,
    world_size=2,
    context=32768,
    shares=TARGET_SHARES,
    mode_shares=MODE_SHARES,
    group=4,
    learning_rate=5e-7,
    warmup_updates=10,
    clip_low=.20,
    clip_high=.28,
    grad_clip=1.0,
    kl_coefficient=.005,
    replay_coefficient=.15,
    counterfactual_temperature=.7,
    counterfactuals_per_trajectory=2,
    recovery_share=.15,
    max_recovery_horizon=16,
    max_resample_waves=4,
    advantage="complete_group_rloo_without_std",
    loss="per_cell_token_mean",
    adaptive_length=True,
    length_coefficient=.03,
    length_ema=.99,
    replay_every_updates=True,
    native_fidelity_required=True,
    allow_h100=False,
    external_teacher=False,
)

PUBLIC_DATASETS = {
    "deepmath": dict(repository="zwhe99/DeepMath-103K", license="MIT",
                     fields=("question", "final_answer", "difficulty", "topic",
                             "r1_solution_1", "r1_solution_2", "r1_solution_3")),
    "dapo_math": dict(repository="BytedTsinghua-SIA/DAPO-Math-17k", license="Apache-2.0",
                      fields=("prompt", "solution")),
    # OpenMathInstruct-2 traces require separately extracted and independently
    # verified final answers; they are not admitted by the generic math adapter.
    "open_math": dict(repository="nvidia/OpenMathInstruct-2", license="CC-BY-4.0",
                      fields=("problem", "generated_solution"), admission="requires_independent_final_answer"),
    "r2e": dict(repository="R2E-Gym/R2E-Gym-Lite", license="verify_at_admission",
                fields=("repo_name", "docker_image", "commit_hash", "problem_statement",
                        "expected_output_json", "parsed_commit_content", "execution_result_content")),
    "swe_smith": dict(repository="SWE-bench/SWE-smith", license="MIT",
                      fields=("instance_id", "patch", "FAIL_TO_PASS", "PASS_TO_PASS",
                              "image_name", "repo", "problem_statement")),
    "swe_smith_trajectories": dict(repository="SWE-bench/SWE-smith-trajectories", license="MIT",
                                    fields=("messages", "instance_id", "resolved", "model", "traj_id", "patch")),
}


def canonical(value) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False)


def identity(value) -> str:
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def _positive_share(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("invalid share: " + label)
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("invalid share: " + label)
    return value


def validate_shares(values: Mapping[str, float], expected: tuple[str, ...], label: str):
    if set(values) != set(expected):
        raise ValueError("incomplete or unknown cells: " + label)
    cleaned = {key: _positive_share(values[key], f"{label}.{key}") for key in expected}
    if not math.isclose(math.fsum(cleaned.values()), 1.0, rel_tol=1e-9, abs_tol=1e-12):
        raise ValueError("shares must sum to one: " + label)
    return cleaned


def validate_recipe(value=RECIPE):
    if not isinstance(value, dict) or set(value) != set(RECIPE):
        raise ValueError("recipe fields differ from the reviewed contract")
    if value["schema"] != SCHEMA_VERSION or type(value["world_size"]) is not int or value["world_size"] != 2:
        raise ValueError("Terminus 1.1 requires exactly two declared ranks")
    validate_shares(value["shares"], DOMAINS, "domains")
    validate_shares(value["mode_shares"], MODES, "modes")
    if type(value["context"]) is not int or value["context"] not in (32768, 65536, 131072, 262144):
        raise ValueError("invalid reviewed parent context")
    integer_bounds = dict(group=(2, 16), warmup_updates=(1, 10000),
        counterfactuals_per_trajectory=(1, 4), max_recovery_horizon=(1, 64),
        max_resample_waves=(1, 8))
    for key, (low, high) in integer_bounds.items():
        if type(value[key]) is not int or not low <= value[key] <= high:
            raise ValueError("invalid integer recipe control: " + key)
    for key in ("learning_rate", "clip_low", "clip_high", "grad_clip", "kl_coefficient",
                "replay_coefficient", "counterfactual_temperature", "length_coefficient", "length_ema",
                "recovery_share"):
        number = value[key]
        if isinstance(number, bool) or not isinstance(number, (int, float)) or not math.isfinite(number) or number < 0:
            raise ValueError("invalid nonnegative hyperparameter: " + key)
    if not 0 < value["learning_rate"] <= 1e-3 or value["grad_clip"] <= 0:
        raise ValueError("learning rate and gradient clip must be positive")
    if not 0 < value["replay_coefficient"] <= 1 or not 0 < value["recovery_share"] <= .25:
        raise ValueError("replay/recovery coefficients are outside their bounds")
    if not 0 < value["clip_low"] < value["clip_high"] < 1:
        raise ValueError("invalid asymmetric clipping")
    if not 0 < value["counterfactual_temperature"] <= 2:
        raise ValueError("invalid counterfactual temperature")
    if not 0 < value["length_ema"] < 1 or value["length_coefficient"] > .1:
        raise ValueError("unsafe adaptive-length controls")
    for key in ("adaptive_length", "replay_every_updates", "native_fidelity_required"):
        if type(value[key]) is not bool:
            raise ValueError("exact boolean required: " + key)
    if not value["native_fidelity_required"] or value["allow_h100"] is not False or value["external_teacher"] is not False:
        raise ValueError("native fidelity is mandatory; H100 and external teacher paths are prohibited")
    if value["advantage"] not in ("complete_group_rloo_without_std",
                                  "cell_center_without_std", "bounded_batch_std_control"):
        raise ValueError("unknown advantage estimator")
    if value["loss"] != "per_cell_token_mean":
        raise ValueError("the reviewed joint loss is per-cell token mean")
    return value


def cell_key(row):
    """The comparison cell, not a global gradient weight."""
    if not isinstance(row, dict):
        raise ValueError("task must be a mapping")
    domain = row.get("domain")
    lang = row.get("lang", "en")
    mode = row.get("mode")
    if domain not in DOMAINS or lang not in LANGS or mode not in MODES:
        raise ValueError("invalid domain/language/mode cell")
    family = row.get("family") or row.get("id")
    if not isinstance(family, str) or not family.strip():
        raise ValueError("task family required")
    return domain, lang, mode, family


def normalization_cell(row):
    """Domain/language/mode stratum for gradient normalization.

    The optional family component remains available for paired evaluation but
    must not turn every task family into a separate gradient objective.
    """
    if isinstance(row, (tuple, list)):
        if len(row) not in (3, 4):
            raise ValueError("capability cell must have three or four fields")
        if len(row) == 4:
            return cell_key(dict(zip(("domain", "lang", "mode", "family"), row)))[:3]
        row = dict(zip(("domain", "lang", "mode"), row))
    if not isinstance(row, dict):
        raise ValueError("capability cell must be a mapping or tuple")
    if row.get("domain") not in DOMAINS or row.get("lang", "en") not in LANGS or row.get("mode") not in MODES:
        raise ValueError("invalid domain/language/mode normalization cell")
    return row["domain"], row.get("lang", "en"), row["mode"]


def cell_center(rewards: list[float], eligible: list[bool], *, floor_std=False):
    """Cell-centered advantages, optionally with batch std for a bounded pilot.

    Zero-variance and missing-outcome groups never create gradients. Incomplete
    groups are rejected rather than normalized as if they were complete.
    """
    if len(rewards) != len(eligible) or len(rewards) < 2:
        raise ValueError("complete reward/eligibility groups required")
    if any(isinstance(x, bool) or not math.isfinite(float(x)) for x in rewards):
        raise ValueError("nonfinite reward")
    if any(not isinstance(flag, bool) for flag in eligible):
        raise ValueError("eligibility must be explicit boolean evidence")
    indices = [i for i, flag in enumerate(eligible) if flag]
    if not indices:
        return [0.0] * len(rewards), [False] * len(rewards)
    values = [float(rewards[i]) for i in indices]
    if max(values) - min(values) < 1e-9:
        return [0.0] * len(rewards), [False] * len(rewards)
    mean = math.fsum(values) / len(values)
    if floor_std:
        variance = math.fsum((x - mean) ** 2 for x in values) / len(values)
        scale = max(math.sqrt(variance), 1.0)
    else:
        scale = 1.0
    return ([(float(rewards[i]) - mean) / scale if i in indices else 0.0
             for i in range(len(rewards))], [i in indices for i in range(len(rewards))])


def target_draw_share(costs: Mapping[str, float], target_shares=TARGET_SHARES):
    """Convert desired assistant-target shares into per-cell draw weights.

    Cost is expected assistant target tokens per example, so verbose math traces
    do not silently dominate the draw. The returned weights are scheduling
    weights only and are not a statement about per-domain gradient magnitude.
    """
    if set(costs) != set(DOMAINS):
        raise ValueError("draw costs must cover all capability domains")
    validate_shares(target_shares, DOMAINS, "target")
    weights = {domain: target_shares[domain] / _positive_share(costs[domain], "cost." + domain)
               for domain in DOMAINS}
    total = math.fsum(weights.values())
    return {domain: weights[domain] / total for domain in DOMAINS}


def least_covered_cell(targets: Mapping[str, float], shares=TARGET_SHARES):
    if set(targets) != set(DOMAINS):
        raise ValueError("coverage must include every domain")
    validate_shares(shares, DOMAINS, "target")
    return min(DOMAINS, key=lambda domain: (float(targets[domain]) / shares[domain], domain))


def protected_selection(current, reference, *, min_effect=.01):
    """Constrained candidate comparison with per-cell absolute floors.

    ``current`` and ``reference`` map cell keys to accuracy, closed, loop,
    fidelity and coverage. Every key present in reference must also be present
    in current. A global score cannot override a protected regression.
    """
    if not isinstance(current, dict) or not isinstance(reference, dict) or not reference:
        raise ValueError("paired capability reports required")
    if set(current) != set(reference):
        raise ValueError("capability cells changed")
    diagnostics = {}
    blocked = []
    for cell, old in reference.items():
        new = current[cell]
        for metric in ("accuracy", "closed", "loop", "fidelity", "coverage"):
            if not isinstance(new.get(metric), (int, float)) or not math.isfinite(new[metric]):
                raise ValueError("nonfinite capability metric: " + str(cell) + "." + metric)
            if not isinstance(old.get(metric), (int, float)) or not math.isfinite(old[metric]):
                raise ValueError("nonfinite reference metric: " + str(cell) + "." + metric)
        accuracy_drop = old["accuracy"] - new["accuracy"]
        closed_drop = old["closed"] - new["closed"]
        loop_increase = new["loop"] - old["loop"]
        fidelity_drop = old["fidelity"] - new["fidelity"]
        coverage_drop = old["coverage"] - new["coverage"]
        bad = (accuracy_drop > max(min_effect, old.get("tolerance", min_effect))
               or closed_drop > .02 or loop_increase > old.get("loop_tolerance", .02)
               or fidelity_drop > .02 or coverage_drop > .02)
        if bad:
            blocked.append(cell)
        diagnostics[cell] = dict(accuracy_drop=accuracy_drop, closed_drop=closed_drop,
                                 loop_increase=loop_increase, fidelity_drop=fidelity_drop,
                                 coverage_drop=coverage_drop, regression=bad)
    score = sum(float(current[cell]["accuracy"]) for cell in current) / len(current)
    previous = sum(float(reference[cell]["accuracy"]) for cell in reference) / len(reference)
    return dict(can_select=not blocked and score > previous + 1e-12,
                score=score, previous=previous, blocked=blocked, cells=diagnostics)


def support_dynamics(parent_report, candidate_report):
    """Return newly solved, newly lost, and preserved families.

    ``*_report`` maps task family to bool or a sequence of outcomes. Aggregate
    accuracy can hide a shrinking solution support, so report the actual set.
    """
    if set(parent_report) != set(candidate_report) or not parent_report:
        raise ValueError("support reports must contain identical nonempty families")
    gained, lost, preserved = [], [], []
    for family in sorted(parent_report):
        old, new = parent_report[family], candidate_report[family]
        old_any = any(old) if isinstance(old, (list, tuple)) else bool(old)
        new_any = any(new) if isinstance(new, (list, tuple)) else bool(new)
        if new_any and not old_any:
            gained.append(family)
        elif old_any and not new_any:
            lost.append(family)
        elif old_any and new_any:
            preserved.append(family)
    return dict(gained=gained, lost=lost, preserved=preserved,
                gained_count=len(gained), lost_count=len(lost),
                net_support_change=len(gained) - len(lost))
