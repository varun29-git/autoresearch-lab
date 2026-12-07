"""Fail-closed data, task, verifier, and contamination admission.

Quarantine means no reward. It never silently becomes model failure or useful
SFT supervision. Global contamination is reported as unaudited unless a
complete provenance graph proves otherwise.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import re

from .policy import DOMAINS, LANGS, MODES, canonical, identity
from .schemas import ControlResults, TaskSpec

WORDS = re.compile(r"[^\W_]+", re.UNICODE)


def digest_path(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def text_fingerprint(text):
    return hashlib.sha256(" ".join(WORDS.findall(text.casefold())).encode()).hexdigest()


def ngrams(text, n=13):
    words = WORDS.findall(text.casefold())
    return {tuple(words[i:i + n]) for i in range(max(0, len(words) - n + 1))}


def split_family(task_id, repo):
    """Split by canonical repository/fork network, not only issue ID."""
    if not isinstance(task_id, str) or not task_id.strip() or not isinstance(repo, str) or not repo.strip():
        raise ValueError("stable task and repository identifiers required")
    return repo.strip().lower().removesuffix(".git").rstrip("/")


def task_from_metadata(row, *, domain, lang="en", mode="low", source, revision, license):
    """Normalize R2E/SWE-smith-like metadata without making solver prompts."""
    if not isinstance(row, dict):
        raise ValueError("task metadata must be a mapping")
    task_id = row.get("instance_id") or row.get("id") or row.get("task_id")
    repo = row.get("repo") or row.get("repo_name")
    commit = row.get("commit_hash") or row.get("base_commit") or row.get("commit")
    image = row.get("image_name") or row.get("docker_image")
    f2p = row.get("FAIL_TO_PASS") or row.get("fail_to_pass")
    p2p = row.get("PASS_TO_PASS") or row.get("pass_to_pass") or []
    test_command = row.get("test_command") or row.get("evaluation_command")
    if not test_command and isinstance(row.get("expected_output_json"), str):
        # The expectation parser is pinned; its raw text is not a solver hint.
        test_command = "pinned-r2e-verifier"
    patch = row.get("patch") or row.get("gold_patch") or row.get("parsed_commit_content")
    if not patch:
        raise ValueError("reference patch/gold artifact missing")
    return TaskSpec(id=task_id, family=split_family(task_id, repo), domain=domain,
                    lang=lang, mode=mode, source=source, revision=revision,
                    commit=commit, image_digest=image, license=license,
                    f2p=tuple(f2p), p2p=tuple(p2p), test_command=test_command,
                    gold_sha256=hashlib.sha256(patch.encode()).hexdigest(),
                    metadata=dict(issue=row.get("problem_statement") or row.get("prompt") or "",
                                  upstream_repository=repo, reference_patch=patch,
                                  files=row.get("modified_files") or [])).validate()


def validate_control_results(results, f2p, p2p):
    if not isinstance(results, ControlResults):
        results = ControlResults(**dict(results,
            base_failed_f2p=tuple(results["base_failed_f2p"]),
            base_passed_p2p=tuple(results["base_passed_p2p"]),
            gold_passed=tuple(results["gold_passed"]),
            noop_failed_f2p=tuple(results["noop_failed_f2p"]),
            negative_failed=tuple(results["negative_failed"])))
    results.validate()
    f2p, p2p = set(f2p), set(p2p)
    if set(results.base_failed_f2p) != f2p or set(results.base_passed_p2p) != p2p:
        raise ValueError("base controls require intended F2P failures and P2P passes")
    if set(results.gold_passed) != f2p | p2p:
        raise ValueError("gold verdicts must cover exactly all required test IDs")
    if not f2p <= set(results.noop_failed_f2p) or set(results.noop_failed_f2p) & p2p:
        raise ValueError("no-op must fail F2P without being credited for P2P failures")
    if not results.alternative_passed:
        raise ValueError("a valid alternative implementation must pass")
    return results


def admit_task(task: TaskSpec, *, forbidden_families, forbidden_texts,
               forbidden_ngrams=frozenset(), require_controls=None):
    """Fail-closed admission with explicit held-out exclusion evidence.

    Executable repository tasks always require qualified controls. A purely
    metadata-only non-executable record may opt out explicitly, but cannot be
    used as executable RL evidence.
    """
    task.validate()
    if require_controls is None:
        require_controls = task.domain == "repo"
    if task.family in {family.lower().removesuffix(".git").rstrip("/") for family in forbidden_families}:
        raise ValueError("held-out repository/task family overlaps training")
    text_fields = [task.metadata.get(key, "") for key in
                   ("issue", "question", "problem_statement", "prompt", "user")]
    for text in text_fields:
        if not text:
            continue
        if any(other and text_fingerprint(text) == text_fingerprint(other) for other in forbidden_texts):
            raise ValueError("held-out task text overlaps training")
        if ngrams(text) & set(forbidden_ngrams):
            raise ValueError("near-duplicate held-out task text overlaps training")
    if require_controls:
        if "controls" not in task.metadata:
            raise ValueError("executable task controls are mandatory")
        validate_control_results(task.metadata["controls"], task.f2p, task.p2p)
        for key in ("tests_digest", "resource_policy", "replay_certificate"):
            if not isinstance(task.metadata.get(key), str) or not task.metadata[key]:
                raise ValueError("immutable task qualification evidence missing: " + key)
    return task


def admit_trajectory(trajectory, *, split="train", for_rl=False):
    trajectory.validate()
    if split not in ("train", "dev", "final"):
        raise ValueError("trajectory split must be train/dev/final")
    if split != "train":
        raise ValueError("dev/final trajectories are evaluation evidence, not training inputs")
    if trajectory.outcome in ("INVALID_ENV", "INVALID_VERIFIER"):
        raise ValueError("invalid measurement cannot enter trajectory training")
    if trajectory.outcome == "CHEAT":
        raise ValueError("cheating evidence is diagnostic only, never positive supervision")
    if trajectory.outcome == "MODEL_FAIL" and not for_rl:
        raise ValueError("RFT accepts only independently verified successful trajectories")
    if trajectory.outcome == "VERIFIED_PASS" and not trajectory.decisions:
        raise ValueError("a verified pass needs at least one certified sampled decision")
    if for_rl and not trajectory.decisions:
        raise ValueError("RL trajectory requires at least one admissible policy action")
    for decision in trajectory.decisions:
        decision.validate()
        if decision.metadata.get("eos_finished") is not True:
            raise ValueError("training decisions require an explicit EOS-terminated certificate")
        if decision.metadata.get("structured_action_valid") is not True:
            raise ValueError("training decisions require independently parsed valid actions")
        if decision.metadata.get("capability_cell") != (
                trajectory.task.domain, trajectory.task.lang, trajectory.task.mode,
                trajectory.task.family):
            raise ValueError("decision capability cell differs from its task")
    return trajectory


def forbidden_overlap(rows, forbidden_families, forbidden_texts):
    for row in rows:
        family = row.get("family") or split_family(row.get("id", ""), row.get("repo") or row.get("repo_name", ""))
        text = row.get("problem_statement") or row.get("question") or row.get("user") or ""
        if family in forbidden_families:
            return f"family:{family}"
        if text and text_fingerprint(text) in {text_fingerprint(x) for x in forbidden_texts}:
            return f"text:{text_fingerprint(text)}"
    return None


def near_contamination(row, heldout_ngrams):
    text = row.get("problem_statement") or row.get("question") or row.get("user") or ""
    return bool(ngrams(text) & heldout_ngrams)


def source_manifest(task: TaskSpec, trajectory_paths=()):
    return dict(schema="terminus_1_1_source_manifest_v1",
                task=task.__dict__, trajectory_paths=[str(p) for p in trajectory_paths],
                trajectory_sha256={str(p): digest_path(p) for p in trajectory_paths},
                contamination="global_overlap_unaudited",
                privileged_fields_excluded_from_solver=True)


def receipt_for_tasks(tasks, *, evaluator_revision, scaffold_revision):
    if not tasks:
        raise ValueError("admitted task set cannot be empty")
    counts = Counter((task.domain, task.lang, task.mode) for task in tasks)
    identities = set()
    for task in tasks:
        if task.id in identities:
            raise ValueError("duplicate task identity")
        identities.add(task.id)
    payload = dict(schema="terminus_1_1_admission_v1", admitted=True,
                   task_count=len(tasks), cells={"/".join(cell): count for cell, count in sorted(counts.items())},
                   tasks=[task.__dict__ for task in tasks],
                   evaluator_revision=evaluator_revision, scaffold_revision=scaffold_revision,
                   contamination="global_overlap_unaudited")
    payload["receipt_sha256"] = identity(payload)
    return payload


def verify_receipt(receipt, tasks, *, evaluator_revision, scaffold_revision):
    expected = receipt_for_tasks(tasks, evaluator_revision=evaluator_revision,
                                 scaffold_revision=scaffold_revision)
    if receipt != expected:
        raise ValueError("admission receipt or admitted task set changed")
    return True
