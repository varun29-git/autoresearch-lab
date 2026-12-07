"""Named dataset adapters producing solver-safe records for Terminus 1.1.

All inputs are explicit pinned local files. These adapters map schemas; they do
not claim that a source's `resolved`, majority answer, or teacher trace is valid
until the corresponding verifier has admitted it.
"""
from __future__ import annotations

import json
from pathlib import Path

from .admission import task_from_metadata
from .policy import PUBLIC_DATASETS, identity
from .schemas import TaskSpec
from .sources import jsonl, math_task, source_revision

REQUIRED_SOURCES = {
    "deepmath": "zwhe99/DeepMath-103K",
    "dapo_math": "BytedTsinghua-SIA/DAPO-Math-17k",
    "open_math": "nvidia/OpenMathInstruct-2",
    "swe_rebench": "nebius/SWE-rebench-openhands-trajectories",
    "r2e_sft": "R2E-Gym/R2EGym-SFT-Trajectories",
    "r2e": "R2E-Gym/R2E-Gym-Lite",
    "swe_smith_trajectories": "SWE-bench/SWE-smith-trajectories",
    "swe_gym": "SWE-Gym/OpenHands-SFT-Trajectories",
    "updesh": "microsoft/Updesh_beta",
    "aya": "CohereLabs/aya_dataset",
    "sangraha": "ai4bharat/sangraha",
    "bpcc": "ai4bharat/BPCC",
    "xlam": "Salesforce/xlam-function-calling-60k",
    "agentic_v2": "nvidia/Nemotron-SFT-Agentic-v2",
    "agentic_v4": "nvidia/Nemotron-SFT-Agentic-v4",
    "dolci_tool": "allenai/Dolci-Instruct-SFT-Tool-Use",
    "dolci": "allenai/Dolci-Instruct-SFT",
    "reterm": "twothsnd/ReTerm-10K",
}


def register_sources():
    """Return exact dataset identities for campaign manifests, not downloads."""
    for name, repository in REQUIRED_SOURCES.items():
        if name not in PUBLIC_DATASETS:
            PUBLIC_DATASETS[name] = dict(repository=repository,
                license="record_exact_subset_at_admission",
                fields=("source_revision_required",))
    return dict(REQUIRED_SOURCES)


def conversation_task(row, *, source_name, revision, task_metadata, lang="en", mode="low",
                      domain="repo", family=None):
    """Join a trajectory to its executable task metadata; raw trajectories alone are insufficient."""
    import hashlib
    if not isinstance(task_metadata, dict):
        raise ValueError("executable task metadata join required")
    source, revision = source_revision(source_name, revision)
    messages = row.get("messages") or row.get("trajectory")
    if not isinstance(messages, list) or not messages:
        raise ValueError("named trajectory requires nonempty messages")
    task_id = row.get("instance_id") or row.get("id") or row.get("traj_id") or row.get("trajectory_id")
    if not task_id or task_metadata.get("instance_id") != task_id:
        raise ValueError("trajectory/task metadata identity mismatch")
    repo = row.get("repo") or task_metadata.get("repo") or source_name
    reference = row.get("patch") or row.get("model_patch") or row.get("git_patch") or task_metadata.get("patch")
    if not isinstance(reference, str) or not reference.strip():
        raise ValueError("repository trajectory requires an independent final patch")
    tests = task_metadata.get("FAIL_TO_PASS") or task_metadata.get("fail_to_pass") or task_metadata.get("f2p")
    p2p = task_metadata.get("PASS_TO_PASS") or task_metadata.get("pass_to_pass") or task_metadata.get("p2p") or []
    if isinstance(tests, str):
        tests = json.loads(tests)
    if isinstance(p2p, str):
        p2p = json.loads(p2p)
    if not tests:
        raise ValueError("independent F2P test IDs required for repository task")
    commit = task_metadata.get("base_commit") or task_metadata.get("commit_hash") or task_metadata.get("commit")
    image = task_metadata.get("image") or task_metadata.get("image_name") or task_metadata.get("docker_image")
    return TaskSpec(id=str(task_id), family=str(family or repo).lower(),
        domain=domain, lang=lang, mode=mode, source=source["repository"],
        revision=revision, commit=commit, image_digest=image,
        license="record_upstream_at_admission", f2p=tuple(tests), p2p=tuple(p2p),
        test_command="upstream_clean_process", gold_sha256=hashlib.sha256(reference.encode()).hexdigest(),
        metadata=dict(messages=messages, reference_patch=reference,
            resolved=row.get("resolved"), source_schema=source_name,
            upstream_repository=repo)).validate()


def updesh_examples(path, *, subset, lang, revision, domain="indic_retention", mode="low"):
    """Read an explicit `Updesh_beta/<subset>/<lang>` JSONL export."""
    source_revision("updesh", revision)
    for row in jsonl(path):
        messages = row.get("messages")
        if isinstance(messages, str):
            messages = json.loads(messages)
        if not isinstance(messages, list) or not messages:
            raise ValueError("Updesh record has no conversation")
        task_id = row.get("id") or "updesh-" + identity(messages)[:24]
        yield dict(id=str(task_id), source="microsoft/Updesh_beta",
            subset=subset, lang=lang, mode=mode, domain=domain,
            family=f"updesh/{subset}", messages=messages,
            provenance="existing_open_artifact")


def aya_examples(path, *, lang, revision):
    source_revision("aya", revision)
    for row in jsonl(path):
        if row.get("annotation_type") != "original-annotations":
            continue
        if row.get("language_code") not in (lang, {"hi": "hin", "bn": "ben", "ta": "tam",
                                                   "te": "tel", "kn": "kan", "mr": "mar", "gu": "guj"}.get(lang, lang)):
            continue
        if not row.get("inputs") or not row.get("targets"):
            continue
        yield dict(source="CohereLabs/aya_dataset", lang=lang, mode="off",
            domain="indic_retention", family="aya/original-annotations",
            messages=[dict(role="user", content=row["inputs"]),
                      dict(role="assistant", content=row["targets"])],
            provenance="human_original_annotation")


def parallel_examples(path, *, source_name, lang, revision, direction="en_to_indic"):
    source_revision(source_name, revision)
    for row in jsonl(path):
        source_text = row.get("src") or row.get("source") or row.get("en")
        target_text = row.get("tgt") or row.get("target") or row.get(lang)
        if not source_text or not target_text:
            continue
        if direction == "en_to_indic":
            messages = [dict(role="user", content="Translate to " + lang + ":\n" + source_text),
                        dict(role="assistant", content=target_text)]
        else:
            messages = [dict(role="user", content="Translate to English:\n" + target_text),
                        dict(role="assistant", content=source_text)]
        yield dict(source=REQUIRED_SOURCES[source_name], lang=lang, mode="off",
            domain="indic_retention", family="parallel_translation", messages=messages,
            direction=direction)


def tool_examples(path, *, source_name, revision, lang="en", mode="low"):
    source_revision(source_name, revision)
    for row in jsonl(path):
        query = row.get("query")
        tools = row.get("tools")
        answers = row.get("answers")
        if isinstance(tools, str):
            tools = json.loads(tools)
        if isinstance(answers, str):
            answers = json.loads(answers)
        if not query or not isinstance(tools, list) or not isinstance(answers, list):
            raise ValueError("xLAM query/tools/answers required")
        if not answers:
            raise ValueError("xLAM no-answer rows require separate tool-choice semantics")
        messages = [dict(role="user", content=query)]
        for answer in answers:
            calls = answer if isinstance(answer, list) else [answer]
            messages.append(dict(role="assistant", content="", tool_calls=[
                dict(type="function", function=call) for call in calls]))
        yield dict(source="Salesforce/xlam-function-calling-60k", lang=lang, mode=mode,
            domain="agentic", family="xlam_atomic_tool", messages=messages, tools=tools,
            requires_local_revalidation=True)


def agent_examples(path, *, source_name, revision, subset, lang="en", mode="low"):
    source_revision(source_name, revision)
    for row in jsonl(path):
        messages = row.get("messages")
        if isinstance(messages, str):
            messages = json.loads(messages)
        if not isinstance(messages, list) or not messages:
            raise ValueError("agentic record has no messages")
        yield dict(source=REQUIRED_SOURCES[source_name], subset=subset,
            lang=lang, mode=mode, domain="agentic", family=f"{source_name}/{subset}",
            messages=messages, tools=row.get("tools", []),
            metadata=row.get("metadata", {}), provenance="existing_open_artifact")


def read_jsonl(path):
    yield from jsonl(path)


register_sources()
