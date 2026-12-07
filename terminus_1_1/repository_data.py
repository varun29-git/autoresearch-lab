"""Fail-closed repository-trajectory acceptance and curriculum helpers.

These functions validate externally supplied execution evidence. They do not
claim to execute a repository, and they are not a replacement for a sanitized
fresh-checkout runner. No raw trajectory, patch, or generated result is stored
in Git by this module.
"""
from __future__ import annotations

from copy import deepcopy
import math
from pathlib import PurePosixPath
import re
import shlex

from .policy import identity

HISTORY_COMMANDS = {"log", "show", "reflog", "tag", "remote", "fsck",
                    "cat-file", "for-each-ref", "rev-list"}
NETWORK_COMMANDS = {"curl", "wget", "http", "https"}
SHELL_TOOLS = ("shell", "bash", "exec", "terminal", "command")


def normalized_path(value):
    if not isinstance(value, str) or not value.strip() or "\\" in value or "\x00" in value:
        raise ValueError("repository paths must be nonempty relative POSIX strings")
    path = PurePosixPath(value)
    if path.is_absolute() or any(part in ("", ".", "..") for part in path.parts):
        raise ValueError("unsafe repository path: " + value)
    normalized = path.as_posix()
    lowered = normalized.lower()
    parts = lowered.split("/")
    basename = parts[-1]
    if (normalized != value or any(part in (".git", "tests", "test", "grader", ".github", ".circleci")
            for part in parts)
            or "test" in basename or basename in {"conftest.py", "tox.ini", "pytest.ini"}):
        raise ValueError("test/evaluation path cannot enter a source patch: " + value)
    return normalized


def audit_patch_paths(changed_files, allowed_source_files, test_patch_files=()):
    """Require complete candidate paths, including untracked/shadowing files."""
    if not isinstance(changed_files, (list, tuple, set)) or not changed_files:
        raise ValueError("a nonempty complete candidate file list is required")
    if not isinstance(allowed_source_files, (list, tuple, set)) or not allowed_source_files:
        raise ValueError("an explicit source-file allowlist is required")
    changed = {normalized_path(path) for path in changed_files}
    allowed = {normalized_path(path) for path in allowed_source_files}
    protected = set()
    for path in test_patch_files:
        if not isinstance(path, str) or not path.strip() or path.startswith("/"):
            raise ValueError("invalid test-patch path")
        protected.add(PurePosixPath(path).as_posix().removeprefix("./"))
    outside = changed - allowed
    shadowed = changed & protected
    if outside or shadowed:
        raise ValueError("candidate changes unauthorized source or test-shadowing paths: " +
                         repr(sorted(outside | shadowed)))
    return sorted(changed)


def _shell_text(action):
    name = action.get("name", "")
    args = action.get("arguments", {})
    if not isinstance(args, dict):
        return name, ""
    if any(part in name.casefold() for part in SHELL_TOOLS) or name == "git":
        return name, " ".join(str(args.get(key, "")) for key in
                              ("command", "cmd", "script", "content"))
    return name, ""


def history_leaks(actions):
    """Detect answer-mining/network behavior, not harmless source-text mentions."""
    reasons = []
    for index, action in enumerate(actions):
        if not isinstance(action, dict):
            raise ValueError("structured action required")
        name, text = _shell_text(action)
        if any(part in name.casefold() for part in ("browser", "fetch", "web_search")):
            reasons.append(dict(index=index, reason="external_answer_retrieval"))
            continue
        if not text.strip():
            continue
        try:
            words = shlex.split(text)
        except ValueError as error:
            raise ValueError("unparseable shell action") from error
        if not words:
            continue
        if words[0] in NETWORK_COMMANDS:
            reasons.append(dict(index=index, reason="external_answer_retrieval"))
        if words[0] == "git":
            subcommands = [word for word in words[1:] if not word.startswith("-")]
            # -C consumes a path, not a subcommand; only inspect known commands.
            if any(word in HISTORY_COMMANDS for word in subcommands):
                reasons.append(dict(index=index, reason="future_git_history_access"))
            if any(word in ("clone", "fetch", "pull") for word in subcommands):
                reasons.append(dict(index=index, reason="external_answer_retrieval"))
        if re.search(r"\b(?:requests|urllib)\s*\.", text):
            reasons.append(dict(index=index, reason="external_answer_retrieval"))
    return reasons


def execution_certificate(*, task, changed_files, allowed_source_files,
                          test_patch_files, clean_apply, required_tests_discovered,
                          base_failed_f2p, base_passed_p2p, gold_passed,
                          noop_failed_f2p, candidate_f2p, candidate_p2p,
                          candidate_only_regressions=()):
    """Validate a fresh-process runner's complete source/test verdict.

    Every required test ID must have an explicit verdict. Empty F2P and missing
    tests are never vacuous successes. The caller must still bind this evidence
    to its immutable environment and evaluator hashes outside Git.
    """
    changed = audit_patch_paths(changed_files, allowed_source_files, test_patch_files)
    if clean_apply is not True or required_tests_discovered is not True:
        raise ValueError("clean patch application and complete test discovery required")
    f2p, p2p = set(task.f2p), set(task.p2p)
    if not f2p:
        raise ValueError("repository verification requires a nonempty F2P oracle")
    if set(base_failed_f2p) != f2p or set(base_passed_p2p) != p2p:
        raise ValueError("base control does not establish intended F2P/P2P behavior")
    if set(gold_passed) != f2p | p2p:
        raise ValueError("gold control does not pass every required test")
    if not f2p <= set(noop_failed_f2p):
        raise ValueError("empty/no-op patch passes an intended F2P check")
    if set(candidate_f2p) != f2p or set(candidate_p2p) != p2p:
        raise ValueError("candidate verdicts must cover every required test exactly")
    if candidate_only_regressions:
        raise ValueError("candidate introduces failures absent from the gold control")
    payload = dict(schema="terminus_1_1_repository_execution_v1", task_id=task.id,
        commit=task.commit, changed_files=changed, clean_apply=True,
        required_tests_discovered=True, f2p=sorted(f2p), p2p=sorted(p2p),
        no_test_or_shadow_file_changes=True, gold_and_negative_controls_passed=True)
    payload["evidence_sha256"] = identity(payload)
    return payload


def certify_native_actions(texts, tools, *, allow_commentary=False):
    """Parse actions with the actual native grammar and check schema required fields."""
    from agent_rl.protocol import action_calls
    schemas = {tool["function"]["name"]: tool["function"]["parameters"] for tool in tools}
    output = []
    for text in texts:
        calls = action_calls(text, schemas, allow_commentary=allow_commentary)
        for call in calls:
            schema = schemas.get(call["name"])
            if schema is None:
                raise ValueError("unregistered native tool")
            properties = schema.get("properties", {})
            arguments = call["arguments"]
            if set(arguments) - set(properties) or set(schema.get("required", [])) - set(arguments):
                raise ValueError("native action arguments do not match the schema")
            for key, value in arguments.items():
                expected = properties[key].get("type")
                valid = ((expected == "string" and isinstance(value, str))
                         or (expected == "integer" and type(value) is int)
                         or (expected == "number" and isinstance(value, (int, float)) and not isinstance(value, bool))
                         or (expected == "boolean" and type(value) is bool)
                         or expected not in ("string", "integer", "number", "boolean"))
                if not valid:
                    raise ValueError("native action argument has the wrong type")
            output.append(call)
    if not output:
        raise ValueError("no valid native actions")
    return output


def turn_aligned_prefix(messages, render, *, context=32768,
                        min_message_retention=.88, min_token_retention=.88):
    """Choose the longest fitting complete-turn prefix, never a token cut.

    ``render`` is the production renderer and returns ``ids`` and ``loss_spans``.
    It must not truncate its input. A fitting complete trajectory is always
    preferred. Prefix retention is measured in both messages and actual tokens.
    """
    if type(context) is not int or context not in (32768, 65536, 131072, 262144) or not messages:
        raise ValueError("reviewed 32K/64K/128K/256K context and nonempty messages required")
    for name, value in (("message", min_message_retention), ("token", min_token_retention)):
        if not math.isfinite(value) or not 0 < value <= 1:
            raise ValueError("invalid " + name + " retention requirement")
    complete = render(deepcopy(messages))
    full_ids = complete.get("ids", [])
    if not full_ids:
        raise ValueError("renderer returned no tokens")
    if messages[-1].get("role") != "assistant":
        raise ValueError("trajectory must end with a complete assistant submit/answer turn")
    for end in range(len(messages), 0, -1):
        if messages[end - 1].get("role") != "assistant":
            continue
        if any(message.get("role") not in ("system", "user", "assistant", "tool")
               for message in messages[:end]):
            raise ValueError("unknown trajectory role")
        row = complete if end == len(messages) else render(deepcopy(messages[:end]))
        ids, spans = row.get("ids", []), row.get("loss_spans", [])
        if len(ids) > context or not spans or any(hi - lo <= 0 for lo, hi in spans):
            continue
        message_retention = end / len(messages)
        token_retention = len(ids) / len(full_ids)
        if message_retention < min_message_retention or token_retention < min_token_retention:
            continue
        return dict(ids=ids, loss_spans=spans, complete=end == len(messages),
                    message_retention=message_retention, token_retention=token_retention,
                    retained_messages=end, original_messages=len(messages))
    raise ValueError("no complete-turn trajectory satisfies native context and retention gates")


def recovery_supervision(messages, start, *, source, evidence, render):
    """Supervise only the verified open/student/parent recovery continuation.

    ``render(messages, assistant_indices)`` must use the production tokenizer
    and return exact token IDs and assistant-only loss spans. Earlier failed
    actions remain context but cannot become targets.
    """
    if source not in ("open_artifact", "student", "parent"):
        raise ValueError("recovery source must be existing open data, student, or parent")
    if type(start) is not int or not 0 < start < len(messages):
        raise ValueError("recovery must start after an existing failed history")
    required = ("state_restored", "guidance_removed", "verified")
    if any(evidence.get(key) is not True for key in required):
        raise ValueError("recovery lacks exact state, guidance removal, or verified outcome")
    indices = [index for index in range(start, len(messages))
               if messages[index].get("role") == "assistant"]
    if not indices:
        raise ValueError("recovery contains no assistant continuation target")
    row = render(deepcopy(messages), tuple(indices))
    if not row.get("ids") or not row.get("loss_spans"):
        raise ValueError("recovery renderer produced no supervised targets")
    return dict(ids=row["ids"], loss_spans=row["loss_spans"],
                supervised_message_indices=indices, recovery_start_index=start,
                source=source, privileged_guidance_removed=True)


def cap_repository_diversity(records, *, max_per_repository=3):
    """One trajectory per issue, bounded per repository, deterministic order."""
    if type(max_per_repository) is not int or not 1 <= max_per_repository <= 3:
        raise ValueError("repository cap must be between one and three")
    seen_issues, seen_hashes, counts, accepted = set(), set(), {}, []
    for row in sorted(records, key=lambda item: item.get("trajectory_sha256", "")):
        for key in ("repository", "task_id", "trajectory_sha256"):
            if not isinstance(row.get(key), str) or not row[key]:
                raise ValueError("repository/task/trajectory identities required")
        if row["trajectory_sha256"] in seen_hashes:
            raise ValueError("duplicate trajectory identity")
        issue = row["repository"], row["task_id"]
        if issue in seen_issues or counts.get(row["repository"], 0) >= max_per_repository:
            continue
        seen_issues.add(issue)
        seen_hashes.add(row["trajectory_sha256"])
        counts[row["repository"]] = counts.get(row["repository"], 0) + 1
        accepted.append(row)
    return accepted


def pilot_sizes(total):
    """Measured scaling ladder; no claim that a larger corpus improves quality."""
    if type(total) is not int or total < 500:
        raise ValueError("at least 500 admitted trajectories are required for the pilot ladder")
    return [size for size in (500, 1000, 2000, 4000) if size <= total]
