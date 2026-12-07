"""External, explicitly supplied open-data adapters.

No network download is performed here. The caller supplies pinned local files
and exact source/license revisions. Privileged answers and patches are kept in
metadata and never included in solver-visible records by these adapters.
"""
from __future__ import annotations

import json
from pathlib import Path

from .admission import task_from_metadata
from .policy import PUBLIC_DATASETS, identity
from .schemas import TaskSpec


def jsonl(path):
    path = Path(path)
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"JSONL object required at {path}:{line_number}")
            yield value


def source_revision(name, revision):
    if name not in PUBLIC_DATASETS:
        raise ValueError("unknown reviewed data source")
    if not isinstance(revision, str) or len(revision) < 7:
        raise ValueError("an immutable dataset revision is required")
    return PUBLIC_DATASETS[name], revision


def repository_tasks(path, *, source_name, revision, license, domain="repo"):
    source, revision = source_revision(source_name, revision)
    for row in jsonl(path):
        yield task_from_metadata(row, domain=domain, source=source["repository"],
                                 revision=revision, license=license)


def math_task(row, *, source_name, revision, lang="en", mode="high", family=None):
    source, revision = source_revision(source_name, revision)
    question = row.get("question") or row.get("problem") or row.get("prompt")
    answer = row.get("final_answer") or row.get("answer")
    if row.get("generated_solution") and not answer:
        raise ValueError("a generated solution trace is not an authoritative final answer; independent verification required")
    if not isinstance(question, str) or not question.strip() or not isinstance(answer, str) or not answer.strip():
        raise ValueError("authoritative math question and answer required")
    task_id = row.get("id") or "math-" + identity(dict(question=question, answer=answer))[:24]
    family = family or row.get("topic") or source_name
    return TaskSpec(id=str(task_id), family=str(family), domain="math", lang=lang,
        mode=mode, source=source["repository"], revision=revision,
        commit="not-applicable", image_digest="math-verifier-pinned", license=source["license"],
        f2p=("exact-answer",), p2p=("closed-response",), test_command="bounded-math-verify",
        gold_sha256=identity(answer), metadata=dict(question=question,
            authoritative_answer=answer, solutions=row.get("solutions", []),
            difficulty=row.get("difficulty"), verifier="strict_no_last_number_fallback")).validate()


def math_tasks(path, *, source_name, revision, lang="en", mode="high"):
    for row in jsonl(path):
        yield math_task(row, source_name=source_name, revision=revision, lang=lang, mode=mode)


def solver_task_view(task):
    """Remove privileged fields before constructing prompts or task state."""
    task.validate()
    allowed = dict(id=task.id, family=task.family, domain=task.domain,
                   lang=task.lang, mode=task.mode, source=task.source,
                   revision=task.revision, commit=task.commit,
                   image_digest=task.image_digest, license=task.license,
                   f2p=list(task.f2p), p2p=list(task.p2p),
                   test_command=task.test_command)
    for key in ("issue", "question", "files"):
        if key in task.metadata:
            allowed[key] = task.metadata[key]
    return allowed


def write_external_jsonl(path, rows):
    """Write generated artifacts only outside the current repository."""
    path = Path(path).expanduser().resolve()
    repository = Path(__file__).resolve().parents[1]
    if path == repository or repository in path.parents:
        raise ValueError("generated source/task records must remain outside Git")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as target:
        for row in rows:
            target.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    return str(path)
