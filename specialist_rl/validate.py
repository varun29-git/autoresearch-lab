"""Streaming structural and launch audits for one specialist-data split."""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping

from specialist_rl.agent_data import repair_customer_row, repair_tool_row
from specialist_rl.common import action_category, require_supported
from specialist_rl.language_data import if_problem, translation_reference_ok
from specialist_rl.stem import (
    PromptError,
    extract_user_text,
    math_quarantine_reason,
    science_gold,
)

MAX_ERROR_EXAMPLES = 5
_TOOL_POOLS = frozenset({"tools", "customer"})
_SUPPORTED_POOLS = frozenset({
    "science", "math", "translation", "instructions", "if", "knowledge", "code",
}) | _TOOL_POOLS


class AuditReport(dict):
    """Dictionary audit result with optional measured pass-rate evidence."""

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as error:
            raise AttributeError(name) from error

    def _refresh_launch_ready(self):
        self["launch_ready"] = False

    def set_pass_rates(self, pass_rates):
        """Attach diagnostic evidence; only a prepared manifest authorizes training."""
        self["pass_rates"] = pass_rates
        self._refresh_launch_ready()
        return self


def _example(index, row):
    item_id = row.get("id") if isinstance(row, Mapping) else None
    return {"index": index, "id": item_id}


def _prompt_inputs(row, user_texts, decoded_prompts):
    item_id = row.get("id")
    user_text = user_texts.get(item_id) if user_texts is not None else None
    decoded_prompt = decoded_prompts.get(item_id) if decoded_prompts is not None else None
    if user_text is None and decoded_prompt is None:
        if isinstance(row.get("user"), str) and row["user"].strip():
            user_text = row["user"]
        elif isinstance(row.get("text"), str) and row["text"].strip():
            decoded_prompt = row["text"]
    return user_text, decoded_prompt


def _science_problem(row, user_text, decoded_prompt):
    gold = row.get("gold")
    if not isinstance(gold, str) or len(gold) != 1 or not "A" <= gold <= "J":
        return "invalid_science_gold"
    if user_text is None:
        if decoded_prompt is None:
            return "missing_user_text"
        try:
            user_text = extract_user_text(decoded_prompt)
        except PromptError as error:
            return str(error)
    label, problem = science_gold(user_text, "Answer: " + gold)
    if problem:
        return problem
    if label != gold:
        return "science_gold_mismatch"
    return None


def _knowledge_problem(row):
    gold = row.get("gold")
    if not isinstance(gold, Mapping):
        return "missing_gold_answers"
    answers = gold.get("answers")
    if (not isinstance(answers, (list, tuple)) or not answers
            or any(not isinstance(answer, str) or not answer.strip() for answer in answers)):
        return "missing_gold_answers"
    return None


def _primary_action(row):
    container = row.get("gold", row.get("gold_calls", row.get("gold_call")))
    call = None
    if isinstance(container, Mapping):
        call = container
    elif isinstance(container, (list, tuple)) and container:
        call = container[0]
    name = None
    if isinstance(call, Mapping):
        function = call.get("function")
        if isinstance(function, Mapping):
            name = function.get("name")
        else:
            name = call.get("name")
    if not isinstance(name, str):
        name = row.get("action", row.get("tool_name", ""))
    return action_category(name if isinstance(name, str) else "")


def _row_problem(row, user_text, decoded_prompt):
    unsupported = require_supported(row)
    if unsupported:
        return unsupported
    pool = row.get("pool")
    if pool not in _SUPPORTED_POOLS:
        return f"unsupported_pool:{pool}"
    if pool == "science":
        return _science_problem(row, user_text, decoded_prompt)
    if pool == "math":
        return math_quarantine_reason(row, user_text=user_text, decoded_prompt=decoded_prompt)
    if pool == "translation":
        if row.get("target") != row.get("lang"):
            return "translation_target_mismatch"
        if not translation_reference_ok(row.get("gold"), row.get("target")):
            return "invalid_translation_reference"
        return None
    if pool in {"instructions", "if"}:
        return if_problem(row)
    if pool == "knowledge":
        return _knowledge_problem(row)
    if pool == "code":
        return None if row.get("gold") else "missing_code_gold"
    repair = repair_tool_row if pool == "tools" else repair_customer_row
    try:
        _, problem = repair(row)
    except (TypeError, ValueError) as error:
        return f"{pool}_repair_error:{error}"
    return problem


def audit_rows(rows, *, user_texts=None, decoded_prompts=None, require_passrates=False):
    """Audit one iterable without materializing it or consulting another split.

    ``user_texts`` and ``decoded_prompts`` are optional mappings keyed by exact
    row ID. ``require_passrates`` records the intended evidence policy only;
    structural reports never authorize training. Use a prepared launch manifest
    with verified artifacts and tokenizer for that decision.
    """
    for name, value in (("user_texts", user_texts), ("decoded_prompts", decoded_prompts)):
        if value is not None and not isinstance(value, Mapping):
            raise TypeError(f"{name} must be a mapping keyed by item ID")

    dimensions = {name: Counter() for name in ("pool", "lang", "mode", "source", "action_category")}
    errors = Counter()
    examples = {}
    seen = {}
    variants = {}
    total = 0
    invalid = 0

    def fail(reason, index, row):
        errors[reason] += 1
        bucket = examples.setdefault(reason, [])
        if len(bucket) < MAX_ERROR_EXAMPLES:
            bucket.append(_example(index, row))

    for index, row in enumerate(rows):
        total += 1
        if not isinstance(row, Mapping):
            fail("invalid_row", index, row)
            invalid += 1
            continue

        for name in ("pool", "lang", "mode", "source"):
            dimensions[name][str(row.get(name))] += 1
        if row.get("pool") in _TOOL_POOLS:
            dimensions["action_category"][_primary_action(row)] += 1

        item_id = row.get("id")
        if not isinstance(item_id, str) or not item_id:
            fail("missing_id", index, row)
            invalid += 1
            continue
        if item_id in seen:
            fail("duplicate_id", index, row)
            invalid += 1
            continue
        seen[item_id] = (index, row)

        if item_id.endswith("/off"):
            variants[item_id] = (index, row)

        user_text, decoded_prompt = _prompt_inputs(row, user_texts, decoded_prompts)
        problem = _row_problem(row, user_text, decoded_prompt)
        if problem:
            fail(problem, index, row)
            invalid += 1

    for off_id, (off_index, off_row) in variants.items():
        base = seen.get(off_id[:-4])
        if base is None:
            fail("orphan_off_variant", off_index, off_row)
            invalid += 1
            continue
        _, base_row = base
        if off_row.get("split") != base_row.get("split"):
            reason = "off_variant_split_mismatch"
            fail(reason, off_index, off_row)
        if off_row.get("source") != base_row.get("source"):
            reason = "off_variant_source_mismatch"
            fail(reason, off_index, off_row)
    if total == 0:
        fail("empty_split", 0, {})

    error_counts = dict(sorted(errors.items()))
    report = AuditReport({
        "rows": total,
        "valid_rows": total - invalid,
        "invalid_rows": invalid,
        "counts": {
            name: dict(sorted(counter.items()))
            for name, counter in dimensions.items()
        },
        "errors": error_counts,
        "error_examples": {
            reason: examples[reason]
            for reason in error_counts
        },
        "structural_ready": not error_counts,
        "require_passrates": bool(require_passrates),
        "pass_rates": None,
        "launch_ready": False,
    })
    report._refresh_launch_ready()
    return report


def assert_launch_ready(report):
    """Raise unless a prepared manifest explicitly authorizes training data."""
    if not isinstance(report, Mapping):
        raise TypeError("report must be a prepared launch manifest mapping")
    if not report.get("structural_ready", False):
        errors = report.get("errors", report.get("audits", {}))
        raise ValueError(f"candidate is not structurally ready: {errors}")
    if not report.get("training_data_ready", False):
        raise ValueError("structural audits do not authorize training; prepare and verify a launch manifest")


__all__ = ["AuditReport", "MAX_ERROR_EXAMPLES", "assert_launch_ready", "audit_rows"]
