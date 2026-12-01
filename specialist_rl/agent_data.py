"""Fail-closed tool/customer row repair and deterministic action mixtures."""

from __future__ import annotations

import copy
import json
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .common import action_category, normalized, require_supported, stable_hash


_NUMERIC_INTEGER = re.compile(r"^-?(?:0|[1-9][0-9]*)$")
_NUMERIC_DECIMAL = re.compile(r"^-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?$")
_ERROR_KEYS = {"error", "exception", "tool_error", "tool_exception"}
_ERROR_STATUSES = {"error", "failed", "failure"}
_PREVIOUS_METADATA_KEYS = _ERROR_KEYS | {
    "status",
    "response",
    "result",
    "observation",
    "error_message",
}


class SchemaValidationError(ValueError):
    """A value does not conform to the supported JSON-schema subset."""

    def __init__(self, path: str, detail: str):
        self.path = path
        self.detail = detail
        super().__init__(f"{path}: {detail}")


class QuotaError(ValueError):
    """The requested action mixture cannot be built without renormalizing it."""


def _numeric_policy_enabled(policy: Any) -> bool:
    if policy is True or policy == "json_number":
        return True
    if policy is False or policy is None or policy == "none":
        return False
    raise ValueError("numeric_string_policy must be false, 'none', or 'json_number'")


def _type_name(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, str):
        return "string"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return type(value).__name__


def _finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _matches_type(value: Any, expected: str) -> bool:
    if expected == "null":
        return value is None
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "string":
        return isinstance(value, str)
    if expected == "number":
        return _finite_number(value)
    if expected == "integer":
        return _finite_number(value) and (
            isinstance(value, int) or float(value).is_integer()
        )
    if expected == "array":
        return isinstance(value, list)
    if expected == "object":
        return isinstance(value, dict)
    raise ValueError(f"unsupported schema type: {expected}")


def _json_equal(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if _finite_number(left) and _finite_number(right):
        return left == right
    if type(left) is not type(right):
        return False
    if isinstance(left, list):
        return len(left) == len(right) and all(
            _json_equal(a, b) for a, b in zip(left, right)
        )
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(
            _json_equal(left[key], right[key]) for key in left
        )
    return left == right


def _property_path(path: str, key: str) -> str:
    if key.isidentifier():
        return f"{path}.{key}"
    return f"{path}[{json.dumps(key, ensure_ascii=False)}]"


def _normalize_numeric_string(value: str, types: Sequence[str]) -> Any:
    if "integer" in types and "number" not in types:
        if not _NUMERIC_INTEGER.fullmatch(value):
            raise ValueError("not a canonical integer string")
        return int(value)
    if not _NUMERIC_DECIMAL.fullmatch(value):
        raise ValueError("not a canonical decimal string")
    if _NUMERIC_INTEGER.fullmatch(value):
        return int(value)
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("numeric string is not finite")
    return result


def _validate(
    value: Any,
    schema: Any,
    path: str,
    numeric_policy: bool,
    repairs: List[Dict[str, Any]],
) -> Any:
    if not isinstance(schema, dict):
        raise SchemaValidationError(path, "schema must be an object")

    types: List[str] = []
    if "type" in schema:
        raw_types = schema["type"]
        types = [raw_types] if isinstance(raw_types, str) else raw_types
        if (
            not isinstance(types, list)
            or not types
            or any(not isinstance(item, str) for item in types)
        ):
            raise SchemaValidationError(path, "schema type must be a string or nonempty array")

    cleaned = value
    if types:
        if (
            numeric_policy
            and isinstance(value, str)
            and "string" not in types
            and any(item in ("number", "integer") for item in types)
        ):
            try:
                candidate = _normalize_numeric_string(value, types)
            except ValueError:
                pass
            else:
                cleaned = candidate

        matched = False
        for expected in types:
            try:
                if _matches_type(cleaned, expected):
                    matched = True
                    break
            except ValueError as exc:
                raise SchemaValidationError(path, str(exc)) from exc
        if not matched:
            expected_text = " or ".join(types)
            raise SchemaValidationError(
                path,
                f"expected {expected_text}, got {_type_name(value)}",
            )
        if cleaned is not value:
            repairs.append(
                {
                    "path": path,
                    "from": value,
                    "to": cleaned,
                    "policy": "json_number",
                }
            )

    if "enum" in schema:
        choices = schema["enum"]
        if not isinstance(choices, list):
            raise SchemaValidationError(path, "enum must be an array")
        if not any(_json_equal(cleaned, choice) for choice in choices):
            raise SchemaValidationError(path, "value is not in enum")

    if isinstance(cleaned, dict):
        properties = schema.get("properties")
        if properties is not None and not isinstance(properties, dict):
            raise SchemaValidationError(path, "properties must be an object")
        if properties == {} and cleaned:
            raise SchemaValidationError(path, "empty properties schema accepts no arguments")

        required = schema.get("required", [])
        if not isinstance(required, list) or any(
            not isinstance(key, str) for key in required
        ):
            raise SchemaValidationError(path, "required must be an array of strings")
        for key in required:
            if key not in cleaned:
                raise SchemaValidationError(path, f"missing required property: {key}")

        additional = schema.get("additionalProperties", True)
        if not isinstance(additional, (bool, dict)):
            raise SchemaValidationError(
                path, "additionalProperties must be a boolean or schema"
            )
        result = {}
        for key, item in cleaned.items():
            item_path = _property_path(path, key)
            if properties is not None and key in properties:
                result[key] = _validate(
                    item, properties[key], item_path, numeric_policy, repairs
                )
            elif additional is False:
                raise SchemaValidationError(item_path, "additional property is not allowed")
            elif isinstance(additional, dict):
                result[key] = _validate(
                    item, additional, item_path, numeric_policy, repairs
                )
            else:
                result[key] = copy.deepcopy(item)
        cleaned = result

    if isinstance(cleaned, list) and "items" in schema:
        items = schema["items"]
        if not isinstance(items, dict):
            raise SchemaValidationError(path, "items must be a schema object")
        cleaned = [
            _validate(item, items, f"{path}[{index}]", numeric_policy, repairs)
            for index, item in enumerate(cleaned)
        ]

    return cleaned


def validate_value(
    value: Any,
    schema: Dict[str, Any],
    *,
    numeric_string_policy: Any = False,
) -> Any:
    """Return a validated deep-cleaned value or raise SchemaValidationError.

    The optional ``json_number`` policy accepts only canonical ASCII base-10
    integer/decimal strings, without whitespace, leading zeroes, exponents, or
    other coercions. Booleans are never treated as numbers or strings.
    """

    numeric_policy = _numeric_policy_enabled(numeric_string_policy)
    return _validate(value, schema, "$", numeric_policy, [])


def _tool_map(row: Dict[str, Any]) -> Tuple[Optional[Dict[str, Dict[str, Any]]], Optional[str]]:
    tools = row.get("tools", row.get("offered_tools", []))
    if tools is None:
        tools = []
    if not isinstance(tools, list):
        return None, "invalid_tools"
    offered: Dict[str, Dict[str, Any]] = {}
    for index, spec in enumerate(tools):
        if not isinstance(spec, dict):
            return None, f"invalid_tool:{index}"
        function = spec.get("function", spec)
        if not isinstance(function, dict):
            return None, f"invalid_tool:{index}"
        name = function.get("name")
        if not isinstance(name, str) or not name:
            return None, f"invalid_tool:{index}"
        if name in offered:
            return None, f"duplicate_tool:{name}"
        parameters = function.get(
            "parameters", {"type": "object", "properties": {}}
        )
        if not isinstance(parameters, dict):
            return None, f"invalid_tool_schema:{name}"
        offered[name] = parameters
    return offered, None


def _gold_call_container(row: Dict[str, Any]) -> Tuple[Optional[str], Any, List[Any]]:
    if "gold_calls" in row:
        field, container = "gold_calls", row["gold_calls"]
    elif "gold_call" in row:
        field, container = "gold_call", row["gold_call"]
    elif "gold" in row and isinstance(row["gold"], (list, dict)):
        field, container = "gold", row["gold"]
    else:
        return None, None, []
    if container is None:
        return field, container, []
    if isinstance(container, dict):
        return field, container, [container]
    if isinstance(container, list):
        return field, container, container
    return field, container, []


def _call_parts(call: Dict[str, Any]) -> Tuple[Optional[str], Any, Optional[str], Optional[str]]:
    if "function" in call:
        if "name" in call or not isinstance(call["function"], dict):
            return None, None, None, None
        function = call["function"]
        name = function.get("name")
        has_arguments = "arguments" in function
        has_args = "args" in function
        if has_arguments and has_args:
            return None, None, None, None
        argument_key = "arguments" if has_arguments else "args" if has_args else None
        arguments = function[argument_key] if argument_key else {}
        return name, arguments, argument_key, "function"
    has_arguments = "arguments" in call
    has_args = "args" in call
    if has_arguments and has_args:
        return None, None, None, None
    argument_key = "arguments" if has_arguments else "args" if has_args else None
    arguments = call[argument_key] if argument_key else {}
    return call.get("name"), arguments, argument_key, None


def _contains_explicit_error(value: Any) -> bool:
    if not isinstance(value, dict):
        return False
    for key, item in value.items():
        if key in _ERROR_KEYS or key == "error_message":
            if item is not None and item is not False and item != "":
                return True
        if key == "status" and normalized(item) in _ERROR_STATUSES:
            return True
    for key in ("response", "result", "observation"):
        if _contains_explicit_error(value.get(key)):
            return True
    return False


def _previous_candidates(previous_call: Dict[str, Any]) -> List[Dict[str, Any]]:
    candidates = [previous_call]
    for key in ("call", "tool_call", "gold_call"):
        nested = previous_call.get(key)
        if isinstance(nested, dict):
            candidates.append(nested)
    stripped = {
        key: value
        for key, value in previous_call.items()
        if key not in _PREVIOUS_METADATA_KEYS
    }
    candidates.append(stripped)
    return candidates


def _is_exact_error_retry(
    row: Dict[str, Any], previous_call: Any, call: Dict[str, Any]
) -> bool:
    if not isinstance(previous_call, dict):
        return False
    explicit_error = _contains_explicit_error(previous_call) or bool(
        row.get("previous_error")
    )
    return explicit_error and any(
        _json_equal(candidate, call)
        for candidate in _previous_candidates(previous_call)
    )


def _install_arguments(
    call: Dict[str, Any], wrapper: Optional[str], argument_key: Optional[str], arguments: Any
) -> Dict[str, Any]:
    cleaned = copy.deepcopy(call)
    if argument_key is None:
        return cleaned
    if wrapper == "function":
        cleaned["function"][argument_key] = arguments
    else:
        cleaned[argument_key] = arguments
    return cleaned


def _repair_row(
    row: Any,
    previous_call: Any,
    numeric_string_policy: Any,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    if not isinstance(row, dict):
        return None, "invalid_row"
    numeric_policy = _numeric_policy_enabled(numeric_string_policy)
    unsupported = require_supported(row)
    if unsupported:
        return None, unsupported

    offered, reason = _tool_map(row)
    if reason:
        return None, reason
    field, container, calls = _gold_call_container(row)
    if field is not None and container is not None and not calls and not isinstance(container, list):
        return None, f"invalid_gold_calls:{field}"
    if any(not isinstance(call, dict) for call in calls):
        return None, f"invalid_gold_calls:{field}"

    cleaned_calls = []
    repairs: List[Dict[str, Any]] = []
    for index, call in enumerate(calls):
        name, arguments, argument_key, wrapper = _call_parts(call)
        if not isinstance(name, str) or not name:
            return None, f"ambiguous_call:{index}"
        if name not in offered:
            return None, f"unknown_tool:{name}"
        if _is_exact_error_retry(row, previous_call, call):
            return None, f"contradictory_retry:{name}"
        call_path = f"{field}[{index}]"
        try:
            cleaned_arguments = _validate(
                arguments,
                offered[name],
                f"{call_path}.arguments",
                numeric_policy,
                repairs,
            )
        except SchemaValidationError as exc:
            return None, f"schema:{name}:{exc}"
        cleaned_calls.append(
            _install_arguments(call, wrapper, argument_key, cleaned_arguments)
        )

    cleaned = copy.deepcopy(row)
    if field is not None and container is not None:
        cleaned[field] = cleaned_calls if isinstance(container, list) else cleaned_calls[0]
    if repairs:
        metadata = cleaned.get("metadata")
        if metadata is None:
            metadata = {}
        if not isinstance(metadata, dict):
            raise ValueError("row metadata must be an object to record repairs")
        metadata = copy.deepcopy(metadata)
        metadata["numeric_string_policy"] = "json_number"
        metadata["numeric_string_normalizations"] = repairs
        cleaned["metadata"] = metadata
    return cleaned, None


def repair_tool_row(
    row: Any,
    previous_call: Any = None,
    *,
    numeric_string_policy: Any = False,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Validate and clean all gold calls, returning ``(row, None)`` or ``(None, reason)``."""

    return _repair_row(row, previous_call, numeric_string_policy)


def repair_customer_row(
    row: Any,
    previous_call: Any = None,
    *,
    numeric_string_policy: Any = False,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Apply tool schema checks without deleting escalation or other action types."""

    return _repair_row(row, previous_call, numeric_string_policy)


def _is_heldout(row: Dict[str, Any]) -> bool:
    return row.get("heldout") is True or normalized(row.get("split", "")) == "heldout"


def _primary_action_name(row: Dict[str, Any]) -> str:
    _, _, calls = _gold_call_container(row)
    if calls and isinstance(calls[0], dict):
        name, _, _, _ = _call_parts(calls[0])
        if isinstance(name, str):
            return name
    action = row.get("action", row.get("tool_name", ""))
    return action if isinstance(action, str) else ""


def _with_category(row: Dict[str, Any], category: str) -> Dict[str, Any]:
    cleaned = copy.deepcopy(row)
    metadata = cleaned.get("metadata")
    if metadata is None:
        metadata = {}
    if not isinstance(metadata, dict):
        raise ValueError("row metadata must be an object to record its category")
    metadata = copy.deepcopy(metadata)
    metadata["category"] = category
    cleaned["metadata"] = metadata
    return cleaned


def _quota_counts(total: int, quotas: Dict[str, float]) -> Dict[str, int]:
    raw = {category: total * fraction for category, fraction in quotas.items()}
    counts = {category: math.floor(value) for category, value in raw.items()}
    remainder = total - sum(counts.values())
    order = sorted(
        quotas,
        key=lambda category: (-(raw[category] - counts[category]), category),
    )
    for category in order[:remainder]:
        counts[category] += 1
    return counts


def _sampling_key(row: Dict[str, Any], seed: Any, index: int) -> Tuple[str, str, int]:
    canonical = json.dumps(
        row,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    digest = stable_hash(f"{seed}\0{canonical}".encode("utf-8"))
    return digest, canonical, index


def action_quotas(
    rows: Sequence[Dict[str, Any]],
    quotas: Dict[str, float],
    seed: Any,
    *,
    target_total: Optional[int] = None,
    numeric_string_policy: Any = False,
) -> List[Dict[str, Any]]:
    """Filter rows, retain valid heldout rows, and sample the training mixture.

    Quotas are nonnegative fractions summing to one. The requested training
    total is the number of valid training rows; integer allocations use largest
    remainders. A shortage raises QuotaError rather than changing the mixture.
    """

    _numeric_policy_enabled(numeric_string_policy)
    if not isinstance(quotas, dict) or not quotas:
        raise ValueError("quotas must be a nonempty category-to-fraction mapping")
    for category, fraction in quotas.items():
        if (
            not isinstance(category, str)
            or not category
            or isinstance(fraction, bool)
            or not isinstance(fraction, (int, float))
            or not math.isfinite(fraction)
            or fraction < 0
        ):
            raise ValueError("quota categories must be named and fractions nonnegative/finite")
    if not math.isclose(sum(quotas.values()), 1.0, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError("quota fractions must sum to 1")

    prepared = []
    for source_index, row in enumerate(rows):
        cleaned, _ = repair_customer_row(
            row, numeric_string_policy=numeric_string_policy
        )
        if cleaned is None:
            continue
        category = action_category(_primary_action_name(cleaned))
        cleaned = _with_category(cleaned, category)
        prepared.append(
            {
                "row": cleaned,
                "category": category,
                "heldout": _is_heldout(cleaned),
                "source_index": source_index,
            }
        )

    training = [item for item in prepared if not item["heldout"]]
    if target_total is None:
        target_total = len(training)
    if isinstance(target_total, bool) or not isinstance(target_total, int) or not 0 <= target_total <= len(training):
        raise ValueError(f"target_total must be between zero and {len(training)}")
    counts = _quota_counts(target_total, quotas)
    selected = {
        id(item)
        for item in prepared
        if item["heldout"]
    }
    for category, required in counts.items():
        candidates = [
            item for item in training if item["category"] == category
        ]
        if len(candidates) < required:
            raise QuotaError(
                f"insufficient_category:{category}:required={required},available={len(candidates)}"
            )
        ranked = sorted(
            candidates,
            key=lambda item: _sampling_key(
                item["row"], seed, item["source_index"]
            ),
        )
        selected.update(id(item) for item in ranked[:required])

    return [item["row"] for item in prepared if id(item) in selected]


__all__ = [
    "QuotaError",
    "SchemaValidationError",
    "action_quotas",
    "repair_customer_row",
    "repair_tool_row",
    "validate_value",
]
