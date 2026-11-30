"""Deterministic, read-only inspection of JSONL text datasets.

All length and content signals are proxies or heuristics. No input text is
normalized, repaired, filtered in place, or written back to its source.
"""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import re
import unicodedata
from typing import Any, Iterable, Mapping, Sequence

SCHEMA_VERSION = "compact.data_manifest.v1"
TOOL_VERSION = "1.0.0"

DEFAULT_CONFIGURATION: dict[str, Any] = {
    "version": 1,
    "token_proxy": "unicode_whitespace_split_v1",
    "sentence_proxy": "terminal_punctuation_or_newline_split_v1",
    "quality_filtering": {
        "min_characters": 1,
        "max_characters": None,
        "min_whitespace_token_proxies": 1,
        "max_whitespace_token_proxies": None,
        "reject_exact_duplicates": True,
        "reject_holdout_contamination": True,
        "require_nfc": False,
        "reject_control_characters": False,
        "allowed_licenses": None,
        "allowed_permitted_use": None,
    },
}

_NOTES = {
    "language_and_script": (
        "language_label is supplied metadata. Unicode script observation is not language "
        "identification and cannot distinguish Hindi from Marathi."
    ),
    "token_proxy": (
        "Whitespace-delimited token proxies are diagnostic units, not model tokenizer tokens."
    ),
    "heuristics": (
        "math, code, and technical signals are simple pattern-matching heuristics, not "
        "validated semantic classifications."
    ),
    "licensing": (
        "Missing or unknown license/permitted-use metadata never grants commercial approval. "
        "Commercial approval is true only for an explicit commercial permission value."
    ),
    "text_handling": (
        "Text is hashed and inspected exactly as decoded. NFC is diagnostic only; invalid "
        "UTF-8 and other text errors are never silently repaired."
    ),
}

_SCRIPT_NAMES = (
    "LATIN",
    "GREEK",
    "CYRILLIC",
    "ARMENIAN",
    "HEBREW",
    "ARABIC",
    "SYRIAC",
    "THAANA",
    "NKO",
    "DEVANAGARI",
    "BENGALI",
    "GURMUKHI",
    "GUJARATI",
    "ORIYA",
    "TAMIL",
    "TELUGU",
    "KANNADA",
    "MALAYALAM",
    "SINHALA",
    "THAI",
    "LAO",
    "TIBETAN",
    "MYANMAR",
    "GEORGIAN",
    "HANGUL",
    "ETHIOPIC",
    "CHEROKEE",
    "MONGOLIAN",
    "KHMER",
    "HIRAGANA",
    "KATAKANA",
    "BOPOMOFO",
    "HAN",
)

_MATH_RE = re.compile(
    r"(?:\\(?:frac|sum|sqrt|int)\b|\b\d+(?:\.\d+)?\s*[=+*/^<>]\s*\d+|[∑∏√∞≈≠≤≥])",
    re.IGNORECASE,
)
_CODE_RE = re.compile(
    r"(?:```|<\/?[a-z][^>]*>|\b(?:def|class|function|import|return|const|let|var)\b|"
    r"#include\b|\b(?:SELECT|FROM|WHERE)\b)",
    re.IGNORECASE,
)
_TECHNICAL_RE = re.compile(
    r"(?:\b(?:algorithm|api|cpu|gpu|tensor|theorem|experiment|database|compiler|neural|"
    r"oxygen|quantum|voltage|protocol)\b|"
    r"\b\d+(?:\.\d+)?\s?(?:kg|km|ms|mhz|ghz|gb|v|w|mol)\b)",
    re.IGNORECASE,
)
_SENTENCE_SPLIT_RE = re.compile(r"[.!?।॥]+|\n+")
_COMMERCIAL_PERMISSION_VALUES = frozenset(
    {
        "commercial",
        "commercial use",
        "commercial-use",
        "commercial_use",
        "commercial use allowed",
        "commercial-use-allowed",
        "commercial_use_allowed",
        "commercial and non-commercial",
        "commercial_and_non_commercial",
    }
)
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class ManifestError(ValueError):
    """Base class for manifest validation and provenance errors."""


class ManifestInputError(ManifestError):
    """Input configuration or holdout data cannot be inspected safely."""


class TranslationProvenanceError(ManifestError):
    """Translation-output designation or source-manifest verification failed."""


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def manifest_checksum(manifest: Mapping[str, Any]) -> str:
    body = dict(manifest)
    body.pop("manifest_sha256", None)
    return sha256_bytes(canonical_json_bytes(body))


def serialize_manifest(manifest: Mapping[str, Any]) -> bytes:
    """Serialize deterministically; the trailing newline is outside the checksum."""
    return canonical_json_bytes(manifest) + b"\n"


def verify_manifest_checksum(
    manifest: Mapping[str, Any], expected_sha256: str | None = None
) -> bool:
    supplied = manifest.get("manifest_sha256")
    if not isinstance(supplied, str) or not _SHA256.fullmatch(supplied):
        return False
    actual = manifest_checksum(manifest)
    if not hmac.compare_digest(supplied, actual):
        return False
    return expected_sha256 is None or hmac.compare_digest(expected_sha256, actual)


def _metadata(value: Any) -> str:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return "unknown"


def _commercial_use_approved(permitted_use: str) -> bool:
    return permitted_use.strip().casefold() in _COMMERCIAL_PERMISSION_VALUES


def _script_observation(text: str) -> dict[str, Any]:
    counts: Counter[str] = Counter()
    for character in text:
        if unicodedata.category(character)[0] not in {"L", "M"}:
            continue
        name = unicodedata.name(character, "")
        script = next(
            (prefix.title() for prefix in _SCRIPT_NAMES if name.startswith(prefix + " ")),
            "Unknown",
        )
        counts[script] += 1
    ordered = dict(sorted(counts.items()))
    return {"observed_scripts": sorted(ordered), "character_counts": ordered}


def _control_diagnostics(text: str) -> dict[str, Any]:
    counts: Counter[str] = Counter(character for character in text if _is_control(character))
    by_codepoint = {
        f"U+{ord(character):04X}": {
            "category": unicodedata.category(character),
            "count": count,
        }
        for character, count in sorted(counts.items(), key=lambda item: ord(item[0]))
    }
    return {"total": sum(counts.values()), "by_codepoint": by_codepoint}


def _is_control(character: str) -> bool:
    return unicodedata.category(character) in {"Cc", "Cf", "Cs"}


def _lengths(text: str) -> dict[str, Any]:
    sentence_lengths = [
        len(sentence.strip())
        for sentence in _SENTENCE_SPLIT_RE.split(text)
        if sentence.strip()
    ]
    token_lengths = [len(token) for token in text.split()]
    return {
        "characters": len(text),
        "sentence_proxy_count": len(sentence_lengths),
        "sentence_proxy_lengths_characters": sentence_lengths,
        "whitespace_token_proxy_count": len(token_lengths),
        "whitespace_token_proxy_lengths_characters": token_lengths,
    }


def _heuristics(text: str) -> dict[str, bool]:
    return {
        "math": _MATH_RE.search(text) is not None,
        "code": _CODE_RE.search(text) is not None,
        "technical": _TECHNICAL_RE.search(text) is not None,
    }


def _validate_bound(value: Any, field: str) -> None:
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ManifestInputError(f"quality_filtering.{field} must be a non-negative integer or null")


def _configuration(overrides: Mapping[str, Any] | None) -> dict[str, Any]:
    if overrides is None:
        overrides = {}
    if not isinstance(overrides, Mapping):
        raise ManifestInputError("configuration must be a JSON object")
    unknown = set(overrides) - set(DEFAULT_CONFIGURATION)
    if unknown:
        raise ManifestInputError(f"unknown configuration fields: {sorted(unknown)}")
    config = deepcopy(DEFAULT_CONFIGURATION)
    for field in ("version", "token_proxy", "sentence_proxy"):
        if field in overrides:
            config[field] = overrides[field]
    quality_overrides = overrides.get("quality_filtering", {})
    if not isinstance(quality_overrides, Mapping):
        raise ManifestInputError("quality_filtering must be a JSON object")
    unknown_quality = set(quality_overrides) - set(config["quality_filtering"])
    if unknown_quality:
        raise ManifestInputError(
            f"unknown quality_filtering fields: {sorted(unknown_quality)}"
        )
    config["quality_filtering"].update(quality_overrides)
    quality = config["quality_filtering"]
    if config["version"] != 1:
        raise ManifestInputError("configuration.version must be 1")
    for field in ("token_proxy", "sentence_proxy"):
        if config[field] != DEFAULT_CONFIGURATION[field]:
            raise ManifestInputError(f"unsupported {field}: {config[field]}")
    for field in (
        "min_characters",
        "max_characters",
        "min_whitespace_token_proxies",
        "max_whitespace_token_proxies",
    ):
        _validate_bound(quality[field], field)
    for lower, upper in (
        ("min_characters", "max_characters"),
        ("min_whitespace_token_proxies", "max_whitespace_token_proxies"),
    ):
        if quality[upper] is not None and quality[lower] > quality[upper]:
            raise ManifestInputError(f"{lower} cannot exceed {upper}")
    for field in (
        "reject_exact_duplicates",
        "reject_holdout_contamination",
        "require_nfc",
        "reject_control_characters",
    ):
        if not isinstance(quality[field], bool):
            raise ManifestInputError(f"quality_filtering.{field} must be boolean")
    for field in ("allowed_licenses", "allowed_permitted_use"):
        values = quality[field]
        if values is None:
            continue
        if not isinstance(values, list) or any(
            not isinstance(value, str) or not value.strip() for value in values
        ):
            raise ManifestInputError(
                f"quality_filtering.{field} must be null or a list of non-empty strings"
            )
        quality[field] = sorted(set(values))
    return config


def _error_record(
    source_file_index: int,
    line_number: int,
    raw_line_sha256: str,
    kind: str,
) -> dict[str, Any]:
    return {
        "source_file_index": source_file_index,
        "line_number": line_number,
        "record_status": "read_error",
        "source_uri": "unknown",
        "license": "unknown",
        "permitted_use": "unknown",
        "commercial_use_approved": False,
        "language_label": "unknown",
        "script_observation": None,
        "domain": "unknown",
        "synthetic_or_human": "unknown",
        "text_sha256": None,
        "raw_line_sha256": raw_line_sha256,
        "read_error": {"kind": kind},
        "is_nfc": None,
        "control_characters": None,
        "lengths": None,
        "heuristic_signals": None,
        "exact_duplicate": None,
        "holdout_contaminated": None,
        "quality": {"accepted": False, "rejection_reasons": [kind]},
    }


def _quality_reasons(
    record: Mapping[str, Any], quality: Mapping[str, Any]
) -> list[str]:
    reasons = []
    lengths = record["lengths"]
    if lengths["characters"] < quality["min_characters"]:
        reasons.append("too_few_characters")
    if (
        quality["max_characters"] is not None
        and lengths["characters"] > quality["max_characters"]
    ):
        reasons.append("too_many_characters")
    if lengths["whitespace_token_proxy_count"] < quality["min_whitespace_token_proxies"]:
        reasons.append("too_few_whitespace_token_proxies")
    if (
        quality["max_whitespace_token_proxies"] is not None
        and lengths["whitespace_token_proxy_count"]
        > quality["max_whitespace_token_proxies"]
    ):
        reasons.append("too_many_whitespace_token_proxies")
    if quality["require_nfc"] and not record["is_nfc"]:
        reasons.append("not_nfc")
    if quality["reject_control_characters"] and record["control_characters"]["total"]:
        reasons.append("control_characters")
    if (
        quality["allowed_licenses"] is not None
        and record["license"] not in quality["allowed_licenses"]
    ):
        reasons.append("license_not_allowed")
    if (
        quality["allowed_permitted_use"] is not None
        and record["permitted_use"] not in quality["allowed_permitted_use"]
    ):
        reasons.append("permitted_use_not_allowed")
    if quality["reject_holdout_contamination"] and record["holdout_contaminated"]:
        reasons.append("holdout_contamination")
    return reasons


def _inspect_record(
    value: Any,
    source_file_index: int,
    line_number: int,
    raw_line_sha256: str,
    holdout_texts: Mapping[str, set[str]],
    quality: Mapping[str, Any],
) -> dict[str, Any]:
    if not isinstance(value, dict) or not isinstance(value.get("text"), str):
        return _error_record(
            source_file_index, line_number, raw_line_sha256, "invalid_record"
        )
    text = value["text"]
    permitted_use = _metadata(value.get("permitted_use"))
    text_sha256 = sha256_bytes(text.encode("utf-8"))
    contaminated = text in holdout_texts.get(text_sha256, set())
    record = {
        "source_file_index": source_file_index,
        "line_number": line_number,
        "record_status": "ok",
        "source_uri": _metadata(value.get("source_uri")),
        "license": _metadata(value.get("license")),
        "permitted_use": permitted_use,
        "commercial_use_approved": _commercial_use_approved(permitted_use),
        "language_label": _metadata(value.get("language_label")),
        "script_observation": _script_observation(text),
        "domain": _metadata(value.get("domain")),
        "synthetic_or_human": _metadata(value.get("synthetic_or_human")),
        "text_sha256": text_sha256,
        "_text": text,
        "raw_line_sha256": raw_line_sha256,
        "read_error": None,
        "is_nfc": unicodedata.is_normalized("NFC", text),
        "control_characters": _control_diagnostics(text),
        "lengths": _lengths(text),
        "heuristic_signals": _heuristics(text),
        "exact_duplicate": None,
        "holdout_contaminated": contaminated,
        "quality": {"accepted": False, "rejection_reasons": []},
    }
    reasons = _quality_reasons(record, quality)
    record["quality"] = {"accepted": not reasons, "rejection_reasons": reasons}
    return record


def _raw_lines(raw: bytes) -> list[bytes]:
    if not raw:
        return []
    lines = raw.split(b"\n")
    if lines[-1] == b"":
        lines.pop()
    return [line[:-1] if line.endswith(b"\r") else line for line in lines]


def _read_source(
    path: str | os.PathLike[str],
    source_file_index: int,
    holdout_texts: Mapping[str, set[str]],
    quality: Mapping[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    display_path = os.fspath(path)
    source = {
        "path": display_path,
        "sha256": None,
        "size_bytes": None,
        "line_count": 0,
        "read_error": None,
    }
    try:
        raw = Path(path).read_bytes()
    except OSError as exc:
        source["read_error"] = {"kind": type(exc).__name__}
        return source, []
    source["sha256"] = sha256_bytes(raw)
    source["size_bytes"] = len(raw)
    records = []
    for line_number, line in enumerate(_raw_lines(raw), start=1):
        line_sha256 = sha256_bytes(line)
        if not line.strip():
            records.append(
                _error_record(source_file_index, line_number, line_sha256, "blank_line")
            )
            continue
        try:
            decoded = line.decode("utf-8", errors="strict")
        except UnicodeDecodeError:
            records.append(
                _error_record(source_file_index, line_number, line_sha256, "invalid_utf8")
            )
            continue
        try:
            value = json.loads(decoded)
        except json.JSONDecodeError:
            records.append(
                _error_record(source_file_index, line_number, line_sha256, "invalid_json")
            )
            continue
        records.append(
            _inspect_record(
                value,
                source_file_index,
                line_number,
                line_sha256,
                holdout_texts,
                quality,
            )
        )
    source["line_count"] = len(records)
    return source, records


def _read_holdout(path: str | os.PathLike[str]) -> tuple[dict[str, Any], dict[str, set[str]]]:
    display_path = os.fspath(path)
    try:
        raw = Path(path).read_bytes()
    except OSError as exc:
        raise ManifestInputError(f"cannot read holdout {display_path}: {type(exc).__name__}") from exc
    texts: dict[str, set[str]] = {}
    text_count = 0
    for line_number, line in enumerate(_raw_lines(raw), start=1):
        if not line.strip():
            raise ManifestInputError(f"holdout {display_path}:{line_number}: blank line")
        try:
            value = json.loads(line.decode("utf-8", errors="strict"))
        except UnicodeDecodeError as exc:
            raise ManifestInputError(
                f"holdout {display_path}:{line_number}: invalid UTF-8"
            ) from exc
        except json.JSONDecodeError as exc:
            raise ManifestInputError(
                f"holdout {display_path}:{line_number}: invalid JSON"
            ) from exc
        if not isinstance(value, dict) or not isinstance(value.get("text"), str):
            raise ManifestInputError(
                f"holdout {display_path}:{line_number}: text must be a string"
            )
        text = value["text"]
        text_count += 1
        texts.setdefault(sha256_bytes(text.encode("utf-8")), set()).add(text)
    entry = {
        "path": display_path,
        "sha256": sha256_bytes(raw),
        "size_bytes": len(raw),
        "text_count": text_count,
        "unique_text_count": sum(len(values) for values in texts.values()),
        "text_sha256": sorted(texts),
    }
    return entry, texts


def _merge_holdouts(holdouts: Iterable[Mapping[str, set[str]]]) -> dict[str, set[str]]:
    merged: dict[str, set[str]] = {}
    for holdout in holdouts:
        for digest, texts in holdout.items():
            merged.setdefault(digest, set()).update(texts)
    return merged


def _distribution(values: Sequence[int]) -> dict[str, Any]:
    if not values:
        return {
            "count": 0,
            "min": None,
            "max": None,
            "mean": None,
            "p50": None,
            "p90": None,
            "p95": None,
            "p99": None,
        }
    ordered = sorted(values)

    def percentile(percent: int) -> int:
        return ordered[math.ceil(percent * len(ordered) / 100) - 1]

    return {
        "count": len(ordered),
        "min": ordered[0],
        "max": ordered[-1],
        "mean": sum(ordered) / len(ordered),
        "p50": percentile(50),
        "p90": percentile(90),
        "p95": percentile(95),
        "p99": percentile(99),
    }


def _apply_duplicates_and_summary(
    records: list[dict[str, Any]], config: Mapping[str, Any], source_files: list[dict[str, Any]]
) -> dict[str, Any]:
    valid = [record for record in records if record["record_status"] == "ok"]
    occurrences: Counter[str] = Counter(record["_text"] for record in valid)
    seen: Counter[str] = Counter()
    for record in records:
        if record["record_status"] != "ok":
            continue
        text = record["_text"]
        seen[text] += 1
        duplicate = {
            "occurrence": seen[text],
            "count": occurrences[text],
            "is_exact_duplicate": seen[text] > 1,
        }
        record["exact_duplicate"] = duplicate
        if (
            config["quality_filtering"]["reject_exact_duplicates"]
            and duplicate["is_exact_duplicate"]
        ):
            record["quality"]["rejection_reasons"].append("exact_duplicate")
            record["quality"]["accepted"] = False

    accepted = [record for record in valid if record["quality"]["accepted"]]
    rejection_counts = Counter(
        reason for record in records for reason in record["quality"]["rejection_reasons"]
    )
    unique_token_count = 0
    unique_seen = set()
    for record in valid:
        if record["_text"] not in unique_seen:
            unique_token_count += record["lengths"]["whitespace_token_proxy_count"]
            unique_seen.add(record["_text"])
    accepted_unique_token_count = 0
    accepted_unique_seen = set()
    for record in accepted:
        if record["_text"] not in accepted_unique_seen:
            accepted_unique_token_count += record["lengths"]["whitespace_token_proxy_count"]
            accepted_unique_seen.add(record["_text"])
    for record in valid:
        record.pop("_text")

    sentence_lengths = [
        length
        for record in valid
        for length in record["lengths"]["sentence_proxy_lengths_characters"]
    ]
    token_lengths = [
        length
        for record in valid
        for length in record["lengths"]["whitespace_token_proxy_lengths_characters"]
    ]
    contaminated_hashes = sorted(
        {record["text_sha256"] for record in valid if record["holdout_contaminated"]}
    )
    duplicate_group_count = sum(count > 1 for count in occurrences.values())
    return {
        "source_file_count": len(source_files),
        "source_read_error_count": sum(
            source["read_error"] is not None for source in source_files
        ),
        "line_count": len(records),
        "valid_text_record_count": len(valid),
        "read_error_record_count": len(records) - len(valid),
        "accepted_record_count": len(accepted),
        "rejected_record_count": len(records) - len(accepted),
        "rejection_reason_counts": dict(sorted(rejection_counts.items())),
        "unique_text_count": len(occurrences),
        "accepted_unique_text_count": len(accepted_unique_seen),
        "exact_duplicate_record_count": sum(
            count - 1 for count in occurrences.values() if count > 1
        ),
        "exact_duplicate_group_count": duplicate_group_count,
        "total_whitespace_token_proxy_count": sum(
            record["lengths"]["whitespace_token_proxy_count"] for record in valid
        ),
        "unique_text_whitespace_token_proxy_count": unique_token_count,
        "accepted_unique_text_whitespace_token_proxy_count": accepted_unique_token_count,
        "commercial_use_approved_record_count": sum(
            record["commercial_use_approved"] for record in valid
        ),
        "license_counts": dict(sorted(Counter(record["license"] for record in valid).items())),
        "language_label_counts": dict(
            sorted(Counter(record["language_label"] for record in valid).items())
        ),
        "heuristic_signal_counts": {
            label: sum(record["heuristic_signals"][label] for record in valid)
            for label in ("math", "code", "technical")
        },
        "control_character_count": sum(
            record["control_characters"]["total"] for record in valid
        ),
        "non_nfc_record_count": sum(not record["is_nfc"] for record in valid),
        "holdout_contamination": {
            "contaminated_record_count": sum(
                record["holdout_contaminated"] for record in valid
            ),
            "contaminated_unique_text_count": len(contaminated_hashes),
            "contaminated_text_sha256": contaminated_hashes,
        },
        "length_distributions": {
            "sentence_proxy_characters": _distribution(sentence_lengths),
            "whitespace_token_proxy_characters": _distribution(token_lengths),
            "whitespace_token_proxies_per_text": _distribution(
                [record["lengths"]["whitespace_token_proxy_count"] for record in valid]
            ),
            "sentence_proxies_per_text": _distribution(
                [record["lengths"]["sentence_proxy_count"] for record in valid]
            ),
        },
    }


def _verify_translation_manifest(
    path: str | os.PathLike[str] | None, expected_sha256: str | None
) -> dict[str, Any]:
    if path is None or expected_sha256 is None:
        raise TranslationProvenanceError(
            "translation_output requires translation_manifest_path and "
            "translation_manifest_sha256"
        )
    if not isinstance(expected_sha256, str) or not _SHA256.fullmatch(expected_sha256):
        raise TranslationProvenanceError(
            "translation_manifest_sha256 must be a lowercase SHA-256 hex digest"
        )
    display_path = os.fspath(path)
    try:
        raw = Path(path).read_bytes()
    except OSError as exc:
        raise TranslationProvenanceError(
            f"cannot read translation source manifest: {type(exc).__name__}"
        ) from exc
    actual_sha256 = sha256_bytes(raw)
    if not hmac.compare_digest(actual_sha256, expected_sha256):
        raise TranslationProvenanceError("translation source manifest checksum mismatch")
    try:
        supplied = json.loads(raw.decode("utf-8", errors="strict"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise TranslationProvenanceError(
            "translation source manifest is not strict UTF-8 JSON"
        ) from exc
    if not isinstance(supplied, dict):
        raise TranslationProvenanceError("translation source manifest must be a JSON object")
    internal_checksum_valid = None
    if "manifest_sha256" in supplied:
        internal_checksum_valid = verify_manifest_checksum(supplied)
        if not internal_checksum_valid:
            raise TranslationProvenanceError(
                "translation source manifest internal checksum is invalid"
            )
    return {
        "path": display_path,
        "sha256": actual_sha256,
        "internal_checksum_valid": internal_checksum_valid,
        "access": "read_only",
    }


def build_data_manifest(
    input_paths: Iterable[str | os.PathLike[str]],
    *,
    holdout_paths: Iterable[str | os.PathLike[str]] = (),
    configuration: Mapping[str, Any] | None = None,
    translation_output: bool = False,
    translation_manifest_path: str | os.PathLike[str] | None = None,
    translation_manifest_sha256: str | None = None,
) -> dict[str, Any]:
    """Inspect JSONL inputs and return a deterministic, self-checksummed manifest."""
    config = _configuration(configuration)
    inputs = list(input_paths)
    if not inputs:
        raise ManifestInputError("at least one input JSONL path is required")
    if not isinstance(translation_output, bool):
        raise ManifestInputError("translation_output must be boolean")
    translation_provenance = None
    if translation_output:
        # Provenance is verified before any translation input is opened.
        translation_provenance = _verify_translation_manifest(
            translation_manifest_path, translation_manifest_sha256
        )
    elif translation_manifest_path is not None or translation_manifest_sha256 is not None:
        raise TranslationProvenanceError(
            "translation manifest arguments require translation_output=True"
        )

    holdout_entries = []
    holdout_sets = []
    for path in holdout_paths:
        entry, texts = _read_holdout(path)
        holdout_entries.append(entry)
        holdout_sets.append(texts)
    holdout_texts = _merge_holdouts(holdout_sets)

    source_files = []
    records = []
    for source_file_index, path in enumerate(inputs):
        source, source_records = _read_source(
            path, source_file_index, holdout_texts, config["quality_filtering"]
        )
        source_files.append(source)
        records.extend(source_records)

    manifest_body = {
        "schema_version": SCHEMA_VERSION,
        "tool_version": TOOL_VERSION,
        "canonicalization": (
            "UTF-8 JSON, sorted object keys, compact separators, finite numbers; "
            "manifest_sha256 is computed after removing that field and before the output newline"
        ),
        "configuration": config,
        "configuration_sha256": sha256_bytes(canonical_json_bytes(config)),
        "notes": deepcopy(_NOTES),
        "usage": {
            "designation": "downstream-use" if translation_output else "source-inspection",
            "translation_output": translation_output,
            "translation_source_manifest": translation_provenance,
        },
        "source_files": source_files,
        "holdout_files": holdout_entries,
        "records": records,
    }
    manifest_body["summary"] = _apply_duplicates_and_summary(records, config, source_files)
    manifest_body["manifest_sha256"] = manifest_checksum(manifest_body)
    return manifest_body


def write_data_manifest(
    output_path: str | os.PathLike[str],
    input_paths: Iterable[str | os.PathLike[str]],
    **kwargs: Any,
) -> dict[str, Any]:
    """Build and write a manifest without overwriting any supplied input/provenance file."""
    inputs = list(input_paths)
    holdouts = list(kwargs.get("holdout_paths", ()))
    kwargs["holdout_paths"] = holdouts
    output = Path(output_path)
    output_resolved = output.resolve(strict=False)
    protected_paths = list(inputs) + holdouts
    if kwargs.get("translation_manifest_path") is not None:
        protected_paths.append(kwargs["translation_manifest_path"])
    for path in protected_paths:
        if Path(path).resolve(strict=False) == output_resolved:
            raise ManifestInputError("output manifest must not overwrite an input or supplied manifest")
    manifest = build_data_manifest(inputs, **kwargs)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(serialize_manifest(manifest))
    return manifest
