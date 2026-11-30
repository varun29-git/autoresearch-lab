"""Append-only experiment records with explicit provenance and measurement state."""

from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import re
from typing import Any, Mapping

DEFAULT_REGISTRY_PATH = (
    Path(__file__).resolve().parents[1] / "results" / "experiment_registry.jsonl"
)

MEASUREMENT_STATUSES = frozenset({"completed", "failed"})
METADATA_ONLY_STATUSES = frozenset({"historical", "unrun"})
STATUSES = MEASUREMENT_STATUSES | METADATA_ONLY_STATUSES

REQUIRED_FIELDS = (
    "experiment_id",
    "candidate_revision",
    "checkpoint_revision",
    "source_commit",
    "dataset_manifest",
    "dataset_manifest_sha256",
    "tokenizer_version",
    "tokenizer_sha256",
    "config",
    "hardware",
    "precision",
    "training_steps",
    "wall_time_seconds",
    "memory",
    "evaluation",
    "limitations",
    "artifacts",
    "status",
)

_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_EXPERIMENT_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,255}$")


class RegistryError(ValueError):
    """Base class for registry validation and storage errors."""


class RegistryValidationError(RegistryError):
    """An experiment record does not satisfy the registry schema."""


class DuplicateExperimentError(RegistryError):
    """An append would reuse an existing immutable experiment ID."""


class RegistryCorruptionError(RegistryError):
    """The existing JSONL registry is invalid."""


def _json_bytes(value: Mapping[str, Any]) -> bytes:
    try:
        text = json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        )
    except (TypeError, ValueError) as exc:
        raise RegistryValidationError(f"record is not finite JSON: {exc}") from exc
    return text.encode("utf-8")


def _require_text(record: Mapping[str, Any], field: str) -> None:
    value = record[field]
    if not isinstance(value, str) or not value.strip():
        raise RegistryValidationError(f"{field} must be a non-empty string")


def _require_sha256(record: Mapping[str, Any], field: str) -> None:
    value = record[field]
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        raise RegistryValidationError(f"{field} must be a lowercase SHA-256 hex digest")


def _optional_nonnegative_number(value: Any, field: str) -> None:
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RegistryValidationError(f"{field} must be a non-negative number or null")
    if not math.isfinite(value) or value < 0:
        raise RegistryValidationError(f"{field} must be a non-negative finite number or null")


def validate_experiment(record: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and detach a record without changing its provenance fields."""
    if not isinstance(record, Mapping):
        raise RegistryValidationError("experiment record must be a JSON object")
    missing = [field for field in REQUIRED_FIELDS if field not in record]
    if missing:
        raise RegistryValidationError(f"missing required fields: {', '.join(missing)}")

    normalized = json.loads(_json_bytes(record).decode("utf-8"))
    _require_text(normalized, "experiment_id")
    if not _EXPERIMENT_ID.fullmatch(normalized["experiment_id"]):
        raise RegistryValidationError(
            "experiment_id must start with an alphanumeric character and contain only "
            "alphanumerics, '.', '_', '/', or '-'"
        )
    for field in (
        "candidate_revision",
        "source_commit",
        "dataset_manifest",
        "tokenizer_version",
        "precision",
    ):
        _require_text(normalized, field)
    for field in ("dataset_manifest_sha256", "tokenizer_sha256"):
        _require_sha256(normalized, field)

    status = normalized["status"]
    if status not in STATUSES:
        raise RegistryValidationError(f"status must be one of {sorted(STATUSES)}")
    if status in MEASUREMENT_STATUSES:
        _require_text(normalized, "checkpoint_revision")
    elif normalized["checkpoint_revision"] is not None:
        _require_text(normalized, "checkpoint_revision")

    if not isinstance(normalized["config"], dict):
        raise RegistryValidationError("config must be a JSON object")
    hardware = normalized["hardware"]
    if isinstance(hardware, str):
        _require_text(normalized, "hardware")
    elif not isinstance(hardware, dict) or not hardware:
        raise RegistryValidationError("hardware must be a non-empty string or JSON object")

    steps = normalized["training_steps"]
    if steps is not None and (
        isinstance(steps, bool) or not isinstance(steps, int) or steps < 0
    ):
        raise RegistryValidationError("training_steps must be a non-negative integer or null")
    if status == "completed" and steps is None:
        raise RegistryValidationError("completed experiments require training_steps")

    _optional_nonnegative_number(normalized["wall_time_seconds"], "wall_time_seconds")
    if status == "completed" and normalized["wall_time_seconds"] is None:
        raise RegistryValidationError("completed experiments require wall_time_seconds")

    memory = normalized["memory"]
    if memory is not None and not isinstance(memory, dict):
        _optional_nonnegative_number(memory, "memory")
    if status == "completed" and memory is None:
        raise RegistryValidationError("completed experiments require memory")

    evaluation = normalized["evaluation"]
    if evaluation is not None and not isinstance(evaluation, dict):
        raise RegistryValidationError("evaluation must be a JSON object or null")
    if status == "completed" and not evaluation:
        raise RegistryValidationError("completed experiments require evaluation measurements")

    limitations = normalized["limitations"]
    if not isinstance(limitations, list) or any(
        not isinstance(item, str) or not item.strip() for item in limitations
    ):
        raise RegistryValidationError("limitations must be a list of non-empty strings")

    artifacts = normalized["artifacts"]
    if not isinstance(artifacts, list):
        raise RegistryValidationError("artifacts must be a list")
    for index, artifact in enumerate(artifacts):
        if not isinstance(artifact, dict):
            raise RegistryValidationError(f"artifacts[{index}] must be a JSON object")
        locations = [field for field in ("path", "uri") if field in artifact]
        if len(locations) != 1:
            raise RegistryValidationError(
                f"artifacts[{index}] requires exactly one of path or uri"
            )
        location = artifact[locations[0]]
        if not isinstance(location, str) or not location.strip():
            raise RegistryValidationError(
                f"artifacts[{index}].{locations[0]} must be a non-empty string"
            )
        digest = artifact.get("sha256")
        if not isinstance(digest, str) or not _SHA256.fullmatch(digest):
            raise RegistryValidationError(
                f"artifacts[{index}].sha256 must be a lowercase SHA-256 hex digest"
            )
    return normalized


class ExperimentRegistry:
    """JSONL registry supporting append and reads, but no update or deletion."""

    def __init__(self, path: str | os.PathLike[str] = DEFAULT_REGISTRY_PATH):
        self.path = Path(path)
        self.lock_path = self.path.with_name(self.path.name + ".lock")

    @contextmanager
    def _locked(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open("a+b") as lock_file:
            try:
                import fcntl

                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            except ImportError:
                pass
            try:
                yield
            finally:
                try:
                    import fcntl

                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
                except ImportError:
                    pass

    def _read_unlocked(self) -> list[dict[str, Any]]:
        try:
            raw = self.path.read_bytes()
        except FileNotFoundError:
            return []
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise RegistryCorruptionError("registry is not valid UTF-8") from exc
        records = []
        seen = set()
        for line_number, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                raise RegistryCorruptionError(f"blank registry line {line_number}")
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise RegistryCorruptionError(
                    f"invalid registry JSON at line {line_number}: {exc.msg}"
                ) from exc
            if not isinstance(record, dict) or not isinstance(
                record.get("experiment_id"), str
            ):
                raise RegistryCorruptionError(
                    f"registry line {line_number} has no experiment_id"
                )
            experiment_id = record["experiment_id"]
            if experiment_id in seen:
                raise RegistryCorruptionError(
                    f"duplicate experiment_id in registry: {experiment_id}"
                )
            seen.add(experiment_id)
            records.append(record)
        return records

    def append(self, record: Mapping[str, Any]) -> dict[str, Any]:
        """Append one record, rejecting an existing ID even if all content matches."""
        normalized = validate_experiment(record)
        payload = _json_bytes(normalized) + b"\n"
        with self._locked():
            records = self._read_unlocked()
            experiment_id = normalized["experiment_id"]
            if any(item["experiment_id"] == experiment_id for item in records):
                raise DuplicateExperimentError(
                    f"experiment_id is immutable and already exists: {experiment_id}"
                )
            with self.path.open("ab") as output:
                output.write(payload)
                output.flush()
                os.fsync(output.fileno())
        return deepcopy(normalized)

    def list(self) -> list[dict[str, Any]]:
        with self._locked():
            return deepcopy(self._read_unlocked())

    def get(self, experiment_id: str) -> dict[str, Any] | None:
        with self._locked():
            for record in self._read_unlocked():
                if record["experiment_id"] == experiment_id:
                    return deepcopy(record)
        return None


def append_experiment(
    record: Mapping[str, Any],
    path: str | os.PathLike[str] = DEFAULT_REGISTRY_PATH,
) -> dict[str, Any]:
    return ExperimentRegistry(path).append(record)


def load_experiments(
    path: str | os.PathLike[str] = DEFAULT_REGISTRY_PATH,
) -> list[dict[str, Any]]:
    return ExperimentRegistry(path).list()
