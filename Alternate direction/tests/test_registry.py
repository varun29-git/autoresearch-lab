"""Synthetic tests for the append-only Compact Intelligence experiment registry."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from compact.registry import (
    DEFAULT_REGISTRY_PATH,
    METADATA_ONLY_STATUSES,
    REQUIRED_FIELDS,
    DuplicateExperimentError,
    ExperimentRegistry,
    RegistryValidationError,
)


def make_record(experiment_id="candidate-001", status="completed"):
    measured = status in {"completed", "failed"}
    return {
        "experiment_id": experiment_id,
        "candidate_revision": "candidate-rev-7",
        "checkpoint_revision": "checkpoint-rev-3" if measured else None,
        "source_commit": "0123456789abcdef0123456789abcdef01234567",
        "dataset_manifest": "s3://example.invalid/dataset-manifest.json",
        "dataset_manifest_sha256": "a" * 64,
        "tokenizer_version": "synthetic-tokenizer-v1",
        "tokenizer_sha256": "b" * 64,
        "config": {"layers": 2, "seed": 17},
        "hardware": {"kind": "synthetic-cpu", "count": 1},
        "precision": "bf16",
        "training_steps": 20 if measured else None,
        "wall_time_seconds": 12.5 if measured else None,
        "memory": {"peak_bytes": 1024} if measured else None,
        "evaluation": {"synthetic_loss": 1.25} if status == "completed" else {},
        "limitations": ["Synthetic unit-test record; not a quality measurement."],
        "artifacts": [
            {"uri": "s3://example.invalid/checkpoint", "sha256": "c" * 64}
        ]
        if measured
        else [],
        "status": status,
    }


class RegistryTests(unittest.TestCase):
    def test_experiment_id_is_immutable_and_append_is_atomic(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "registry.jsonl"
            registry = ExperimentRegistry(path)
            original = make_record()
            registry.append(original)
            original_bytes = path.read_bytes()

            changed = deepcopy(original)
            changed["evaluation"]["synthetic_loss"] = 0.1
            with self.assertRaises(DuplicateExperimentError):
                registry.append(changed)

            self.assertEqual(path.read_bytes(), original_bytes)
            self.assertEqual(len(registry.list()), 1)
            original["config"]["layers"] = 99
            self.assertEqual(registry.get("candidate-001")["config"]["layers"], 2)

    def test_required_provenance_and_artifact_hashes(self):
        with tempfile.TemporaryDirectory() as root:
            registry = ExperimentRegistry(Path(root) / "registry.jsonl")
            for field in REQUIRED_FIELDS:
                with self.subTest(field=field):
                    record = make_record()
                    del record[field]
                    with self.assertRaises(RegistryValidationError):
                        registry.append(record)
            for field in ("dataset_manifest_sha256", "tokenizer_sha256"):
                with self.subTest(field=field):
                    record = make_record()
                    record[field] = "not-a-sha256"
                    with self.assertRaises(RegistryValidationError):
                        registry.append(record)
            record = make_record()
            del record["artifacts"][0]["sha256"]
            with self.assertRaises(RegistryValidationError):
                registry.append(record)
            self.assertEqual(registry.list(), [])

    def test_failed_experiment_is_retained_and_cannot_be_replaced(self):
        with tempfile.TemporaryDirectory() as root:
            registry = ExperimentRegistry(Path(root) / "registry.jsonl")
            failed = make_record("failed-oom", status="failed")
            failed["failure"] = {"kind": "synthetic_out_of_memory"}
            failed["wall_time_seconds"] = 8.0
            registry.append(failed)

            stored = registry.get("failed-oom")
            self.assertEqual(stored["status"], "failed")
            self.assertEqual(stored["failure"]["kind"], "synthetic_out_of_memory")
            self.assertEqual(stored["evaluation"], {})
            with self.assertRaises(DuplicateExperimentError):
                registry.append(make_record("failed-oom", status="failed"))
            self.assertEqual(len(registry.list()), 1)
            self.assertEqual(len((Path(root) / "registry.jsonl").read_text().splitlines()), 1)

    def test_historical_and_unrun_are_distinct_from_measurements(self):
        with tempfile.TemporaryDirectory() as root:
            registry = ExperimentRegistry(Path(root) / "registry.jsonl")
            registry.append(make_record("historical-record", status="historical"))
            registry.append(make_record("planned-record", status="unrun"))
            registry.append(make_record("measured-record", status="completed"))

            records = {record["experiment_id"]: record for record in registry.list()}
            self.assertEqual(records["historical-record"]["status"], "historical")
            self.assertEqual(records["planned-record"]["status"], "unrun")
            self.assertIsNone(records["planned-record"]["wall_time_seconds"])
            self.assertNotEqual(
                records["historical-record"]["status"], records["measured-record"]["status"]
            )
            self.assertEqual(METADATA_ONLY_STATUSES, {"historical", "unrun"})

    def test_completed_measurements_cannot_be_empty(self):
        with tempfile.TemporaryDirectory() as root:
            registry = ExperimentRegistry(Path(root) / "registry.jsonl")
            for field in ("training_steps", "wall_time_seconds", "memory", "evaluation"):
                with self.subTest(field=field):
                    record = make_record()
                    record[field] = None if field != "evaluation" else {}
                    with self.assertRaises(RegistryValidationError):
                        registry.append(record)

    def test_default_output_is_the_ignored_results_registry(self):
        self.assertEqual(DEFAULT_REGISTRY_PATH.name, "experiment_registry.jsonl")
        self.assertEqual(DEFAULT_REGISTRY_PATH.parent.name, "results")


if __name__ == "__main__":
    unittest.main()
