"""Synthetic-only tests for deterministic Compact Intelligence dataset manifests."""

from __future__ import annotations

import contextlib
import hashlib
import importlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from compact.data_manifest import (
    ManifestInputError,
    TranslationProvenanceError,
    build_data_manifest,
    manifest_checksum,
    serialize_manifest,
    sha256_bytes,
    verify_manifest_checksum,
    write_data_manifest,
)


def row(text, **overrides):
    value = {
        "text": text,
        "source_uri": "synthetic://unit-test",
        "license": "CC-BY-4.0",
        "permitted_use": "commercial_use_allowed",
        "language_label": "und",
        "domain": "synthetic-test",
        "synthetic_or_human": "synthetic",
    }
    value.update(overrides)
    return value


def jsonl_bytes(rows):
    return b"".join(
        json.dumps(item, ensure_ascii=False, separators=(",", ":")).encode("utf-8") + b"\n"
        for item in rows
    )


def write_jsonl(path, rows):
    raw = jsonl_bytes(rows)
    Path(path).write_bytes(raw)
    return raw


class DataManifestTests(unittest.TestCase):
    def test_exact_duplicates_unique_counts_and_determinism(self):
        with tempfile.TemporaryDirectory() as root:
            source = Path(root) / "source.jsonl"
            raw = write_jsonl(
                source, [row("alpha beta"), row("alpha beta"), row("gamma")]
            )
            first = build_data_manifest([source])
            second = build_data_manifest([source])

            self.assertEqual(serialize_manifest(first), serialize_manifest(second))
            self.assertTrue(verify_manifest_checksum(first))
            self.assertEqual(first["manifest_sha256"], manifest_checksum(first))
            self.assertEqual(first["source_files"][0]["sha256"], sha256_bytes(raw))
            self.assertEqual(first["summary"]["unique_text_count"], 2)
            self.assertEqual(first["summary"]["exact_duplicate_record_count"], 1)
            self.assertEqual(first["summary"]["exact_duplicate_group_count"], 1)
            self.assertEqual(first["summary"]["total_whitespace_token_proxy_count"], 5)
            self.assertEqual(first["summary"]["unique_text_whitespace_token_proxy_count"], 3)
            self.assertEqual(
                first["summary"]["accepted_unique_text_whitespace_token_proxy_count"], 3
            )
            self.assertEqual(first["records"][0]["exact_duplicate"]["count"], 2)
            self.assertFalse(first["records"][0]["exact_duplicate"]["is_exact_duplicate"])
            self.assertTrue(first["records"][1]["exact_duplicate"]["is_exact_duplicate"])
            self.assertIn(
                "exact_duplicate", first["records"][1]["quality"]["rejection_reasons"]
            )
            self.assertTrue(all("_text" not in record for record in first["records"]))
            self.assertIn("not model tokenizer tokens", first["notes"]["token_proxy"])

    def test_supplied_language_is_separate_from_devanagari_observation(self):
        with tempfile.TemporaryDirectory() as root:
            source = Path(root) / "languages.jsonl"
            write_jsonl(
                source,
                [
                    row("नमस्ते दुनिया", language_label="hi"),
                    row("मराठी मजकूर", language_label="mr"),
                ],
            )
            manifest = build_data_manifest([source])
            hindi, marathi = manifest["records"]

            self.assertEqual(hindi["language_label"], "hi")
            self.assertEqual(marathi["language_label"], "mr")
            self.assertEqual(hindi["script_observation"]["observed_scripts"], ["Devanagari"])
            self.assertEqual(marathi["script_observation"]["observed_scripts"], ["Devanagari"])
            self.assertIn("cannot distinguish Hindi from Marathi", manifest["notes"]["language_and_script"])
            self.assertNotIn("detected_language", hindi)

    def test_unknown_license_is_not_commercial_approval(self):
        with tempfile.TemporaryDirectory() as root:
            source = Path(root) / "licenses.jsonl"
            write_jsonl(
                source,
                [
                    row("unknown license", license=None, permitted_use=None),
                    row("research only", license="custom", permitted_use="research-only"),
                    row("explicit commercial", license="CC-BY-4.0", permitted_use="commercial_use_allowed"),
                ],
            )
            manifest = build_data_manifest(
                [source],
                configuration={"quality_filtering": {"allowed_licenses": ["CC-BY-4.0", "custom"]}},
            )
            unknown, research, commercial = manifest["records"]

            self.assertEqual(unknown["license"], "unknown")
            self.assertEqual(unknown["permitted_use"], "unknown")
            self.assertFalse(unknown["commercial_use_approved"])
            self.assertFalse(research["commercial_use_approved"])
            self.assertTrue(commercial["commercial_use_approved"])
            self.assertEqual(manifest["summary"]["commercial_use_approved_record_count"], 1)
            self.assertIn("license_not_allowed", unknown["quality"]["rejection_reasons"])

    def test_holdout_contamination_hashes_and_rejection(self):
        with tempfile.TemporaryDirectory() as root:
            holdout = Path(root) / "holdout.jsonl"
            source = Path(root) / "source.jsonl"
            write_jsonl(holdout, [row("synthetic holdout secret")])
            write_jsonl(
                source, [row("synthetic holdout secret"), row("safe training text")]
            )
            manifest = build_data_manifest([source], holdout_paths=[holdout])
            contaminated, safe = manifest["records"]
            expected_hash = hashlib.sha256(b"synthetic holdout secret").hexdigest()

            self.assertTrue(contaminated["holdout_contaminated"])
            self.assertFalse(safe["holdout_contaminated"])
            self.assertIn(
                "holdout_contamination", contaminated["quality"]["rejection_reasons"]
            )
            self.assertEqual(
                manifest["summary"]["holdout_contamination"]["contaminated_text_sha256"],
                [expected_hash],
            )
            self.assertEqual(manifest["holdout_files"][0]["text_sha256"], [expected_hash])
            self.assertEqual(manifest["summary"]["accepted_record_count"], 1)

    def test_invalid_utf8_read_errors_nfc_controls_and_heuristics(self):
        with tempfile.TemporaryDirectory() as root:
            source = Path(root) / "mixed.jsonl"
            first = json.dumps(row("Cafe\u0301\u0001 2+2"), ensure_ascii=False).encode("utf-8")
            second = json.dumps(
                row("def f():\n return x # GPU algorithm"), ensure_ascii=False
            ).encode("utf-8")
            raw = b"\n".join([first, b'{"text":"\xff"}', b"{bad json", b"", second]) + b"\n"
            source.write_bytes(raw)

            manifest = build_data_manifest([source])
            valid = [record for record in manifest["records"] if record["record_status"] == "ok"]
            errors = [
                record for record in manifest["records"] if record["record_status"] == "read_error"
            ]

            self.assertEqual(source.read_bytes(), raw)
            self.assertEqual(len(valid), 2)
            self.assertEqual(
                [record["read_error"]["kind"] for record in errors],
                ["invalid_utf8", "invalid_json", "blank_line"],
            )
            self.assertFalse(valid[0]["is_nfc"])
            self.assertEqual(valid[0]["control_characters"]["total"], 1)
            self.assertTrue(valid[0]["heuristic_signals"]["math"])
            self.assertTrue(valid[1]["heuristic_signals"]["code"])
            self.assertTrue(valid[1]["heuristic_signals"]["technical"])
            self.assertGreater(
                manifest["summary"]["length_distributions"]["sentence_proxy_characters"]["count"],
                0,
            )
            self.assertIn("heuristics", manifest["notes"])

            unreadable = build_data_manifest([Path(root)])
            self.assertIsNotNone(unreadable["source_files"][0]["read_error"])
            self.assertEqual(unreadable["summary"]["source_read_error_count"], 1)

    def test_translation_requires_designation_and_verified_read_only_manifest(self):
        with tempfile.TemporaryDirectory() as root:
            original_source = Path(root) / "original.jsonl"
            supplied_manifest = Path(root) / "supplied-manifest.json"
            translation = Path(root) / "translation.jsonl"
            write_jsonl(original_source, [row("synthetic original")])
            source_manifest = build_data_manifest([original_source])
            supplied_raw = serialize_manifest(source_manifest)
            supplied_manifest.write_bytes(supplied_raw)
            translation_raw = write_jsonl(translation, [row("synthetic translated text")])
            expected = sha256_bytes(supplied_raw)

            with mock.patch("compact.data_manifest._read_source") as read_source:
                with self.assertRaises(TranslationProvenanceError):
                    build_data_manifest(
                        [translation],
                        translation_output=True,
                        translation_manifest_path=supplied_manifest,
                        translation_manifest_sha256="0" * 64,
                    )
                read_source.assert_not_called()
            with self.assertRaises(TranslationProvenanceError):
                build_data_manifest([translation], translation_output=True)
            with self.assertRaises(TranslationProvenanceError):
                build_data_manifest(
                    [translation],
                    translation_manifest_path=supplied_manifest,
                    translation_manifest_sha256=expected,
                )

            manifest = build_data_manifest(
                [translation],
                translation_output=True,
                translation_manifest_path=supplied_manifest,
                translation_manifest_sha256=expected,
            )
            self.assertEqual(manifest["usage"]["designation"], "downstream-use")
            self.assertTrue(manifest["usage"]["translation_output"])
            provenance = manifest["usage"]["translation_source_manifest"]
            self.assertEqual(provenance["access"], "read_only")
            self.assertEqual(provenance["sha256"], expected)
            self.assertTrue(provenance["internal_checksum_valid"])
            self.assertEqual(translation.read_bytes(), translation_raw)
            self.assertEqual(supplied_manifest.read_bytes(), supplied_raw)
            with self.assertRaises(ManifestInputError):
                write_data_manifest(
                    translation,
                    [translation],
                    translation_output=True,
                    translation_manifest_path=supplied_manifest,
                    translation_manifest_sha256=expected,
                )

    def test_checksum_detects_tampering(self):
        with tempfile.TemporaryDirectory() as root:
            source = Path(root) / "source.jsonl"
            write_jsonl(source, [row("checksum text")])
            manifest = build_data_manifest([source])
            manifest["summary"]["unique_text_count"] = 999
            self.assertFalse(verify_manifest_checksum(manifest))

    def test_cli_writes_deterministic_synthetic_manifest(self):
        with tempfile.TemporaryDirectory() as root:
            source = Path(root) / "cli-source.jsonl"
            output = Path(root) / "manifest.json"
            write_jsonl(source, [row("synthetic CLI text")])
            cli = importlib.import_module("scripts.build_data_manifest")

            with contextlib.redirect_stdout(io.StringIO()) as stdout:
                result = cli.main([str(source), "--output", str(output)])
            first = output.read_bytes()
            with contextlib.redirect_stdout(io.StringIO()):
                cli.main([str(source), "--output", str(output)])

            self.assertEqual(result, 0)
            self.assertEqual(output.read_bytes(), first)
            self.assertEqual(first, serialize_manifest(json.loads(first)))
            reported = json.loads(stdout.getvalue())
            self.assertEqual(reported["manifest_sha256"], json.loads(first)["manifest_sha256"])
            self.assertTrue(verify_manifest_checksum(json.loads(first)))


if __name__ == "__main__":
    unittest.main()
