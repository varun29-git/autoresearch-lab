"""CPU tests for the Terminus 1.1 data preparation and admission path."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from terminus_1_1 import prepare_data


def row(ident, *, ids=None, spans=None, text=None):
    value = dict(id=ident, ids=ids or [0, 5, 6, 7, 1], loss_spans=spans or [[2, 4]])
    if text is not None:
        value["text"] = text
    return value


def write(path, rows):
    path.write_text("".join(json.dumps(value) + "\n" for value in rows))
    return path


class PrepareDataTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def manifest(self, sources, **extra):
        value = dict(schema=prepare_data.SCHEMA, context=32768, sources=sources)
        value.update(extra)
        return value

    def source(self, name, path, *, domain="math", family=None, lang="en", mode="high", limit=None):
        value = dict(name=name, path=str(path), domain=domain,
                     family=family or name, lang=lang, mode=mode)
        if limit is not None:
            value["limit"] = limit
        return value

    def test_prepare_writes_records_and_receipt(self):
        math = write(self.root / "math.jsonl", [row("m1"), row("m2")])
        indic = write(self.root / "indic.jsonl", [row("i1")])
        manifest = self.manifest([
            self.source("deepmath", math, domain="math", limit=2),
            self.source("updesh", indic, domain="indic_retention", lang="hi", mode="low"),
        ], quotas={"math": 2, "repo": 0, "agentic": 0, "indic_retention": 1,
                   "general_replay": 0})
        receipt = prepare_data.prepare(manifest, self.root / "out", 32768)
        self.assertTrue(receipt["admitted"])
        self.assertEqual(receipt["record_count"], 3)
        self.assertEqual(receipt["domains"]["math"], 2)
        self.assertEqual(receipt["domains"]["indic_retention"], 1)
        records = [json.loads(line) for line in (self.root / "out" / "records.jsonl").open()]
        self.assertEqual(records[0]["capability_cell"], ["math", "en", "high", "deepmath"])
        self.assertEqual(records[2]["capability_cell"],
                         ["indic_retention", "hi", "low", "updesh"])
        self.assertTrue((self.root / "out" / "admission.json").exists())
        self.assertTrue((self.root / "out" / "manifest.json").exists())

    def test_quota_mismatch_fails_closed(self):
        math = write(self.root / "math.jsonl", [row("m1")])
        manifest = self.manifest([self.source("deepmath", math)],
                                 quotas={"math": 2, "repo": 0, "agentic": 0,
                                         "indic_retention": 0, "general_replay": 0})
        with self.assertRaises(ValueError):
            prepare_data.prepare(manifest, self.root / "out", 32768)

    def test_heldout_family_is_rejected(self):
        math = write(self.root / "math.jsonl", [row("m1")])
        manifest = self.manifest([self.source("deepmath", math)],
                                 heldout={"families": ["deepmath"]})
        with self.assertRaises(ValueError):
            prepare_data.prepare(manifest, self.root / "out", 32768)

    def test_heldout_text_is_rejected(self):
        math = write(self.root / "math.jsonl", [row("m1", text="what is two plus two")])
        manifest = self.manifest([self.source("deepmath", math)],
                                 heldout={"texts": ["what is two plus two"]})
        with self.assertRaises(ValueError):
            prepare_data.prepare(manifest, self.root / "out", 32768)

    def test_duplicate_identity_is_rejected(self):
        math = write(self.root / "math.jsonl", [row("same"), row("same")])
        manifest = self.manifest([self.source("deepmath", math)])
        with self.assertRaises(ValueError):
            prepare_data.prepare(manifest, self.root / "out", 32768)

    def test_context_overflow_is_rejected(self):
        math = write(self.root / "math.jsonl", [row("m1", ids=list(range(40)))])
        manifest = self.manifest([self.source("deepmath", math)])
        with self.assertRaises(ValueError):
            prepare_data.prepare(manifest, self.root / "out", 8)

    def test_missing_spans_are_rejected(self):
        math = write(self.root / "math.jsonl", [dict(id="m1", ids=[0, 1, 2])])
        manifest = self.manifest([self.source("deepmath", math)])
        with self.assertRaises(ValueError):
            prepare_data.prepare(manifest, self.root / "out", 32768)

    def test_required_mode_coverage_fails_closed(self):
        math = write(self.root / "math.jsonl", [row("m1")])
        manifest = self.manifest([self.source("deepmath", math)], require_modes=True)
        with self.assertRaises(ValueError):
            prepare_data.prepare(manifest, self.root / "out", 32768)

    def test_required_indic_coverage_fails_closed(self):
        indic = write(self.root / "indic.jsonl", [row("i1")])
        manifest = self.manifest([
            self.source("updesh", indic, domain="indic_retention", lang="hi", mode="low"),
        ], require_indic=True)
        with self.assertRaises(ValueError):
            prepare_data.prepare(manifest, self.root / "out", 32768)

    def test_manifest_rejects_unknown_domain(self):
        math = write(self.root / "math.jsonl", [row("m1")])
        manifest = self.manifest([self.source("deepmath", math, domain="unknown")])
        with self.assertRaises(ValueError):
            prepare_data.load_manifest(self._write_manifest(manifest))

    def test_manifest_rejects_unreviewed_context(self):
        math = write(self.root / "math.jsonl", [row("m1")])
        manifest = self.manifest([self.source("deepmath", math)], context=1234)
        with self.assertRaises(ValueError):
            prepare_data.load_manifest(self._write_manifest(manifest))

    def _write_manifest(self, value):
        path = self.root / "manifest.json"
        path.write_text(json.dumps(value))
        return path


if __name__ == "__main__":
    unittest.main()
