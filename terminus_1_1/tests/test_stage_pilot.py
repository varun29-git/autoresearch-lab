"""CPU tests for the Terminus 1.1 pilot staging and window binding."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from terminus_1_1 import prepare_pilot, stage_pilot


def row(ident, lang="en", mode="high"):
    return dict(id=ident, ids=[0, 5, 6, 7, 1], loss_spans=[[2, 4]],
                lang=lang, mode=mode)


class StagePilotTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def mirror(self):
        mirror = self.root / "mirror"
        mirror.mkdir()
        for name, _domain, _family, lang, mode, _prefix, _count in stage_pilot.PILOT_SOURCES:
            (mirror / f"{name}.jsonl").write_text(
                "".join(json.dumps(row(f"{name}-{i}", lang, mode)) + "\n"
                        for i in range(2)))
        return mirror

    def test_stage_builds_manifest_and_records(self):
        receipt = stage_pilot.stage(stage_pilot.PILOT_SOURCES, self.root / "out",
                                    per_source=2, local_root=self.mirror())
        self.assertTrue(receipt["admitted"])
        self.assertEqual(receipt["record_count"], 2 * len(stage_pilot.PILOT_SOURCES))
        self.assertTrue((self.root / "out" / "manifest.json").exists())
        self.assertTrue((self.root / "out" / "prepared" / "records.jsonl").exists())
        records = [json.loads(line) for line in
                   (self.root / "out" / "prepared" / "records.jsonl").open()]
        self.assertEqual(records[0]["capability_cell"][0], "math")

    def test_stage_rejects_a_missing_source(self):
        mirror = self.mirror()
        (mirror / "en_math2high.jsonl").unlink()
        with self.assertRaises(ValueError):
            stage_pilot.stage(stage_pilot.PILOT_SOURCES, self.root / "out",
                              per_source=2, local_root=mirror)


class PreparePilotTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def draft(self):
        return dict(
            schema="terminus_1_1_campaign_v1",
            execution=dict(context=32768, world_size=2, peak_lr=5e-7,
                           init="init", weights="weights", tokenizer="tokenizer",
                           output="output"),
            parent=dict(init="init", weights="weights", tokenizer="tokenizer",
                        template="template"),
            source="source", data_root="data", pinned_files={},
            launched=False, native_qualification=False, human_authorized=False,
            external_teacher=False, campaign_id="old", config_sha256="old")

    def test_prepare_pilot_rebinds_identity_and_window(self):
        path = self.root / "draft.json"
        path.write_text(json.dumps(self.draft()))
        config = prepare_pilot.prepare(path, self.root / "pilot.json",
                                       started_at=1000.0, max_rft_updates=2,
                                       batch_records=3)
        self.assertEqual(config["execution"]["started_at"], 1000.0)
        self.assertEqual(config["execution"]["max_rft_updates"], 2)
        self.assertEqual(config["execution"]["batch_records"], 3)
        self.assertNotEqual(config["campaign_id"], "old")
        self.assertNotEqual(config["config_sha256"], "old")
        self.assertTrue((self.root / "pilot.json").exists())

    def test_prepare_pilot_defaults_to_the_rft_window(self):
        path = self.root / "draft.json"
        path.write_text(json.dumps(self.draft()))
        config = prepare_pilot.prepare(path, self.root / "pilot.json")
        self.assertGreater(config["execution"]["started_at"], 0)
        self.assertEqual(config["execution"]["max_rft_updates"], 1)


if __name__ == "__main__":
    unittest.main()
