"""CPU tests for the Terminus 1.1 native qualification boundary."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from terminus_1_1 import qualify_native


def record(ident="math/a"):
    return dict(id=ident, ids=[0, 5, 6, 7, 1], loss_spans=[[2, 4]],
                capability_cell=["math", "en", "high", "deepmath"])


def config(campaign_id="campaign"):
    return dict(execution=dict(init="init", weights="weights", tokenizer="tokenizer",
                               output="output", context=32768, peak_lr=5e-7),
                campaign_id=campaign_id, config_sha256="config",
                pinned_files={})


def receipt(campaign_id="campaign"):
    return dict(schema="terminus_1_1_native_receipt_v1",
                campaign_id=campaign_id, passed=True, world=2, backend="rccl",
                devices=["MI300X 0", "MI300X 1"], peak_reserved_gib=128.0,
                seconds=1.0, resume_exact=True, assistant_masks_exact=True,
                snapshot_replay_exact=True)


class QualifyNativeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, name, value):
        path = self.root / name
        path.write_text(json.dumps(value))
        return path

    def test_masks_are_exact_and_deterministic(self):
        self.assertTrue(qualify_native.check_masks([record()], 32768))

    def test_missing_spans_fail_closed(self):
        with self.assertRaises(ValueError):
            qualify_native.check_masks(
                [dict(id="x", ids=[0, 1, 2], capability_cell=["math", "en", "high", "x"])],
                32768)

    def test_dry_run_validates_config_and_records(self):
        config_path = self.write("config.json", config())
        records_path = self.root / "records.jsonl"
        records_path.write_text(json.dumps(record()) + "\n")
        self.assertTrue(qualify_native.dry_run(str(config_path), str(records_path)))

    def test_validate_accepts_a_bound_receipt(self):
        config_path = self.write("config.json", config())
        receipt_path = self.write("receipt.json", receipt())
        proof = qualify_native.validate(str(config_path), str(receipt_path))
        self.assertTrue(proof["passed"])

    def test_validate_rejects_a_foreign_campaign(self):
        config_path = self.write("config.json", config("campaign"))
        receipt_path = self.write("receipt.json", receipt("other"))
        with self.assertRaises(ValueError):
            qualify_native.validate(str(config_path), str(receipt_path))

    def test_validate_rejects_h100(self):
        config_path = self.write("config.json", config())
        proof = receipt()
        proof["devices"] = ["H100 0", "H100 1"]
        receipt_path = self.write("receipt.json", proof)
        with self.assertRaises(ValueError):
            qualify_native.validate(str(config_path), str(receipt_path))

    def test_validate_rejects_a_failed_check(self):
        config_path = self.write("config.json", config())
        proof = receipt()
        proof["resume_exact"] = False
        receipt_path = self.write("receipt.json", proof)
        with self.assertRaises(ValueError):
            qualify_native.validate(str(config_path), str(receipt_path))


if __name__ == "__main__":
    unittest.main()
