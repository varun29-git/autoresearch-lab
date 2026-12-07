import json
from pathlib import Path
import tempfile
import unittest

from terminus_1_1 import campaign
from terminus_1_1.packing import pack


class CampaignTests(unittest.TestCase):
    def test_schedule_is_absolute(self):
        schedule = campaign.phase_schedule(100.)
        self.assertEqual(schedule[-1]["end"], 100. + 168 * 3600)
        campaign.validate_phase_schedule(schedule, now=101.)
        with self.assertRaises(ValueError):
            campaign.validate_phase_schedule(schedule, now=schedule[-1]["end"])

    def test_external_output_required(self):
        with self.assertRaises(ValueError):
            campaign.external_path(".", "output", ".")

    def test_packing_assistant_only(self):
        records = [dict(ids=[0, 5, 6, 7, 8, 1], loss_spans=[(2, 4)],
                        capability_cell=("math", "en", "high", "x"))]
        rows = pack(records, 5)
        self.assertEqual(rows[0]["targets"].tolist(), [-100, 6, 7, -100, -100])
        self.assertEqual(rows[0]["mask"].sum(), 2)
        with self.assertRaises(ValueError):
            pack([dict(ids=[0, 1, 2], loss_spans=[(1, 3)], capability_cell=("math", "en", "high", "x"))], 1)

    def test_prepare_is_not_a_launch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "src"
            (source / "terminus_1_1").mkdir(parents=True)
            (source / "terminus_1_1" / "policy.py").write_text("# test\n")
            init = root / "init"
            init.mkdir()
            for name in ("config.json", "tokenizer.json", "chat_template.jinja"):
                (init / name).write_text("{}")
            weights = root / "weights.pt"
            weights.write_bytes(b"weights")
            args = type("Args", (), dict(root=str(root / "out"), source=str(source), repository=str(root / "src"),
                                         init=str(init), weights=str(weights), tokenizer=str(init / "tokenizer.json"),
                                         template=str(init / "chat_template.jinja"), data=str(root / "data")))
            result = campaign.prepare(args)
            self.assertFalse(result["launched"])
            self.assertTrue(result["requires_native_qualification"])
            config = json.loads((root / "out" / "config.draft.json").read_text())
            self.assertFalse(config["execution"]["external_teacher"])
            self.assertFalse(config["native_qualification"])
            self.assertFalse(config["human_authorized"])
            self.assertTrue((root / "out" / "preparation.json").exists())


if __name__ == "__main__":
    unittest.main()
