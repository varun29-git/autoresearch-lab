import json
from pathlib import Path
import tempfile
import unittest

from specialist_rl.teachers import TEACHER_RECIPES, teacher_arguments, teacher_recipe
from specialist_rl.training import evaluation_subset


class TeacherRecipeTests(unittest.TestCase):
    def test_exact_three_indic_teachers_and_initialization_contracts(self):
        self.assertEqual(set(TEACHER_RECIPES), {"indic_stem_1p7b", "indic_language_1p7b", "indic_agent_4b"})
        for name in TEACHER_RECIPES:
            recipe = teacher_recipe(name)
            self.assertEqual(recipe["langs"], "!en")
            self.assertEqual(recipe["vocabulary_rows"], 65536)
            self.assertEqual(recipe["common"]["eval_per_pool"], 0)
            self.assertEqual(recipe["common"]["selection_policy"], "online_zero_variance")
        self.assertNotEqual(teacher_recipe("indic_agent_4b")["initialization"],
                            teacher_recipe("indic_stem_1p7b")["initialization"])
        self.assertEqual(set(teacher_recipe("indic_stem_1p7b")["mix"]), {"math", "science"})
        self.assertEqual(set(teacher_recipe("indic_agent_4b")["mix"]), {"customer", "tools"})

    def test_command_is_reproducible_and_uses_prepared_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            launch = Path(tmp) / "launch.json"
            launch.write_text(json.dumps({"artifacts": {
                "train": {"path": "/data/train.jsonl"},
                "heldout": {"path": "/data/heldout.jsonl"},
            }}))
            arguments = teacher_arguments(
                "indic_language_1p7b", init="/models/base", weights="/models/base.pt",
                tokenizer="/models/tokenizer.json", launch_manifest=launch, run_output="/runs/language",
            )
            self.assertEqual(arguments, teacher_arguments(
                "indic_language_1p7b", init="/models/base", weights="/models/base.pt",
                tokenizer="/models/tokenizer.json", launch_manifest=launch, run_output="/runs/language",
            ))
            self.assertIn("/data/train.jsonl", arguments)
            self.assertIn("instructions=0.5,knowledge=0.35,translation=0.15", arguments)
            self.assertIn("0", arguments)
            self.assertNotIn("--resume", arguments)


class EvaluationSelectionTests(unittest.TestCase):
    def test_mode_filter_precedes_limit_and_zero_keeps_all_eligible(self):
        rows = [{"id": f"row-{index}", "mode": "off" if index < 4 else "high"} for index in range(6)]
        modes = {"high": 1.0}
        self.assertEqual([row["id"] for row in evaluation_subset(rows, modes, 2)], ["row-4", "row-5"])
        self.assertEqual(len(evaluation_subset(rows, modes, 0)), 2)
        self.assertEqual(len(evaluation_subset(rows, {}, 0)), 6)


if __name__ == "__main__":
    unittest.main()
