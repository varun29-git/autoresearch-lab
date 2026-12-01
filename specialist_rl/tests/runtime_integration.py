import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from specialist_rl.training import install, train


class PatchedRuntimeTests(unittest.TestCase):
    def test_every_reward_family_survives_repeated_install(self):
        install()
        install()
        from spark_cpt import rl_train

        cases = [
            ({"check": "math", "gold": "4", "mode": "off"}, "\\boxed{4}"),
            ({"check": "letter", "gold": "E", "mode": "high"}, "</think>Answer: E"),
            ({"check": "chrf", "gold": "नमस्ते", "mode": "off"}, "नमस्ते"),
            ({"check": "tool_calls", "gold": [], "tools": [], "mode": "off"}, ""),
            ({"check": "ifeval_g", "gold": {"instruction_id_list": ["detectable_format:title"], "kwargs": [{}]},
              "user": "Write an answer.", "lang": "en", "mode": "off"}, ""),
            ({"check": "short_answer", "source": "indic_squad", "gold": {"answers": ["१६८३"]},
              "mode": "off"}, "1683"),
        ]
        for item, text in cases:
            with self.subTest(check=item["check"]):
                score, bonus = rl_train.correctness(item, text)
                self.assertIsInstance(score, float)
                self.assertIsInstance(bonus, float)
        self.assertEqual(rl_train.correctness(cases[0][0], cases[0][1])[0], 1.0)
        self.assertEqual(rl_train.correctness(cases[1][0], cases[1][1])[0], 1.0)
        self.assertEqual(rl_train.correctness(cases[2][0], cases[2][1])[0], 1.0)
        self.assertEqual(rl_train.correctness(cases[-1][0], cases[-1][1])[0], 1.0)

    def test_train_wrapper_verifies_and_records_before_main(self):
        from specialist_rl.readiness import prepare_launch
        from specialist_rl.rebuild import write_candidate
        from specialist_rl.tests.test_readiness import item

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            candidate = root / "candidate"
            write_candidate(candidate, [item("math-hi", "train"), item("math-hi/off", "train", "off", 20)],
                            [item("math-heldout", "heldout")])
            launch = root / "launch.json"
            (root / "tokenizer.json").write_text("fixture-tokenizer")
            prepare_launch(candidate, launch, tokenizer_path=root / "tokenizer.json")
            (root / "init").mkdir()
            (root / "weights.pt").touch()
            argv = [
                "--init", str(root / "init"), "--weights", str(root / "weights.pt"),
                "--tokenizer", str(root / "tokenizer.json"), "--train", str(candidate / "train.jsonl"),
                "--heldout", str(candidate / "heldout.jsonl"), "--output", str(root / "run"),
                "--mix", "math=1.0", "--langs", "!en", "--modes", "high=0.5,off=0.5",
                "--pack-length", "39", "--launch-manifest", str(launch),
            ]
            with mock.patch("spark_cpt.rl_train.main", return_value=0) as main:
                self.assertEqual(train(argv), 0)
                main.assert_called_once()
                self.assertNotIn("--launch-manifest", main.call_args.args[0])
            preflight = json.loads((root / "run" / "launch-preflight.json").read_text())
            self.assertEqual(preflight["train_buckets"], {"math/high": 1, "math/off": 1})

            from spark_cpt import rl_train
            from specialist_rl.training import validate_training_inputs
            exclusion = root / "exclude.jsonl"
            exclusion.write_text(json.dumps({"id": "math-hi"}) + "\n")
            runtime_argv = argv[:-2] + ["--exclude", str(exclusion)]
            namespace = rl_train.arguments(runtime_argv)
            run = object.__new__(rl_train.Run)
            run.a = namespace
            run.load(namespace.train, namespace.heldout)
            self.assertFalse(run.pools)
            self.assertEqual([row["id"] for row in run.heldout["math"]], ["math-heldout"])
            with self.assertRaisesRegex(ValueError, "training pool is empty"):
                validate_training_inputs(namespace, launch)
            with self.assertRaisesRegex(ValueError, "existing RL checkpoint"):
                train(argv + ["--resume"])


if __name__ == "__main__":
    unittest.main()
