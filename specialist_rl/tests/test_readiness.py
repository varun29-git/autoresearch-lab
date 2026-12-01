import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from specialist_rl.readiness import load_launch, prepare_launch, verify_artifacts
from specialist_rl.rebuild import write_candidate
from specialist_rl.training import validate_training_inputs


def item(item_id, split, mode="high", cap=30):
    return {
        "id": item_id,
        "pool": "math",
        "lang": "hi",
        "target": "hi",
        "source": "fixture",
        "split": split,
        "mode": mode,
        "check": "math",
        "gold": "4",
        "user": "दो और दो जोड़ें।",
        "prompt": "AAAA",
        "prompt_tokens": 10,
        "cap": cap,
    }


class PreparedLaunchTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name) / "candidate"
        train = [item("math-hi", "train"), item("math-hi/off", "train", "off", 20)]
        heldout = [item("math-heldout", "heldout")]
        self.candidate = write_candidate(self.root, train, heldout)
        self.launch = Path(self.temporary.name) / "launch.json"
        self.tokenizer = Path(self.temporary.name) / "tokenizer.json"
        self.tokenizer.write_text("fixture-tokenizer")
        self.manifest = prepare_launch(self.root, self.launch, tokenizer_path=self.tokenizer)

    def tearDown(self):
        self.temporary.cleanup()

    def arguments(self, **updates):
        root = Path(self.temporary.name)
        model = root / "model"
        model.mkdir(exist_ok=True)
        weights = root / "weights.pt"
        weights.touch()
        tokenizer = root / "tokenizer.json"
        tokenizer.touch()
        values = dict(
            init=str(model), weights=str(weights), tokenizer=str(tokenizer),
            train=str(self.root / "train.jsonl"), heldout=str(self.root / "heldout.jsonl"),
            mix={"math": 1.0}, modes={"high": 0.5, "off": 0.5}, langs="!en", exclude="",
            eval_per_pool=0, pack_length=39,
        )
        values.update(updates)
        return SimpleNamespace(**values)

    def test_prepare_and_preflight_bind_real_artifacts(self):
        loaded = load_launch(self.launch)
        self.assertTrue(loaded["training_data_ready"])
        self.assertFalse(loaded["release_ready"])
        self.assertEqual(loaded["selection_policy"], "online_zero_variance")
        self.assertTrue(verify_artifacts(loaded, str(self.root / "train.jsonl"), str(self.root / "heldout.jsonl")))
        report = validate_training_inputs(self.arguments(), self.launch)
        self.assertEqual(report["train_buckets"], {"math/high": 1, "math/off": 1})
        self.assertEqual(report["max_sequence_tokens"], 39)
        self.assertEqual(self.manifest["artifacts"]["train"]["path"], "train.jsonl")

    def test_relocation_works_but_wrong_tokenizer_fails(self):
        import shutil
        moved = Path(self.temporary.name) / "relocated"
        shutil.copytree(self.root, moved)
        self.assertTrue(verify_artifacts(self.manifest, str(moved / "train.jsonl"), str(moved / "heldout.jsonl")))
        wrong = Path(self.temporary.name) / "wrong-tokenizer.json"
        wrong.write_text("different")
        with self.assertRaisesRegex(ValueError, "tokenizer differs"):
            validate_training_inputs(self.arguments(tokenizer=str(wrong)), self.launch)

    def test_changed_hash_wrong_path_and_empty_selection_fail(self):
        with self.assertRaisesRegex(ValueError, "pool is empty"):
            validate_training_inputs(self.arguments(langs="en"), self.launch)
        with self.assertRaisesRegex(ValueError, "path"):
            verify_artifacts(self.manifest, str(self.root / "heldout.jsonl"), str(self.root / "heldout.jsonl"))
        with (self.root / "train.jsonl").open("a") as handle:
            handle.write(json.dumps(item("new-row", "train")) + "\n")
        with self.assertRaisesRegex(ValueError, "hash"):
            verify_artifacts(self.manifest, str(self.root / "train.jsonl"), str(self.root / "heldout.jsonl"))

    def test_checkpoint_and_pack_contracts_fail_closed(self):
        with self.assertRaisesRegex(ValueError, "pack length"):
            validate_training_inputs(self.arguments(pack_length=38), self.launch)
        with self.assertRaisesRegex(ValueError, "original PyTorch"):
            validate_training_inputs(self.arguments(weights=str(self.root / "train.jsonl")), self.launch)
        with self.assertRaisesRegex(ValueError, "normalization|sum to one"):
            validate_training_inputs(self.arguments(mix={"math": 0.9}), self.launch)

    def test_structural_candidate_or_audit_is_not_a_launch_manifest(self):
        with self.assertRaisesRegex(ValueError, "schema"):
            load_launch(self.root / "manifest.json")
        manifest = dict(self.manifest, training_data_ready=False)
        write_path = Path(self.temporary.name) / "not-ready.json"
        write_path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "not launch-ready"):
            load_launch(write_path)


if __name__ == "__main__":
    unittest.main()
