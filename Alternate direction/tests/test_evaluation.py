import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from compact.evaluation import (continuation_logprob, evaluate_model,
                                load_evaluation_jsonl, sha256_file,
                                verify_local_snapshot)


class EvaluationTests(unittest.TestCase):
    def test_continuation_logprob_uses_targets_after_prompt(self):
        log_probs = np.log(np.full((4, 6), 1 / 6))
        token_ids = [1, 2, 3, 4]
        self.assertAlmostEqual(continuation_logprob(log_probs, token_ids, 2),
                               2 * math.log(1 / 6))
        with self.assertRaises(ValueError):
            continuation_logprob(log_probs, token_ids, 4)

    def test_validation_and_checksum(self):
        rows = [
            {"id": "m1", "task": "mcq", "language": "hi", "category": "stem",
             "prompt": "प्रश्न:", "choices": [" A", " B"], "answer_index": 1},
            {"id": "p1", "task": "perplexity", "language": "en", "category": "code",
             "text": "def f(x):\n    return x + 1"},
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "eval.jsonl"
            path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                            encoding="utf-8")
            self.assertEqual(load_evaluation_jsonl(path), rows)
            self.assertEqual(len(sha256_file(path)), 64)
            path.write_text(path.read_text(encoding="utf-8") + json.dumps(rows[0], ensure_ascii=False),
                            encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate id"):
                load_evaluation_jsonl(path)

    def test_aggregation_keeps_mcq_accuracy_separate_from_perplexity(self):
        records = [
            {"id": "m1", "task": "mcq", "language": "hi", "category": "stem",
             "prompt": "प्रश्न:", "choices": [" A", " B"], "answer_index": 1},
            {"id": "p1", "task": "perplexity", "language": "hi", "category": "stem",
             "text": "यह एक परीक्षण है"},
        ]

        def fake_conditional(model, tokenizer, prompt, choice):
            return ({" A": -4.0, " B": -2.0}[choice], 2)

        with patch("compact.evaluation.conditional_logprob", side_effect=fake_conditional), \
             patch("compact.evaluation.sequence_logprob", return_value=(-6.0, 3)):
            result = evaluate_model(None, None, records)
        language = result["summary"]["language|hi"]
        self.assertEqual(language["items"], 2)
        self.assertEqual(language["mcq_items"], 1)
        self.assertEqual(language["accuracy"], 1.0)
        self.assertAlmostEqual(language["nll_per_token"], 8 / 5)
        self.assertEqual(result["items"][0]["prediction"], 1)

    def test_length_normalization_does_not_corrupt_joint_nll(self):
        records = [{"id": "m1", "task": "mcq", "language": "en", "category": "general",
                    "prompt": "Q:", "choices": [" short", " much longer"], "answer_index": 0}]

        def fake_conditional(model, tokenizer, prompt, choice):
            return (-6.0, 1) if choice == " short" else (-8.0, 4)

        with patch("compact.evaluation.conditional_logprob", side_effect=fake_conditional):
            result = evaluate_model(None, None, records, length_normalized_mcq=True)
        self.assertEqual(result["items"][0]["prediction"], 1)
        self.assertEqual(result["summary"]["task|mcq"]["nll_per_token"], 6.0)

    def test_arbitrary_local_snapshot_cannot_receive_pinned_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "model.safetensors").write_bytes(b"not the official checkpoint")
            expected = {"model.safetensors": "0" * 64}
            with self.assertRaisesRegex(ValueError, "does not match the pinned revision"):
                verify_local_snapshot(path, expected)
            digest = sha256_file(path / "model.safetensors")
            self.assertEqual(verify_local_snapshot(
                path, {"model.safetensors": digest})["model.safetensors"], digest)
            with self.assertRaisesRegex(ValueError, "expected file hashes"):
                verify_local_snapshot(path, None)


if __name__ == "__main__":
    unittest.main()
