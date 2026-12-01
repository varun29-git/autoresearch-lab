import unittest
from specialist_rl.scoring import score_group
from specialist_rl.training import _summarize, evaluation_subset


class RewardOrderingTests(unittest.TestCase):
    def test_long_repeated_correct_answer_beats_short_wrong_answer(self):
        item = {"check": "letter", "gold": "A", "lang": "en", "mode": "off", "cap": 1000}
        texts = ["word " * 200 + "\nAnswer: A", "Answer: B", "unfinished"]
        results = [{"ids": [0] * 1000, "finished": True},
                   {"ids": [0] * 4, "finished": True},
                   {"ids": [0] * 1000, "finished": False}]
        rewards, facts = score_group(item, texts, results, scores=[(1., 0.), (0., 0.), (0., 0.)])
        self.assertTrue(facts[0]["looped"])
        self.assertGreater(rewards[0], rewards[1])
        self.assertGreater(rewards[1], rewards[2])

    def test_unfinished_translation_does_not_receive_completed_accuracy(self):
        row = {"check": "chrf", "score": 1., "ok": False, "finished": False,
               "looped": False, "abstained": False, "tokens": 100}
        report = _summarize([row])
        self.assertEqual(report["accuracy"], 0.)
        self.assertEqual(report["raw_score"], 1.)
        self.assertEqual(report["p95_tokens"], 100)

    def test_small_evaluation_covers_distinct_language_targets(self):
        rows = [{"id": str(i), "lang": "hi", "target": "hi", "mode": "off"} for i in range(5)]
        rows.append({"id": "bn", "lang": "hi", "target": "bn", "mode": "off"})
        self.assertEqual([row["id"] for row in evaluation_subset(rows, {}, 2)], ["0", "bn"])
