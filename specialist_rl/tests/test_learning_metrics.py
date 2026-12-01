import unittest

from specialist_rl.learning_metrics import group_record, summarize_groups


class LearningSignalTests(unittest.TestCase):
    def test_partial_credit_is_outcome_signal_even_below_correct_threshold(self):
        row = group_record({"id": "a", "pool": "translation"}, [.2, .6],
                           [{"correct": False, "score": .2}, {"correct": False, "score": .6}], 2)
        self.assertTrue(row["outcome_score_varied"])
        self.assertFalse(row["shaping_only"])

    def test_penalty_differences_are_not_reported_as_task_success_signal(self):
        row = group_record({"id": "a", "pool": "math"}, [-0.1, -0.5],
                           [{"correct": False}, {"correct": False}], 2)
        self.assertTrue(row["shaping_only"])
        self.assertFalse(row["mixed_success"])
        self.assertEqual(summarize_groups([row])["math"]["all_wrong_groups"], 1)

    def test_forced_success_is_separate_from_natural_success(self):
        row = group_record({"id": "a", "pool": "math"}, [0, 0, 1],
                           [{"correct": False}, {"correct": False}, {"correct": True}], 2)
        self.assertEqual(row["successes"], 0)
        self.assertTrue(row["forced_only_success"])
        self.assertFalse(row["shaping_only"])

    def test_mixed_group_counts_as_success_contrast(self):
        row = group_record({"id": "a", "pool": "science"}, [0, 1],
                           [{"correct": False}, {"correct": True}], 2)
        counts = summarize_groups([row])["science"]
        self.assertEqual(counts["mixed_success_groups"], 1)
        self.assertEqual(counts["shaping_only_groups"], 0)


if __name__ == "__main__":
    unittest.main()
