import math
import unittest

from terminus_1_1 import objectives, policy


class PolicyTests(unittest.TestCase):
    def test_joint_contract(self):
        self.assertAlmostEqual(sum(policy.TARGET_SHARES.values()), 1.0)
        self.assertAlmostEqual(sum(policy.MODE_SHARES.values()), 1.0)
        policy.validate_recipe()
        with self.assertRaises(ValueError):
            policy.validate_shares({"math": 1.0}, policy.DOMAINS, "domain")

    def test_cell_center_zero_variance_and_rloo(self):
        values, keep = policy.cell_center([1, 1, 1], [True, True, True])
        self.assertEqual(values, [0, 0, 0])
        self.assertFalse(any(keep))
        values, keep = policy.cell_center([0, 1, 0], [True, True, True])
        self.assertAlmostEqual(values[0], -1 / 3)
        self.assertAlmostEqual(values[1], 2 / 3)
        self.assertAlmostEqual(values[2], -1 / 3)
        self.assertTrue(all(keep))
        values, keep = objectives.rloo_advantages([0, 1, 0], [True, True, True])
        self.assertEqual(values, [-.5, 1., -.5])
        with self.assertRaises(ValueError):
            policy.cell_center([0, 1], [True])

    def test_draw_share_is_not_gradient_weight(self):
        shares = policy.target_draw_share(dict(math=1000, repo=500, agentic=500,
                                               indic_retention=100, general_replay=500))
        self.assertAlmostEqual(sum(shares.values()), 1.0)
        self.assertLess(shares["math"], policy.TARGET_SHARES["math"])

    def test_protected_selection_blocks_indic_regression(self):
        cell = ("indic_retention", "hi", "high", "family")
        old = {cell: dict(accuracy=.8, closed=1., loop=.01, fidelity=.95, coverage=.7)}
        new = {cell: dict(accuracy=.6, closed=1., loop=.01, fidelity=.95, coverage=.7)}
        result = policy.protected_selection(new, old)
        self.assertFalse(result["can_select"])
        self.assertEqual(result["blocked"], [cell])

    def test_support_dynamics(self):
        report = policy.support_dynamics({"a": True, "b": False, "c": True},
                                         {"a": True, "b": True, "c": False})
        self.assertEqual(report["gained"], ["b"])
        self.assertEqual(report["lost"], ["c"])
        self.assertEqual(report["net_support_change"], 0)


class ObjectiveTests(unittest.TestCase):
    def test_adaptive_length_correctness_first(self):
        rewards, batch = objectives.adaptive_length_rewards(
            [True, True, False], [100, 300, 20], [1., 1., 1.],
            previous_batch_rate=.5)
        self.assertGreater(rewards[0], rewards[1])
        self.assertEqual(rewards[2], 0.0)
        self.assertGreaterEqual(batch, 0)
        self.assertLessEqual(batch, 1)

    def test_crr_is_realized_minus_counterfactual(self):
        self.assertEqual(objectives.counterfactual_advantage(1, 0), 1)
        self.assertEqual(objectives.counterfactual_advantage(0, 1), -1)

    def test_shortest_correct_is_explicitly_biased(self):
        self.assertEqual(objectives.shortest_correct_index(
            [True, True, False], [200, 10, 1]), 1)
        self.assertIsNone(objectives.shortest_correct_index([False], [1]))

    def test_reward_ordering(self):
        good = objectives.outcome_reward(correct=True, closed=True, tokens=10, cap=100)
        short_wrong = objectives.outcome_reward(correct=False, closed=True, tokens=1, cap=100)
        self.assertGreater(good, short_wrong)
        self.assertEqual(objectives.outcome_reward(correct=False, closed=True,
                                                   tokens=1, cap=100, critical_violation=True), -1)

    def test_stratified_normalization(self):
        records = [dict(loss_spans=[(1, 101)]), dict(loss_spans=[(1, 3)])]
        counts = objectives.stratified_token_normalizers(records, [("math", "en", "high", "x"),
                                                                   ("indic_retention", "hi", "low", "y")])
        self.assertEqual(counts[("math", "en", "high")], 100)
        self.assertEqual(counts[("indic_retention", "hi", "low")], 2)
        weights = {("math", "en", "high"): .5, ("indic_retention", "hi", "low"): .5}
        self.assertEqual(objectives.cell_weighted_losses([2., 4.], list(counts), weights), 3.)

    def test_forward_kl(self):
        import torch
        student = torch.tensor([[0., -1.], [0., -1.]])
        teacher = torch.tensor([[-1., 0.], [-1., 0.]])
        mask = torch.tensor([True, False])
        self.assertGreater(float(objectives.forward_kl_from_logits(student, teacher, mask)), 0)

    def test_ratio_statistics(self):
        stats = objectives.ratio_statistics([0., 0.], [0., 0.])
        self.assertEqual(stats["ratio"], 1.0)
        self.assertAlmostEqual(stats["ess"], 2.0)


if __name__ == "__main__":
    unittest.main()
