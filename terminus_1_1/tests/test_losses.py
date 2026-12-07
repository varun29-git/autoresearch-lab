"""Small-torch tests for policy loss semantics without a native GPU."""
import unittest

from terminus_1_1 import objectives, policy
from terminus_1_1.packing import pack


class LossTests(unittest.TestCase):
    def setUp(self):
        import torch
        self.torch = torch
        self.hidden = torch.tensor([[[.1, -.2], [.3, .2], [-.1, .4]]], requires_grad=True)
        self.weight = torch.tensor([[.2, .1], [-.1, .3], [.4, -.2]], requires_grad=True)
        self.targets = torch.tensor([[-100, 1, 2]])
        self.mask = torch.tensor([[False, True, True]])
        self.old = torch.zeros_like(self.targets, dtype=torch.float32)
        self.advantage = torch.ones_like(self.old)

    def loss(self, **kwargs):
        kwargs.setdefault("normalizer", 2)
        return objectives.grpo_token_loss(self.hidden, self.weight, self.targets,
            self.mask, self.old, self.advantage, **kwargs)

    def test_finite_loss_and_gradient(self):
        loss, stats = self.loss(behavior_logp=self.old)
        self.assertTrue(self.torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(self.hidden.grad)
        self.assertIsNotNone(self.weight.grad)
        self.assertEqual(stats["tokens"], 2)

    def test_matches_reviewed_spark_loss_when_logprobs_identical(self):
        from spark_cpt.rl_loss import grpo_token_loss as spark_loss
        reference = self.torch.tensor([[0., -.1, -.2]])
        ours, _ = self.loss(behavior_logp=self.old, ref_logp=reference, kl_coef=.01)
        baseline, _ = spark_loss(self.hidden, self.weight, self.targets, self.mask,
            self.old, self.advantage, ref_logp=reference, kl_coef=.01,
            normalizer=2)
        self.assertAlmostEqual(float(ours.detach()), float(baseline.detach()), places=6)

    def test_invalid_targets_not_clamped_into_vocabulary(self):
        self.targets[0, 1] = -100
        with self.assertRaises(ValueError):
            self.loss()
        self.targets[0, 1] = 100
        with self.assertRaises(ValueError):
            self.loss()

    def test_missing_behavior_means_no_implicit_sampler_correction(self):
        loss, stats = self.loss()
        self.assertTrue(self.torch.equal(stats["correction"], self.torch.ones(2)))

    def test_nonfinite_and_bad_normalization_rejected(self):
        with self.assertRaises(ValueError):
            self.loss(normalizer=0)
        with self.assertRaises(ValueError):
            self.loss(clip_low=.2, clip_high=.2)
        self.old[0, 1] = float("nan")
        with self.assertRaises(ValueError):
            self.loss()

    def test_forced_token_can_receive_unit_correction(self):
        old = self.torch.tensor([[0., -.5, -.3]])
        behavior = self.torch.tensor([[0., -.9, -.8]])
        forced = self.torch.tensor([[False, False, True]])
        behavior = self.torch.where(forced, old, behavior)
        loss, stats = objectives.grpo_token_loss(self.hidden, self.weight, self.targets,
            self.mask, old, self.advantage, behavior_logp=behavior, normalizer=2)
        self.assertAlmostEqual(float(stats["correction"][1]), 1.)

    def test_objective_weights_cover_all_domains(self):
        cells = [("math", "en", "high"), ("repo", "en", "low"),
                 ("agentic", "en", "low"), ("indic_retention", "hi", "off"),
                 ("general_replay", "en", "off")]
        weights = objectives.objective_weights(cells)
        self.assertAlmostEqual(sum(weights.values()), 1.)
        for domain, share in policy.TARGET_SHARES.items():
            self.assertAlmostEqual(sum(value for cell, value in weights.items()
                                       if cell[0] == domain), share)
        with self.assertRaises(ValueError):
            objectives.objective_weights(cells[:-1])

    def test_multiple_rows_in_cell_do_not_reapply_weight(self):
        records = [dict(ids=[0, 1, 2], loss_spans=[(1, 3)], logp=[0., 0.],
                        capability_cell=("math", "en", "high")) for _ in range(3)]
        rows = pack(records, 2, require_logp=True)
        counts = objectives.stratified_token_normalizers(records,
            [row["capability_cell"] for row in records])
        self.assertEqual(len(rows), 3)
        self.assertEqual(counts["math", "en", "high"], 6)
        # One total cell weight is distributed by row loss/global count, not by row.
        self.assertAlmostEqual(sum(1. / counts["math", "en", "high"] * 2 for _ in rows), 1.)

    def test_rloo_uses_eligible_count(self):
        advantages, keep = objectives.rloo_advantages([0., 1., 0., 1.],
                                                       [True, True, True, False])
        self.assertEqual(keep, [True, True, True, False])
        self.assertAlmostEqual(advantages[0], -.5)
        self.assertAlmostEqual(advantages[1], 1.)
        self.assertAlmostEqual(advantages[2], -.5)
        self.assertEqual(advantages[3], 0.)


if __name__ == "__main__":
    unittest.main()
