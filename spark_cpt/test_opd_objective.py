"""Small CPU arithmetic checks, not model inference or benchmark evaluation."""
import unittest

import torch

from spark_cpt.opd_budget import BUCKETS, TargetBudget
from spark_cpt.opd_objective import SharedSupport, exact_reverse_kl


class ExactObjective(unittest.TestCase):
    def test_chunking_mask_and_student_gradients_match_dense_reference(self):
        torch.manual_seed(71)
        hs = torch.randn(2, 3, 4, requires_grad=True)
        sw = torch.randn(9, 4, requires_grad=True)
        ht = torch.randn(2, 3, 5, requires_grad=True)
        tw = torch.randn(9, 5, requires_grad=True)
        mask = torch.tensor([[True, False, True], [False, True, False]])
        support = SharedSupport(tuple(range(9)), (0, 2, 4, 6), 'a'*64, 'b'*64)
        loss, values = exact_reverse_kl(hs, sw, ht, tw, mask, support, chunk=2, normalizer=7)
        p = (hs[mask] @ sw[list(support.generation_ids)].T).log_softmax(-1)
        q = (ht.detach()[mask] @ tw.detach()[list(support.generation_ids)].T).log_softmax(-1)
        expected = (p.exp() * (p-q)).sum() / 7
        torch.testing.assert_close(loss, expected)
        actual_grad = torch.autograd.grad(loss, (hs, sw), retain_graph=True)
        expected_grad = torch.autograd.grad(expected, (hs, sw))
        for a, b in zip(actual_grad, expected_grad):
            torch.testing.assert_close(a, b)
        self.assertTrue(torch.equal(values[~mask], torch.zeros_like(values[~mask])))
        self.assertIsNone(ht.grad)
        self.assertIsNone(tw.grad)

    def test_incompatible_prefix_fails(self):
        support = SharedSupport((0, 1, 2), (1, 2), 'a'*64, 'b'*64)
        support.check_prefix([0, 2])
        with self.assertRaises(ValueError):
            support.check_prefix([3])

    def test_actual_token_budget_and_exact_resume(self):
        budget = TargetBudget(dict.fromkeys(BUCKETS, .2))
        costs = dict(zip(BUCKETS, (100, 250, 75, 50, 30)))
        for _ in range(500):
            bucket = budget.next_bucket()
            budget.settle(bucket, costs[bucket], 1)
        self.assertLess(max(budget.targets.values()) - min(budget.targets.values()), 251)
        resumed = TargetBudget(budget.shares, budget.state_dict())
        self.assertEqual(resumed.next_bucket(), budget.next_bucket())
        with self.assertRaises(ValueError):
            budget.next_bucket(('math', 'code'))


if __name__ == '__main__':
    unittest.main()
