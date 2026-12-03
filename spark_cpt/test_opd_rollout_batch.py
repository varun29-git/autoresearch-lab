import unittest
from types import SimpleNamespace
import torch

from spark_cpt.opd_rollout_batch import rollout_groups, cache_slots, bounded_prefill_tokens
from spark_cpt.opd_objective import SharedSupport, supported_sampler


class RolloutBounds(unittest.TestCase):
    def test_long_history_fills_unavoidable_cache_reservation(self):
        prompts=[[0]*20000 for _ in range(128)]
        caps=[12769]*128
        chunks=rollout_groups(prompts,caps)
        self.assertEqual([len(c) for c in chunks],[64,64])
        self.assertEqual(sorted(i for c in chunks for i in c),list(range(128)))
        self.assertTrue(all(cache_slots(prompts,caps,c)<=64*36864 for c in chunks))

    def test_long_prefill_bounds_mask_area_without_shortening_prefix(self):
        self.assertEqual(bounded_prefill_tokens(8192,65536),65536)
        self.assertEqual(bounded_prefill_tokens(16384,65536),32768)
        self.assertEqual(bounded_prefill_tokens(30000,65536),30000)

    def test_long_requests_split_without_dropping_or_shortening(self):
        prompts = [[0]*1024 for _ in range(128)]
        caps = [24576]*128
        chunks = rollout_groups(prompts,caps)
        self.assertEqual(sorted(i for c in chunks for i in c),list(range(128)))
        self.assertGreater(len(chunks),1)
        self.assertTrue(all(cache_slots(prompts,caps,c)<=2097152 for c in chunks))
        self.assertEqual(caps,[24576]*128)

    def test_mixed_prefix_and_cap_extremes_do_not_multiply_padding(self):
        prompts = [[0]*30000,[0]*1000]
        caps = [1000,30000]
        self.assertEqual(rollout_groups(prompts,caps),[[0],[1]])

    def test_prompt_major_group_order_is_preserved(self):
        class Base:
            def __init__(self,**kwargs):
                self.model=torch.nn.Linear(1,1)
                self.model.config=SimpleNamespace(vocab_size=4)
                self.eos=torch.tensor([1])
            def generate(self,prompts,caps,group=1,**kwargs):
                return [dict(prompt=p,cap=c,sample=j) for p,c in zip(prompts,caps) for j in range(group)]
        support=SharedSupport((0,1,2,3),(1,2,3),'a'*64,'b'*64)
        sampler=supported_sampler(Base,support)()
        prompts=[[0,2,i%2] for i in range(129)]
        caps=[24576 if i%2 else 1024 for i in range(129)]
        actual=sampler.generate(prompts,caps,group=2,seed=42)
        expected=[dict(prompt=p,cap=c,sample=j) for p,c in zip(prompts,caps) for j in range(2)]
        self.assertEqual(actual,expected)


if __name__=='__main__':unittest.main()
