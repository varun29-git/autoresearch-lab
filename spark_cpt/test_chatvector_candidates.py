import unittest
import torch

from spark_cpt.chatvector_candidates import select


class Candidates(unittest.TestCase):
    def test_fp32_arithmetic_and_protected_tied_embeddings(self):
        current={'tok_embeddings.weight':torch.ones(3,2),'layers.0.attn.qkv_proj.weight':torch.ones(2,2)*10}
        base={k:torch.zeros_like(v) for k,v in current.items()};post={k:torch.ones_like(v)*4 for k,v in current.items()}
        self.assertTrue(torch.equal(select(current,base,post,'vector-0.25')['layers.0.attn.qkv_proj.weight'],torch.full((2,2),11.)))
        self.assertTrue(torch.equal(select(current,base,post,'interpolation-0.25')['layers.0.attn.qkv_proj.weight'],torch.full((2,2),8.5)))
        for arm in ('baseline','vector-0.1','vector-0.25','interpolation-0.25'):
            self.assertTrue(torch.equal(select(current,base,post,arm)['tok_embeddings.weight'],current['tok_embeddings.weight']))
        self.assertTrue(torch.equal(select(current,base,post,'donor')['tok_embeddings.weight'],post['tok_embeddings.weight']))
        self.assertTrue(torch.equal(current['layers.0.attn.qkv_proj.weight'],torch.full((2,2),10.)))

    def test_bad_inventory_and_nonfinite_sources_fail_before_a_merge(self):
        with self.assertRaises(ValueError):select({'a':torch.ones(2)},{},{},'baseline')
        bad={'a':torch.tensor([float('nan')])}
        with self.assertRaises(ValueError):select(bad,bad,bad,'baseline')


if __name__=='__main__':unittest.main()
