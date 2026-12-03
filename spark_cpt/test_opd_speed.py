"""Numerical qualification for opt-in throughput changes; no benchmark data."""
import unittest
import torch

from spark_cpt.opd_objective import SharedSupport, exact_reverse_kl, supported_sampler


class FusedHead(unittest.TestCase):
    def test_loss_diagnostics_and_masked_gradients_match_reference(self):
        for chunk in (1, 3, 20):
            torch.manual_seed(13)
            hs = torch.randn(2, 5, 8, requires_grad=True)
            sw = torch.randn(17, 8, requires_grad=True)
            ht = torch.randn(2, 5, 12, requires_grad=True)
            tw = torch.randn(17, 12, requires_grad=True)
            mask = torch.rand(2, 5) > .4
            support = SharedSupport(tuple(range(17)), (0, 2, 4, 7, 8, 11, 16), 'a'*64, 'b'*64)
            outputs = [exact_reverse_kl(hs, sw, ht, tw, mask, support, chunk=chunk,
                normalizer=19, engine=engine) for engine in ('reference', 'fused')]
            torch.testing.assert_close(outputs[0][0], outputs[1][0])
            torch.testing.assert_close(outputs[0][1], outputs[1][1])
            gradients = [torch.autograd.grad(o[0] * .7, (hs, sw), retain_graph=True) for o in outputs]
            for a, b in zip(*gradients):
                torch.testing.assert_close(a, b, atol=2e-7, rtol=2e-5)
            self.assertIsNone(ht.grad)
            self.assertIsNone(tw.grad)
            self.assertEqual(int(gradients[1][1][1].count_nonzero()), 0)
            self.assertTrue(outputs[1][1][~mask].eq(0).all())

    def test_equal_distributions_and_empty_mask(self):
        support = SharedSupport((0, 1, 2), (0, 1, 2), 'a'*64, 'b'*64)
        for full in (True, False):
            h = torch.randn(1, 3, 4, requires_grad=True)
            w = torch.randn(3, 4, requires_grad=True)
            loss, values = exact_reverse_kl(h, w, h.detach(), w.detach(),
                torch.full((1, 3), full), support, chunk=2, engine='fused')
            loss.backward()
            self.assertLess(abs(float(loss.detach())), 1e-7)
            self.assertTrue(h.grad.eq(0).all())


def gpu_model(seed=71):
    from terminus.spark import SparkBitNetLlama, spark_x26_1_7b_config
    torch.manual_seed(seed)
    cfg = spark_x26_1_7b_config(vocab_size=97, dim=512, n_layers=4, n_heads=2,
        n_kv_heads=1, ffn_dim=768, max_seq_len=2048, local_attention_window=128,
        global_attention_every=4, linear_backend='torch', quantize_activations=False,
        fp8_backward='bf16', fp8_quantizer='torch', fp8_cache_weights=False,
        fused_pointwise=False, fused_qkv=False, loss_backend='checkpoint',
        attention_backend='sdpa_reference')
    return SparkBitNetLlama(cfg).to(device='cuda', dtype=torch.bfloat16).eval()


@unittest.skipUnless(torch.cuda.is_available(), 'native GPU qualification')
class NativeSpeed(unittest.TestCase):
    def test_nonfinite_sampler_rows_are_rejected_without_fabricated_targets(self):
        from spark_cpt import decode_kernels
        long=dict(dtype=torch.long,device='cuda')
        logits=torch.full((1,97),float('nan'),device='cuda')
        tokens=torch.zeros(1,**long);running=torch.ones(1,device='cuda',dtype=torch.int8)
        live=torch.zeros(1,**long);produced=torch.zeros(1,**long)
        finished=torch.zeros_like(running);invalid=torch.zeros_like(running)
        out=torch.full((1,4),2,**long);lp=torch.zeros(1,4,device='cuda')
        decode_kernels.sample(logits,tokens,running,live,produced,finished,torch.full((1,),4,**long),
            out,lp,torch.zeros((),**long),torch.zeros((),**long),torch.tensor([1],**long),
            temperature=1.,pad=2,invalid=invalid)
        self.assertEqual(int(invalid[0]),1)
        self.assertEqual(int(produced[0]),0)
        self.assertEqual(int(running[0]),0)
        self.assertTrue(out.eq(2).all())

    def test_full_support_bf16_loss_and_gradient(self):
        torch.manual_seed(31)
        hs = torch.randn(1, 193, 2048, device='cuda', dtype=torch.bfloat16, requires_grad=True)
        sw = (torch.randn(65536, 2048, device='cuda', dtype=torch.bfloat16) * .02).requires_grad_()
        ht = torch.randn(1, 193, 2560, device='cuda', dtype=torch.bfloat16)
        tw = torch.randn(65536, 2560, device='cuda', dtype=torch.bfloat16) * .02
        support = SharedSupport(tuple(range(65536)), tuple(range(44131)), 'a'*64, 'b'*64)
        mask = torch.ones(1, 193, device='cuda', dtype=torch.bool)
        outputs = [exact_reverse_kl(hs, sw, ht, tw, mask, support, chunk=64,
            normalizer=262144, engine=e) for e in ('reference', 'fused')]
        torch.testing.assert_close(outputs[0][1], outputs[1][1], atol=2e-5, rtol=3e-5)
        grads = [torch.autograd.grad(o[0], (hs, sw), retain_graph=True) for o in outputs]
        for a, b in zip(*grads):
            a, b = a.float().flatten(), b.float().flatten()
            self.assertGreater(float(torch.nn.functional.cosine_similarity(a, b, dim=0)), .9999)
            self.assertLess(float((a-b).norm()/a.norm()), .006)

    def test_flash_prefill_cache_and_graph_support(self):
        from spark_cpt.rollout import Sampler, rollout_attention
        model = gpu_model()
        prompts = [[5, 6, 7], [3+i%90 for i in range(271)], [9, 10, 11]] * 3
        caps = [37, 65, 3] * 3
        support = SharedSupport(tuple(range(97)), (1, 5, 8, 11, 16, 20, 33, 49, 81), 'a'*64, 'b'*64)
        cls = supported_sampler(Sampler, support)
        host, fast = cls(model), cls(model, graph_loop=True, flash_prefill=True)
        with rollout_attention():
            host.fused_bookkeeping = False
            reference_sample = host.generate(prompts, caps, temperature=.8, seed=19, prefill_tokens=250)
            host.fused_bookkeeping = True
            fused_sample = host.generate(prompts, caps, temperature=.8, seed=19, prefill_tokens=250)
            self.assertEqual(reference_sample, fused_sample)
            expected = host.generate(prompts, caps, temperature=0., prefill_tokens=250)
            got = fast.generate(prompts, caps, temperature=0., prefill_tokens=250)
            a = fast.generate(prompts, caps, temperature=.8, seed=11)
            b = fast.generate(prompts, caps, temperature=.8, seed=11)
        for x, y in zip(expected, got):
            self.assertEqual(x['ids'], y['ids'])
            torch.testing.assert_close(torch.tensor(x['logp']), torch.tensor(y['logp']), atol=.02, rtol=.01)
        self.assertEqual([r['ids'] for r in a], [r['ids'] for r in b])
        self.assertTrue(all(set(r['ids']) <= set(support.generation_ids) for r in a))
        self.assertTrue(all(len(r['ids']) <= caps[i] for i,r in enumerate(a)))
        with fast.evaluation_full_vocabulary():
            self.assertFalse(fast.graph_loop)
            self.assertFalse(fast.flash_prefill)
        self.assertTrue(fast.graph_loop)
        self.assertTrue(fast.flash_prefill)


if __name__ == '__main__':
    unittest.main()
