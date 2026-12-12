"""Tests for untied lm_head fixes, GSPO/POPO/SDPO/RLSD losses, MOPD+TrOPD, and HF export."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import torch
import torch.nn as nn

from spark_cpt.rl_train import Dist
from spark_rl.checkpoint import export_hf_safetensors, prune_checkpoints, unmap_spark_state_dict
from spark_rl.losses import (
    group_advantages,
    gspo_sequence_loss,
    mopd_consolidation_loss,
    output_weight_of,
    rlsd_token_advantages,
    sdpo_self_distill_loss,
)
from spark_rl.mopd import MopdConsolidator, load_teacher_models
from spark_rl.sampler import build_spark_sampler, rollout_attention
from terminus.spark import SparkBitNetLlama, _map_spark_state_dict, spark_x26_1_7b_config


def _tiny_untied_config():
    return spark_x26_1_7b_config(
        dim=16,
        n_layers=2,
        n_heads=2,
        n_kv_heads=1,
        ffn_dim=32,
        vocab_size=64,
        global_attention_every=2,
        local_attention_window=4,
        max_seq_len=32,
        fuse_projections=True,
        linear_backend="torch",
        quantize_activations=False,
        fp8_backward="bf16",
        fp8_quantizer="torch",
        fp8_cache_weights=False,
        fused_pointwise=False,
        fused_qkv=False,
        loss_backend="checkpoint",
    )


def _tiny_untied_model(cfg, *, seed: int = 0) -> SparkBitNetLlama:
    torch.manual_seed(seed)
    m = SparkBitNetLlama(cfg)
    m.lm_head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)
    nn.init.normal_(m.lm_head.weight, std=0.25)
    return m


class _DummyTok:
    def decode(self, ids, skip_special_tokens=False):
        return " ".join(str(x) for x in ids)


class LossesSamplerMopdTests(unittest.TestCase):
    def test_untied_sampler_matches_model_logits_exactly(self):
        cfg = _tiny_untied_config()
        model = _tiny_untied_model(cfg, seed=7).eval()
        self.assertIsNot(output_weight_of(model), model.tok_embeddings.weight)

        sampler = build_spark_sampler(model, eos_ids=(1,), pad_id=2)
        prompt = [0, 5, 12, 19]
        with torch.no_grad():
            ref = model(torch.tensor([prompt]), None, return_logits=True)["logits"][0, -1].float()
        with rollout_attention():
            gen = sampler.generate([prompt], [4], group=1, temperature=0.0, seed=1)
        self.assertEqual(gen[0]["ids"][0], int(ref.argmax().item()))

    def test_gspo_cispo_popo_rlsd_and_sdpo_gradients(self):
        torch.manual_seed(11)
        bsz, seq, dim, vocab = 2, 10, 16, 64
        hidden = torch.randn(bsz, seq, dim, requires_grad=True)
        head = torch.randn(vocab, dim, requires_grad=True)
        t_hidden = torch.randn(bsz, seq, dim)
        t_head = torch.randn(vocab, dim)

        targets = torch.randint(0, vocab, (bsz, seq))
        segments = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1, -1, -1], [0, 0, 0, 0, 0, 0, -1, -1, -1, -1]])
        mask = segments >= 0
        old_lp = torch.full((bsz, seq), -3.5)
        ref_lp = torch.full((bsz, seq), -3.0)

        adv, keep = group_advantages([-1.0, 1.0, 0.0, 1.0], group_size=2, mode="popo")
        self.assertEqual(keep.tolist(), [True, True, True, True])
        self.assertEqual(adv[0].item(), 0.0)
        self.assertGreater(adv[1].item(), 0.0)

        tok_adv = rlsd_token_advantages(torch.ones(bsz, seq), old_lp, ref_lp, mask, alpha=0.5)
        self.assertTrue((tok_adv[mask] > 1.0).all())

        # Decoupled GSPO outer loss + SDPO token loss
        loss_gspo, s_gspo = gspo_sequence_loss(
            hidden, head, targets, segments, mask, old_lp, tok_adv, ref_logp=ref_lp, kl_coef=0.02
        )
        loss_sdpo, s_sdpo = sdpo_self_distill_loss(
            hidden, head, t_hidden, t_head, mask, mask, targets=targets, divergence="trust_reverse_kl", kl_cap=6.0
        )
        self.assertEqual(s_gspo["sequences"], 3)
        self.assertGreater(s_sdpo["tokens"], 0)
        (loss_gspo + 0.25 * loss_sdpo).backward()
        self.assertIsNotNone(hidden.grad)
        self.assertTrue(torch.isfinite(hidden.grad).all())
        self.assertTrue(torch.isfinite(head.grad).all())

        # CISPO branch smoke
        loss_cispo, _ = gspo_sequence_loss(
            hidden.detach().requires_grad_(True), head.detach().requires_grad_(True), targets, segments, mask, old_lp, tok_adv, cispo=True
        )
        loss_cispo.backward()

    def test_vram_resident_mopd_without_oprd_and_hf_roundtrip(self):
        cfg = _tiny_untied_config()
        student = _tiny_untied_model(cfg, seed=1)
        t_math = _tiny_untied_model(cfg, seed=2)
        t_code = _tiny_untied_model(cfg, seed=3)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ck_m = root / "t_math.pt"
            ck_c = root / "t_code.pt"
            torch.save({"model": t_math.state_dict()}, ck_m)
            torch.save({"model": t_code.state_dict()}, ck_c)

            res_map, bank, shell = load_teacher_models(
                {"math": ck_m, "code": ck_c},
                build_teacher_fn=lambda _p: _tiny_untied_model(cfg, seed=0),
                device=torch.device("cpu"),
                resident_on_device=True,
                require_admission=False,  # Synthetic CPU fixture; production defaults to certified teachers.
            )
            self.assertIsNone(bank)
            self.assertIsNone(shell)
            self.assertEqual(set(res_map.keys()), {"math", "code"})

            sampler = build_spark_sampler(student, eos_ids=(1,), pad_id=2)
            opt = torch.optim.AdamW(student.parameters(), lr=1e-3)
            for pg in opt.param_groups:
                pg["base_lr"] = 1e-3

            def _fwd(batch, *, model):
                x = torch.from_numpy(__import__("numpy").stack([r["inputs"] for r in batch]))
                h = model.embed_rot_in(model.tok_embeddings(x))
                cos, sin = model.rotary(x.shape[1], device=h.device, dtype=h.dtype)
                for layer in model.layers:
                    h = layer(h, cos, sin, None, None)
                return model.embed_rot_out(model.norm(h))

            consolidator = MopdConsolidator(
                student=student,
                teacher_models=res_map,
                sampler=sampler,
                tokenizer=_DummyTok(),
                optimizer=opt,
                dist=Dist(),
                device=torch.device("cpu"),
                pack_length=24,
                microbatch=2,
                oprd_weight=0.0,
                top_k=16,
                forward_hidden_fn=_fwd,
                render_prompt_fn=lambda msgs, tools=None, mode="low": [0, 7, 8, 9],
            )
            pools = {
                "math": [{"id": "m1", "check": "math", "gold": "2", "messages": [{"role": "user", "content": "1+1"}], "cap": 6, "lang": "en", "mode": "off"}],
                "code": [{"id": "c1", "check": "math", "gold": "2", "messages": [{"role": "user", "content": "1+1"}], "cap": 6, "lang": "en", "mode": "off"}],
            }
            m0 = consolidator.step(pools, step=0, prompts_per_rank=1, group=2)
            m1 = consolidator.step(pools, step=1, prompts_per_rank=1, group=2)
            self.assertEqual(m0["domain"], "code")
            self.assertEqual(m1["domain"], "math")
            self.assertEqual(m0["oprd"] >= 0.0, True)

            # Verify HF export & inverse mapping round-trip cleanly preserves untied lm_head
            init_dir = root / "init"
            init_dir.mkdir()
            (init_dir / "config.json").write_text('{"tie_word_embeddings": false}\n')
            export_dir = root / "exported"
            export_hf_safetensors(student, init_dir, export_dir, metadata={"ok": True})
            from safetensors.torch import load_file
            loaded_raw = load_file(str(export_dir / "model.safetensors"))
            self.assertIn("lm_head.weight", loaded_raw)
            remapped = _map_spark_state_dict(loaded_raw, cfg)
            self.assertTrue(torch.allclose(remapped["lm_head.weight"], student.lm_head.weight.detach().to(torch.bfloat16)))

            # Verify checkpoint pruning preserves ckpt-best.pt
            ck_dir = root / "cks"
            ck_dir.mkdir()
            for k in range(5):
                p = ck_dir / f"ckpt-step-{k:05d}.pt"
                p.write_text("x")
            best = ck_dir / "ckpt-best.pt"
            best.write_text("best")
            prune_checkpoints(ck_dir, keep_last=2, pinned=[best])
            self.assertTrue(best.is_file())
            self.assertEqual(len(list(ck_dir.glob("ckpt-step-*.pt"))), 2)

            # Direct check that OPRD off skips residual conflict loss cleanly
            h_s = torch.randn(1, 4, 16, requires_grad=True)
            h_t = torch.randn(1, 4, 16)
            w = torch.randn(64, 16, requires_grad=True)
            tgt = torch.randint(0, 64, (1, 4))
            msk = torch.ones(1, 4, dtype=torch.bool)
            l_no_oprd, _ = mopd_consolidation_loss(h_s, w, h_t, w, tgt, msk, oprd_weight=0.0, top_k=16)
            l_no_oprd.backward()
            self.assertIsNotNone(h_s.grad)


if __name__ == "__main__":
    unittest.main()
