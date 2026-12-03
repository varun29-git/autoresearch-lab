"""Toy CPU update/resume arithmetic. No language-model inference or GPU use."""
from __future__ import annotations

import contextlib
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest

import torch

from spark_cpt.opd_budget import BUCKETS
from spark_cpt.opd_checkpoint import save_exact, restore_exact, restore_forward_fork, link_best_checkpoint
from terminus.hashing import file_sha256
from spark_cpt.opd_objective import SharedSupport
from spark_cpt.opd_prepared import PreparedOPDRun
from spark_cpt.rl_train import Dist


class Toy(torch.nn.Module):
    def __init__(self, width):
        super().__init__()
        self.tok_embeddings = torch.nn.Embedding(8, width)
        self.embed_rot_out = torch.nn.Identity()

    def clear_fp8_weight_cache(self):
        pass


class Sampler:
    def __init__(self, support):
        self.opd_support_sha256 = support.sha256

    def load_from(self, model):
        pass

    def generate(self, prompts, caps, **kwargs):
        return [dict(ids=[3, 1], finished=True) for p in prompts]


class Probe(PreparedOPDRun):
    def _forward_hidden(self, row_batch, model=None, box=None):
        model = self.model if model is None else model
        return model.tok_embeddings(self._tensor(row_batch, 'inputs'))


class PreparedUpdate(unittest.TestCase):
    def test_forward_data_fork_keeps_fp32_moments_and_exposure(self):
        with tempfile.TemporaryDirectory() as tmp:
            model=Toy(4);opt=torch.optim.AdamW(model.parameters(),lr=.001)
            model.tok_embeddings.weight.sum().backward();opt.step()
            support=SharedSupport(tuple(range(8)),(1,3),'a'*64,'b'*64)
            original=model.tok_embeddings.weight.detach().clone()
            moment=next(iter(opt.state.values()))['exp_avg'].clone()
            state=dict(step=17,cursor={'old':9},baseline={'old':True},best={'step':16},
                target_budget={'targets':{'math':123}},seconds=50.,source_group_targets={'math':{'off':{'foundation':12}}})
            run=SimpleNamespace(model=model,opt=opt,support=support,state=state,out=Path(tmp),
                                dist=Dist(),device=torch.device('cpu'))
            saved=save_exact(run,contract_sha256='c'*64,lock_path=Path(tmp)/'.lock',reserve_bytes=0,buffer_bytes=0)
            best=Path(tmp)/'best-training-state.pt'
            link_best_checkpoint(saved['path'],best,lock_path=Path(tmp)/'.lock')
            self.assertEqual(best.stat().st_ino,Path(saved['path']).stat().st_ino)
            with torch.no_grad():model.tok_embeddings.weight.add_(7)
            opt.state.clear()
            run.state={'step':0,'source_group_targets':{'agentic_customer_service':{'off':{}}}}
            restore_forward_fork(run,saved['path'],expected_sha256=file_sha256(saved['path']))
            torch.testing.assert_close(model.tok_embeddings.weight,original,rtol=0,atol=0)
            torch.testing.assert_close(next(iter(opt.state.values()))['exp_avg'],moment,rtol=0,atol=0)
            self.assertEqual(run.state['target_budget']['targets']['math'],123)
            self.assertEqual(run.state['seconds'],50.)
            self.assertEqual(run.state['cursor'],{})
            self.assertIsNone(run.state['baseline'])
            self.assertIn('agentic_customer_service',run.state['source_group_targets'])
            restore_forward_fork(run,saved['path'],expected_sha256=file_sha256(saved['path']),preserve_state=True)
            self.assertEqual(run.state['cursor'],{'old':9})
            self.assertEqual(run.state['best']['step'],16)
            self.assertEqual(run.state['baseline'],{'old':True})
            Path(saved['path']).unlink()
            self.assertTrue(best.is_file())

    def test_update_ledger_and_exact_checkpoint_resume(self):
        torch.manual_seed(49)
        support = SharedSupport(tuple(range(8)), (1, 3, 4, 5, 6, 7), 'a'*64, 'b'*64)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = SimpleNamespace(output=tmp, seed='probe', microbatch=2, pack_length=16,
                samples=1, prompts_per_rank=1, rollout_rows=1, temperature=1.,
                prefill_tokens=16, grad_clip=1., warmup_steps=1, trace_every=1)
            student, teacher = Toy(4), Toy(5)
            optimizer = torch.optim.AdamW(student.parameters(), lr=.01)
            for group in optimizer.param_groups:
                group['base_lr'] = .01
            tokenizer = SimpleNamespace(token_to_id=lambda s: 3,decode=lambda ids,**kwargs:repr(ids))
            run = Probe(args, student, Sampler(support), tokenizer, optimizer, Dist(),
                torch.device('cpu'), teacher=teacher, support=support,
                update_targets=100000, max_waves=5, autocast=contextlib.nullcontext)
            rows = []
            for bucket in BUCKETS:
                for mode in ('off', 'low', 'high'):
                    for lang in (('hi', 'bn', 'ta', 'te', 'kn', 'mr', 'gu') if bucket == 'indic_retention' else ('en',)):
                        row = dict(id=f'{bucket}/{mode}/{lang}', family=bucket+'/'+lang,
                                   split='train', lang=lang, mode=mode, budget_bucket=bucket)
                        if bucket == 'indic_retention':
                            row.update(objective='replay', ids=[0, 6, 1], loss_spans=[[1, 3]], native_visible_targets=True)
                        else:
                            row.update(objective='opd', prompt_ids=[0, 4], cap=2)
                        rows.append(row)
            data = root/'data.jsonl'
            data.write_text('\n'.join(json.dumps(r) for r in rows))
            run.load_prepared([data])
            before = student.tok_embeddings.weight.detach().clone()
            started=time.monotonic()
            result = run.step_prepared()
            self.assertLessEqual(result['seconds'],time.monotonic()-started+1.)
            self.assertEqual(result['trained_target_tokens'], 10)
            self.assertEqual(result['opd_targets'], 8)
            self.assertEqual(result['replay_targets'], 2)
            self.assertEqual(set(result['allocation']['targets'].values()), {2})
            self.assertFalse(torch.equal(before, student.tok_embeddings.weight))
            self.assertTrue(all(p.grad is None for p in teacher.parameters()))
            selected = student.tok_embeddings.weight.detach().clone()
            contract = 'c'*64
            options = dict(contract_sha256=contract, lock_path=root/'.checkpoint.lock',
                           reserve_bytes=0, buffer_bytes=0)
            saved = save_exact(run, **options)
            expected_rng = torch.rand(3)
            with torch.no_grad():
                student.tok_embeddings.weight.add_(1)
            restore_exact(run, saved['path'], contract_sha256=contract)
            torch.testing.assert_close(student.tok_embeddings.weight, selected, rtol=0, atol=0)
            torch.testing.assert_close(torch.rand(3), expected_rng, rtol=0, atol=0)
            self.assertEqual(run.state['target_budget']['targets'], dict.fromkeys(BUCKETS, 2))
            moments = [s['exp_avg'] for s in optimizer.state.values()]
            self.assertTrue(moments and all(t.dtype == torch.float32 for t in moments))
            for step in (2, 3):
                run.state['step'] = step
                save_exact(run, **options)
            self.assertEqual(sorted(p.name for p in root.glob('ckpt-????????.pt')),
                             ['ckpt-00000002.pt', 'ckpt-00000003.pt'])
            run.state['step'] = 4
            with self.assertRaisesRegex(RuntimeError, 'coordinated checkpoint stop'):
                save_exact(run, **dict(options, reserve_bytes=1 << 62))
            self.assertTrue((root/'ckpt-00000003.pt').exists())


if __name__ == '__main__':
    unittest.main()
