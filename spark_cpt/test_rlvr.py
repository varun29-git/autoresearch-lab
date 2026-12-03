"""Numerical and failure-boundary checks for the post-OPD RLVR phase."""
import copy
import importlib.util
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch

from spark_cpt.rlvr_policy import recipe, validate_recipe, centered_advantages, shaped_reward, next_cell
from spark_cpt.rlvr_loss import loss_from_logprobs
from spark_cpt.opd_checkpoint import publish_exact_payload, link_best_checkpoint


class FixtureModel(torch.nn.Module):
    def __init__(self):
        super().__init__();self.tok_embeddings=torch.nn.Embedding(32,8);self.embed_rot_out=torch.nn.Identity()
    def forward(self,inputs,*args,**kwargs):
        return self.embed_rot_out(self.tok_embeddings(inputs))
    def clear_fp8_weight_cache(self):pass


def fixture_run(root,dist):
    import contextlib
    from spark_cpt.rlvr_train import RLVRRun
    torch.manual_seed(99);model=FixtureModel();reference=copy.deepcopy(model).eval().requires_grad_(False)
    opt=torch.optim.AdamW(model.parameters(),lr=5e-7)
    for group in opt.param_groups:group['base_lr']=group['lr']
    a=SimpleNamespace(output=str(root),pack_length=512,microbatch=1)
    return RLVRRun(a,model,None,SimpleNamespace(token_to_id=lambda _:3),opt,dist,torch.device('cpu'),
        autocast=contextlib.nullcontext,kl_reference=reference,config=recipe(),train_rows=[],client=None,template=None)


def fixture_rows():
    from agent_rl.packing import pack
    # Left padding and tool/user tokens are never policy labels.
    return pack([dict(ids=[0,4,5,6,1],loss_spans=[[3,5]],logp=[-3.,-3.],advantage=.5)],512)


class PolicyTests(unittest.TestCase):
    def test_caps_and_schedule_cannot_change_silently(self):
        r=recipe(start='2026-12-04T20:00:00+05:30',training_end='2026-12-05T06:30:00+05:30',
                 finish='2026-12-05T08:00:00+05:30',extension_deadline='2026-12-05T12:00:00+05:30')
        validate_recipe(r)
        for key,value in [('temperature',.8),('forced_close',True),('optimizer_updates_per_batch',2)]:
            changed=copy.deepcopy(r);changed[key]=value
            with self.assertRaises(ValueError):validate_recipe(changed)
        changed=copy.deepcopy(r);changed['shares'].pop('science')
        with self.assertRaises(ValueError):validate_recipe(changed)

    def test_censoring_and_zero_variance_do_not_manufacture_a_gradient(self):
        advantages,keep=centered_advantages([1.,0.,-100.],[True,True,False])
        self.assertEqual(advantages,[.5,-.5,0.]);self.assertEqual(keep,[True,True,False])
        for rewards,eligible in [([1.,1.,1.],[True]*3),([1.,0.,0.],[True,False,False])]:
            self.assertEqual(centered_advantages(rewards,eligible),([0.]*3,[False]*3))
        with self.assertRaises(ValueError):centered_advantages([float('nan'),0],[True,True])

    def test_success_always_beats_incorrect_early_exit_and_looping(self):
        worst_success=shaped_reward(correct=True,closed=True,tokens=16384,cap=16384,looped=True)
        self.assertGreater(worst_success,.8)
        for length in (0,1,8000,16384):
            self.assertLess(shaped_reward(correct=False,closed=True,tokens=length,cap=16384),worst_success)
        self.assertEqual(shaped_reward(correct=True,closed=True,tokens=20,cap=100,critical_violation=True),-1.)

    def test_target_debt_keeps_every_bucket_and_mode(self):
        r=recipe();targets=dict.fromkeys(r['shares'],0);modes={b:dict.fromkeys(r['mode_shares'],0) for b in targets}
        for _ in range(1000):
            b,m=next_cell(targets,r['shares'],modes,r['mode_shares']);targets[b]+=100;modes[b][m]+=100
        for b,share in r['shares'].items():
            self.assertAlmostEqual(targets[b]/sum(targets.values()),share,delta=.002)
            for m,weight in r['mode_shares'].items():self.assertAlmostEqual(modes[b][m]/targets[b],weight,delta=.01)


class VerifierTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec('math_verify'),'math-verify is required on the trainer CPU preparation environment')
    def test_math_requires_the_final_box_not_a_number_inside_thinking(self):
        from spark_cpt.rlvr_verifiers import strict_math
        self.assertTrue(strict_math(r'\boxed{\frac{1}{2}}','0.5'))
        self.assertTrue(strict_math('work</think>\\boxed{१२}','12'))
        self.assertFalse(strict_math('The number 2 occurs in my reasoning.</think>3','2'))
        self.assertFalse(strict_math(r'\boxed{2}</think>\boxed{3}','2'))
        self.assertFalse(strict_math('2','2'))

    def test_capped_code_never_calls_the_execution_service(self):
        from spark_cpt.rlvr_verifiers import score_response
        class Client:
            def check_code(self,*args):raise AssertionError('capped code must not execute')
        row=dict(id='code/a/off',family='a',mode='off',check='code',gold={'tests':[{}]},lang='en')
        fact=score_response(row,'```python\nprint(1)',dict(finished=False,ids=[4]*16),16,Client())
        self.assertFalse(fact['correct']);self.assertEqual(fact['grading']['category'],'capped')


class NumericalTests(unittest.TestCase):
    def test_cropped_logprobs_write_back_into_full_packed_capacity(self):
        with tempfile.TemporaryDirectory() as temporary:
            dist=SimpleNamespace(on=False,world=1,rank=0,sum=lambda values,device:list(values),grads=lambda _:None)
            run=fixture_run(temporary,dist);rows=fixture_rows();run.old_logprobs(rows)
            self.assertEqual(len(rows[0]['old_logp']),512)
            self.assertEqual(len(rows[0]['ref_logp']),512)
            self.assertTrue(torch.isfinite(torch.tensor(rows[0]['old_logp'])).all())
            self.assertEqual(rows[0]['mask'].sum(),2)
            result=run.apply_update(rows)
            self.assertEqual(result['tokens'],2);self.assertTrue(torch.isfinite(torch.tensor(result['grad_norm'])))

    def test_chunked_global_token_mean_matches_dense_gradient_with_correction_and_kl(self):
        torch.manual_seed(2)
        old=torch.randn(19)*.1-2;behavior=old+torch.linspace(-.8,.8,19)
        adv=torch.tensor([1.,-.5,.2,-1.,.4]*4)[:19];ref=old-.02
        parameter=(old+.03).clone().requires_grad_()
        expected,stats=loss_from_logprobs(parameter,old,behavior,adv,ref,normalizer=19)
        expected.backward();gradient=parameter.grad.clone();parameter.grad=None
        for start,end in [(0,3),(3,11),(11,19)]:
            loss,_=loss_from_logprobs(parameter[start:end],old[start:end],behavior[start:end],adv[start:end],ref[start:end],normalizer=19)
            loss.backward()
        self.assertTrue(torch.allclose(parameter.grad,gradient,atol=1e-7))
        self.assertEqual(stats['tokens'],19)
        # Independent dense expression, including correction on the KL term.
        value=parameter.detach().clone().requires_grad_();ratio=(value-old).exp();weight=(old-behavior).exp().clamp(max=2)
        delta=ref-value;k3=delta.exp()-delta-1
        reference=(weight*(-torch.minimum(ratio*adv,ratio.clamp(.8,1.28)*adv)+.01*k3)).sum()/19
        reference.backward();self.assertTrue(torch.allclose(value.grad,gradient,atol=1e-7))

    def test_invalid_log_probabilities_fail_before_optimizer_mutation(self):
        valid=torch.zeros(3)
        with self.assertRaises(ValueError):loss_from_logprobs(torch.full((3,),float('nan')),valid,valid,valid,valid,normalizer=3)
        with self.assertRaises(RuntimeError):loss_from_logprobs(torch.full((3,),25.),valid,valid,valid,valid,normalizer=3)


class StorageTests(unittest.TestCase):
    def test_one_rolling_resume_preserves_both_phase_best_links(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);policy=dict(lock_path=root/'.lock',reserve_bytes=0,buffer_bytes=0)
            def save(step,keep=2):
                return publish_exact_payload(root,dict(model={'x':torch.tensor([step])},run_state={'step':step}),
                    retained_resume_points=keep,**policy)
            save(1);link_best_checkpoint(root/'ckpt-00000001.pt',root/'best-training-state.pt',lock_path=root/'.lock')
            save(2);save(3,keep=1)
            link_best_checkpoint(root/'ckpt-00000003.pt',root/'rlvr-best-training-state.pt',lock_path=root/'.lock')
            save(4,keep=1)
            self.assertEqual([p.name for p in root.glob('ckpt-*.pt')],['ckpt-00000004.pt'])
            self.assertEqual(torch.load(root/'best-training-state.pt',weights_only=False)['run_state']['step'],1)
            self.assertEqual(torch.load(root/'rlvr-best-training-state.pt',weights_only=False)['run_state']['step'],3)


def distributed_cpu_check():
    import os
    import torch.distributed as distributed
    from spark_cpt.rl_train import Dist
    distributed.init_process_group('gloo');rank=distributed.get_rank();torch.set_num_threads(1)
    dist=Dist.__new__(Dist);dist.on=True;dist.rank=rank;dist.world=distributed.get_world_size();dist.dist=distributed
    run=fixture_run('/tmp/rlvr-asymmetric-cpu',dist)
    rows=fixture_rows() if rank==0 else []
    result=run.apply_update(rows)
    weights=run.model.tok_embeddings.weight.detach();values=[torch.empty_like(weights) for _ in range(dist.world)]
    distributed.all_gather(values,weights)
    if result['tokens']!=2 or any(not torch.equal(values[0],v) for v in values):
        raise AssertionError('asymmetric global-normalized update diverged')
    if rank==0:print('RLVR_TWO_RANK_CPU_PASSED',flush=True)
    distributed.destroy_process_group()


if __name__=='__main__':
    import sys
    if '--distributed' in sys.argv:distributed_cpu_check()
    else:unittest.main()
