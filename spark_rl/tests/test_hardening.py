"""CPU regressions for the audit failures, independent of paid GPU execution."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from spark_cpt._vendor.trl_gkd import generalized_jsd_loss
from spark_cpt.model_contract import assert_independent_models, output_weight_of
from spark_cpt.rl_train import Dist
from spark_cpt.teacher_reliability import admitted_teacher_sample, qualification_key, verify_teacher
from spark_rl.checkpoint import atomic_save, restore_optimizer_state
from spark_rl.data import normalize_ultradata_rl_row, normalize_updesh_row
from spark_rl.data_admission import audit_domain, family_split, prompt_fingerprint
from spark_rl.data_admission import assert_dataset_receipt
from spark_rl.evaluation_evidence import EvaluationRecorder, compare_reports, paired_evidence
from spark_rl.harness import verify_many
from spark_rl.losses import _union_kl_chunk, mopd_consolidation_loss
from spark_rl.specialists import mopd_sampling_weights
from spark_rl.state_contract import bind_recipe, capture_rng, file_sha256, restore_training_state
from spark_rl.teacher_admission import certify, require_teacher_admission


def task(i, **kwargs):
    return dict(id=str(i), family='problem/'+str(i), check='math', gold='2',
                messages=[dict(role='user',content='Question '+str(i))],
                mode='off', lang='en', cap=100, **kwargs)


def report_at(path, outcomes, *, checkpoint=None, family=None):
    recorder=EvaluationRecorder(path,checkpoint)
    for i,outcome in enumerate(outcomes):
        row=task(i)
        if family is not None:row['family']=family
        recorder.add('math',row,accuracy=outcome,closed=True,looped=False,
                     tokens=3,cap_hit=False,response=str(outcome))
    accuracy=sum(outcomes)/len(outcomes)
    return recorder.finish({'math':dict(n=len(outcomes),accuracy=accuracy,closed=1.,looped=0.),
                            '_composite':accuracy,'_closed':1.,'_looped':0.},Dist())


class ModelAndLossContractTests(unittest.TestCase):
    def test_shared_host_and_static_sampler_decode_use_untied_head(self):
        from spark_cpt.rollout import Sampler,rollout_attention
        from spark_rl.tests.test_losses_sampler_mopd import _tiny_untied_config,_tiny_untied_model
        for fast in (False,True):
            model=_tiny_untied_model(_tiny_untied_config(),seed=91).eval()
            prompt=[0,5,9];ids=list(prompt);expected=[];logps=[]
            with torch.no_grad():
                for _ in range(6):
                    logits=model(torch.tensor([ids]),return_logits=True)['logits'][0,-1].float()
                    token=int(logits.argmax());expected.append(token);ids.append(token)
                    logps.append(float(logits.log_softmax(-1)[token]))
                with rollout_attention():
                    actual=Sampler(model,eos_ids=(),fast=fast,kernels=False).generate([prompt],[6],group=1,temperature=0.)[0]
            self.assertEqual(actual['ids'],expected)
            self.assertLess(max(abs(a-b) for a,b in zip(actual['logp'],logps)),1e-4)

    def test_untied_projection_and_role_storage(self):
        model=nn.Module()
        model.config=SimpleNamespace(tie_word_embeddings=False)
        model.tok_embeddings=nn.Embedding(7,3)
        with self.assertRaises(ValueError):output_weight_of(model)
        model.lm_head=nn.Linear(3,7,bias=False)
        F.linear(torch.ones(1,3),output_weight_of(model)).sum().backward()
        self.assertIsNotNone(model.lm_head.weight.grad)
        self.assertIsNone(model.tok_embeddings.weight.grad)
        independent=copy.deepcopy(model)
        assert_independent_models(student=model,reference=independent)
        independent.lm_head.weight=model.lm_head.weight
        with self.assertRaises(ValueError):assert_independent_models(student=model,reference=independent)

    def test_full_vocabulary_matches_upstream_values_and_gradients(self):
        torch.manual_seed(101)
        h=torch.randn(5,4,requires_grad=True);w=torch.randn(11,4,requires_grad=True)
        th=torch.randn(5,4);tw=torch.randn(11,4)
        for divergence,beta in [('forward_kl',0.),('reverse_kl',1.),('js',.5)]:
            actual=_union_kl_chunk(h,w,th,tw,None,0,11,divergence,.01).mean()
            expected=generalized_jsd_loss(F.linear(h,w),F.linear(th,tw),beta=beta,reduction='batchmean')
            self.assertTrue(torch.allclose(actual,expected,atol=1e-6))
            gradients=torch.autograd.grad(actual,(h,w),retain_graph=True)
            expected_gradients=torch.autograd.grad(expected,(h,w),retain_graph=True)
            for got,want in zip(gradients,expected_gradients):
                self.assertTrue(torch.allclose(got,want,atol=1e-6))

    def test_large_kl_retains_corrective_gradient_and_vocab_mismatch_fails(self):
        h=torch.ones(1,1,requires_grad=True)
        w=torch.tensor([[2.],[-2.]],requires_grad=True)
        loss=_union_kl_chunk(h,w,h.detach(),-w.detach(),None,0,2,'reverse_kl',.01).sum()
        self.assertGreater(loss.item(),.01)
        loss.backward();self.assertGreater(w.grad.abs().sum().item(),0.)
        with self.assertRaisesRegex(ValueError,'aligned vocabulary'):
            mopd_consolidation_loss(h.view(1,1,1),w,h.detach().view(1,1,1),torch.ones(3,1),
                torch.zeros(1,1,dtype=torch.long),torch.ones(1,1,dtype=torch.bool))


class DataAndScoringContractTests(unittest.TestCase):
    def test_valid_short_instruction_answer_is_not_subject_to_prose_length_floor(self):
        from spark_rl.harness import verify_completion
        row=dict(id='short-if',check='ifeval_g',user='Answer in two words.',lang='en',mode='off',
                 gold={'instruction_id_list':['length_constraints:number_words'],
                       'kwargs':[{'num_words':2,'relation':'at most'}]})
        with patch('spark_rl.harness._check_ifeval_details',return_value=(1.,'')):
            self.assertTrue(verify_completion(row,'Hello world',finished=True).correct)

    def test_unclosed_agent_turns_cannot_execute_tools(self):
        from spark_rl.agent_env import builtin_workspace_tasks,run_agent_episode
        task=builtin_workspace_tasks()[0]
        for finished,text in [(True,'<tool_call>list_files</tool_call>'),
                              (False,'</think>\n<tool_call>list_files</tool_call>')]:
            episode=run_agent_episode(task,render_prompt_fn=lambda *a:[4,5],
                generate_fn=lambda *a:dict(ids=[9,1],logp=[-.1,-.1],finished=finished),
                decode_fn=lambda _:text,max_turns=1)
            self.assertFalse(episode.turns[0].finished)
            self.assertTrue(episode.turns[0].invalid_action)
            self.assertEqual(episode.turns[0].tool_results,[])

    def test_changed_dataset_bytes_invalidate_admission_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);folder=root/'math';folder.mkdir()
            train=folder/'train.jsonl';held=folder/'heldout.jsonl'
            train.write_text(json.dumps(task(1))+'\n');held.write_text(json.dumps(task(2))+'\n')
            manifest=dict(schema='spark_rl_dataset_v2',decontamination_ready=True,
                domains={'math':{'admitted':True}},files={str(p.relative_to(root)):file_sha256(p) for p in (train,held)})
            (root/'MANIFEST.json').write_text(json.dumps(manifest))
            assert_dataset_receipt(train,held,'math')
            train.write_text(json.dumps(task(3))+'\n')
            with self.assertRaisesRegex(ValueError,'dataset bytes'):assert_dataset_receipt(train,held,'math')

    def test_consolidation_cursors_do_not_overlap_ranks_or_replay_half_each_batch(self):
        from spark_rl.mopd import MopdConsolidator
        pools={'math':[task(i) for i in range(40)]}
        def make(rank):
            obj=object.__new__(MopdConsolidator)
            obj.teacher_models={'math':None};obj.teacher_bank={};obj.weights={'math':1.}
            obj.seed='cursor-test';obj.dist=SimpleNamespace(world=2,rank=rank)
            obj.domain_cursors={};obj._epoch_orders={}
            obj.domain_tokens={}
            return obj
        ranks=[make(0),make(1)];drawn=[]
        for step in range(3):
            for rank in ranks:
                _,batch=rank.draw_domain_batch(pools,step=step,prompts_per_rank=4)
                drawn += [r['id'] for r in batch]
        self.assertEqual(len(drawn),len(set(drawn)))
        resumed=make(0);resumed.domain_cursors=dict(ranks[0].domain_cursors)
        self.assertEqual(resumed.draw_domain_batch(pools,step=3,prompts_per_rank=4),
                         ranks[0].draw_domain_batch(pools,step=3,prompts_per_rank=4))

    def test_family_split_keeps_normalized_duplicate_prompts_together(self):
        rows=[task(i) for i in range(25)]
        rows.append(dict(task('duplicate'),messages=[dict(role='user',content='  QUESTION   0  ')]))
        train,heldout=family_split(rows,heldout_ratio=.3)
        self.assertFalse({prompt_fingerprint(r) for r in train}&{prompt_fingerprint(r) for r in heldout})
        self.assertFalse({r['family'] for r in train}&{r['family'] for r in heldout})

    def test_english_only_indic_pool_and_template_repetition_are_rejected(self):
        train=[task(i,target='en') for i in range(1100)]
        held=[task(i,target='en') for i in range(2000,2200)]
        result=audit_domain(train,held,'indic_if')
        self.assertFalse(result['admitted'])
        self.assertIn('missing_native_train_hi',result['failures'])
        same=[dict(r,messages=task(0)['messages']) for r in train]
        self.assertIn('insufficient_unique_training_prompts',audit_domain(same,held,'code')['failures'])

    def test_code_adapter_preserves_all_tests_and_math_requires_explicit_gold(self):
        row=normalize_ultradata_rl_row(dict(uuid='all',query='Print the input',ground_truth=dict(
            inputs=[str(i) for i in range(21)],outputs=[str(i) for i in range(21)])),config='Code',idx=0)
        self.assertEqual(len(row['gold']['tests']),21)
        self.assertIsNone(normalize_updesh_row(dict(messages=[dict(role='user',content='Question'),
            dict(role='assistant',content='I am unsure; try 7 or 12.')]),lang='hi',idx=0))
        boxed=normalize_updesh_row(dict(messages=[dict(role='user',content='Question'),
            dict(role='assistant',content=r'Answer \boxed{\frac{1}{2}}')]),lang='hi',idx=0)
        self.assertEqual(boxed['gold'],r'\frac{1}{2}')

    def test_code_cache_does_not_reuse_another_gold_or_missing_think_close(self):
        row=dict(id='same',check='code',lang='en',mode='off',gold=dict(fn_name='f',tests=[dict(args=[1],output=2)]))
        other=dict(row,gold=dict(fn_name='f',tests=[dict(args=[1],output=3)]))
        thinking=dict(row,mode='low')
        code='```python\ndef f(x): return x+1\n```'
        result=verify_many([row,other,thinking,row],[code]*4,[True]*4)
        self.assertEqual([r.correct for r in result],[True,False,False,True])

    def test_approved_five_way_mix_is_preserved(self):
        weights=mopd_sampling_weights()
        for domain in ('math','code','science','indic_if'):
            self.assertAlmostEqual(weights[domain],.2)
        self.assertAlmostEqual(sum(weights[d] for d in ('tool_calling','agentic_harness','long_context')),.2)


class RecoveryTests(unittest.TestCase):
    def test_checkpoint_io_failure_reaches_every_rank(self):
        from spark_rl.checkpoint import rank_zero_io
        def fail():raise OSError('volume full')
        with self.assertRaisesRegex(RuntimeError,'volume full'):rank_zero_io(Dist(),fail)
        peer=SimpleNamespace(rank=1,gather_objects=lambda _:['OSError: volume full',None],
                             barrier=lambda:self.fail('peer must fail before another barrier'))
        with self.assertRaisesRegex(RuntimeError,'volume full'):
            rank_zero_io(peer,lambda:self.fail('peer must not write root checkpoint'))

    def test_insufficient_disk_preserves_previous_checkpoint(self):
        from specialist_rl.checkpoint_io import CheckpointSpaceError
        with tempfile.TemporaryDirectory() as tmp:
            target=Path(tmp,'ckpt-best.pt');target.write_bytes(b'previous-good')
            with patch('spark_rl.checkpoint.shutil.disk_usage',return_value=SimpleNamespace(free=0)):
                with self.assertRaises(CheckpointSpaceError):atomic_save(target,{'weights':torch.ones(4)})
            self.assertEqual(target.read_bytes(),b'previous-good')
            self.assertFalse(target.with_suffix('.pt.tmp').exists())

    def test_engine_resume_keeps_parent_reference_and_separate_rollout(self):
        from spark_rl.engine import SpecialistTrainer
        parent=nn.Module();parent.tok_embeddings=nn.Embedding(8,3);parent.lm_head=nn.Linear(3,8,bias=False)
        parent.config=SimpleNamespace(tie_word_embeddings=False)
        tokenizer=SimpleNamespace(token_to_id=lambda _:7,get_vocab_size=lambda:8,decode=lambda *a,**k:'')
        renderer=SimpleNamespace(tokenizer=tokenizer)
        def build(*args,**kwargs):
            model=copy.deepcopy(parent)
            model.requires_grad_(not kwargs['frozen_copy'])
            return model,[],{}
        with tempfile.TemporaryDirectory() as tmp, \
             patch('spark_rl.remote_verifier.install_from_environment',return_value=object()), \
             patch('spark_rl.engine.build_spark_model',side_effect=build), \
             patch('spark_rl.engine.SparkPromptRenderer',return_value=renderer), \
             patch('spark_rl.engine.build_spark_sampler',side_effect=lambda m,**k:SimpleNamespace(model=m)), \
             patch('spark_cpt.train.build_optimizer',side_effect=lambda m,a:torch.optim.AdamW(m.parameters(),lr=.001)):
            args=dict(domain='code',init_dir=tmp,output_dir=tmp,weights_path=None,
                      train_items=[task(1)],heldout_items=[task(2)],contract={'version':'unit-test'})
            trainer=SpecialistTrainer(**args)
            with torch.no_grad():
                for parameter in trainer.model.parameters():parameter.add_(.1)
            trainer.state.update(step=3,cursor=96)
            trainer.save_step('ckpt-step-00003.pt')
            recovered=SpecialistTrainer(**args,resume=True)
            self.assertEqual(recovered.state['cursor'],96)
            self.assertEqual(recovered.state['step'],3)
            for key,value in parent.state_dict().items():
                self.assertTrue(torch.equal(recovered.ref_model.state_dict()[key],value))
                self.assertTrue(torch.equal(recovered.model.state_dict()[key],trainer.model.state_dict()[key]))
            assert_independent_models(student=recovered.model,reference=recovered.ref_model,rollout=recovered.rollout_model)

    def test_exact_model_optimizer_rng_round_trip_and_contract_rejection(self):
        torch.manual_seed(6);np.random.seed(7);random.seed(8)
        model=nn.Linear(3,2);opt=torch.optim.AdamW(model.parameters(),lr=.003)
        model(torch.randn(4,3)).square().sum().backward();opt.step();opt.zero_grad()
        contract=bind_recipe({'schema':'test'},dict(lr=.003))
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp,'checkpoint.pt')
            atomic_save(path,dict(model=model.state_dict(),optimizer=opt.state_dict(),contract=contract,
                world_size=1,rng_by_rank=[capture_rng()],state=dict(step=1,cursor=32)))
            expected_rng=(random.random(),np.random.random(),torch.rand(2))
            x=torch.randn(4,3)
            model(x).square().sum().backward();opt.step();opt.zero_grad()
            expected_weights=copy.deepcopy(model.state_dict())
            payload=torch.load(path,weights_only=False)
            restore_training_state(model,opt,payload,rank=0,world=1,contract=contract)
            observed_rng=(random.random(),np.random.random(),torch.rand(2))
            self.assertEqual(expected_rng[:2],observed_rng[:2]);self.assertTrue(torch.equal(expected_rng[2],observed_rng[2]))
            x=torch.randn(4,3)
            model(x).square().sum().backward();opt.step()
            for k,v in model.state_dict().items():self.assertTrue(torch.equal(v,expected_weights[k]),k)
            with self.assertRaisesRegex(ValueError,'contract mismatch'):
                restore_training_state(model,opt,payload,rank=0,world=1,contract={'changed':True})

    def test_optimizer_moment_precision_is_not_silently_reduced(self):
        parameter=nn.Parameter(torch.zeros(2,dtype=torch.bfloat16))
        opt=torch.optim.SGD([parameter],lr=.1,momentum=.9)
        state=opt.state_dict();key=state['param_groups'][0]['params'][0]
        state['state'][key]={'momentum_buffer':torch.tensor([1.00001,1.00002],dtype=torch.float32)}
        restore_optimizer_state(opt,state,preserve_dtypes=True)
        self.assertEqual(opt.state[parameter]['momentum_buffer'].dtype,torch.float32)
        self.assertTrue(torch.equal(opt.state[parameter]['momentum_buffer'],state['state'][key]['momentum_buffer']))


class EvidenceAndTeacherTests(unittest.TestCase):
    def test_teacher_finishing_is_insufficient_and_stale_contracts_fail(self):
        row=dict(task(1),check='math',budget_bucket='math')
        self.assertFalse(verify_teacher(row,'The answer is 99.'))
        self.assertTrue(verify_teacher(row,r'\boxed{2}'))
        verdict=dict(finished=True,closed=True,looped=False,verified_correct=True,
                     qualification_key=qualification_key(row,'teacher-sha'))
        self.assertTrue(admitted_teacher_sample(row,verdict,'teacher-sha'))
        self.assertFalse(admitted_teacher_sample(dict(row,cap=200),verdict,'teacher-sha'))
        self.assertFalse(admitted_teacher_sample(dict(row,prompt_ids=[4]),verdict,'teacher-sha'))
        self.assertFalse(admitted_teacher_sample(row,dict(verdict,verified_correct=False),'teacher-sha'))
        self.assertFalse(admitted_teacher_sample(row,verdict,'another-teacher'))

    def test_safety_is_separate_from_promotion_and_nan_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=report_at(Path(tmp,'base'),[0.]*100)
            same=report_at(Path(tmp,'same'),[0.]*100)
            improved=report_at(Path(tmp,'improved'),[1.]*20+[0.]*80)
            self.assertTrue(compare_reports(base,same,purpose='regression')['passed'])
            self.assertFalse(compare_reports(base,same)['passed'])
            self.assertTrue(compare_reports(base,improved)['passed'])
            self.assertFalse(compare_reports(dict(base,_records=None),improved)['passed'])
            with self.assertRaises(ValueError):compare_reports(base,dict(improved,_composite=float('nan')))
            looped=copy.deepcopy(improved);looped['_looped']=.04
            self.assertFalse(compare_reports(base,looped,purpose='regression')['passed'])

    def test_correlated_modes_do_not_count_as_independent_gains(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=report_at(Path(tmp,'base'),[0.]*100,family='one-problem')
            cand=report_at(Path(tmp,'cand'),[1.]*100,family='one-problem')
            evidence=paired_evidence(base,cand)
            self.assertEqual(evidence['families'],1)
            self.assertFalse(compare_reports(base,cand)['passed'])

    def test_independent_teacher_certificate_is_bound_to_evaluated_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);checkpoint=root/'teacher.pt';checkpoint.write_bytes(b'candidate')
            base=report_at(root/'base',[0.]*100,checkpoint={'sha256':'parent-sha'})
            cand=report_at(root/'cand',[1.]*20+[0.]*80,checkpoint={'sha256':file_sha256(checkpoint)})
            paths={}
            for name,data in [('base',base),('cand',cand)]:
                paths[name]=root/(name+'.json');paths[name].write_text(json.dumps(data))
            for name,items in [('final',[task(i) for i in range(100)]),('train',[task(1000)]),('dev',[task(1001)])]:
                paths[name]=root/(name+'.jsonl');paths[name].write_text(''.join(json.dumps(r)+'\n' for r in items))
            certify(checkpoint=checkpoint,baseline_report=paths['base'],candidate_report=paths['cand'],
                    final_tasks=paths['final'],train=paths['train'],development=paths['dev'],domain='math')
            self.assertTrue(require_teacher_admission(checkpoint,'math')['passed'])
            checkpoint.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'checkpoint changed'):require_teacher_admission(checkpoint,'math')


if __name__=='__main__':unittest.main()
