"""Regression checks for observed v15 failures, with no model/GPU benchmarks."""
import contextlib
import gzip
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from agent_rl.protocol import action_calls, action_messages
from spark_cpt.opd_budget import BUCKETS, TargetBudget
from spark_cpt.opd_curriculum import bounded_draw_count, initialize_curriculum
from spark_cpt.opd_trace import append_trace, distribution_sample
from spark_cpt.opd_validation_scoring import constraint_conflict, semantic_instruction


class Curriculum(unittest.TestCase):
    def test_new_curriculum_keeps_history_and_resumes_without_reset(self):
        old=TargetBudget(dict.fromkeys(BUCKETS,.2))
        old.settle('math',4_000_000,128)
        state=dict(step=490,target_budget=old.state_dict())
        recent=initialize_curriculum(state,dict(off=.25,low=.25,high=.5),old.shares)
        budget=TargetBudget(old.shares,recent['budget'])
        budget.settle('agentic_customer_service',262144,128)
        self.assertEqual(budget.next_bucket(),'math')
        recent['budget']=budget.state_dict()
        resumed=initialize_curriculum(state,dict(off=.25,low=.25,high=.5),old.shares)
        self.assertEqual(resumed['budget']['targets']['agentic_customer_service'],262144)
        self.assertEqual(state['target_budget']['targets']['math'],4_000_000)

    def test_long_code_wave_is_bounded_across_both_ranks_without_shortening_answers(self):
        rows=[dict(cap=16384) for _ in range(200)]
        count=bounded_draw_count(rows,cursor=7,world=2,maximum=128,
                                 cost=lambda r:r['cap'],target_limit=4*262144)
        self.assertEqual(count,32)
        self.assertEqual(rows[0]['cap'],16384)

    def test_replay_bound_accounts_for_both_ranks_actual_labels(self):
        rows=[2,100,2,100,2,100]
        self.assertEqual(bounded_draw_count(rows,cursor=0,world=2,maximum=3,
            cost=lambda n:n,target_limit=204),2)
        with self.assertRaises(ValueError):
            bounded_draw_count(rows,cursor=0,world=2,maximum=1,cost=lambda n:n,target_limit=101)


class ActionProtocol(unittest.TestCase):
    def test_real_v15_prose_plus_tool_call_can_execute_under_explicit_policy(self):
        text="I'll help you change your plan. First I need to verify your account."
        text+='<tool_call>svc_21790_ask_customer<arg_key>field</arg_key><arg_value>verification_code</arg_value></tool_call>'
        with self.assertRaises(ValueError):action_calls(text)
        self.assertEqual(action_calls(text,allow_commentary=True),[
            dict(name='svc_21790_ask_customer',arguments=dict(field='verification_code'))])

    def test_partial_or_extra_markup_is_never_ignored(self):
        for text in ('<tool_call>read_policy</tool_call><tool_call>write',
                     '<tool_call>read_policy</tool_call></arg_value>',
                     'I completed the refund.'):
            with self.assertRaises(ValueError):action_calls(text,allow_commentary=True)

    def test_action_policy_does_not_modify_server_messages_or_authorization_rules(self):
        original=[dict(role='system',content='Authenticate before writes.')]
        copy=action_messages(original,True)
        self.assertEqual(original[0]['content'],'Authenticate before writes.')
        self.assertIn('Authenticate before writes.',copy[0]['content'])
        self.assertIn('write-safety',copy[0]['content'])

    def test_protocol_error_and_token_exhaustion_remain_distinct(self):
        from agent_rl.remote_episodes import episodes
        class Client:
            def capabilities(self):return dict(task_registry_digest='fixed')
            def reset(self,*args,**kwargs):return dict(episode_id='one',messages=[dict(role='system',content='policy')],tools=[])
            def finalize(self,*args,**kwargs):return dict(success=False,truncated=kwargs['truncated'])
            def close(self,*args):pass
        class Sampler:
            def __init__(self,finished):self.finished=finished
            def generate(self,*args,**kwargs):return [dict(ids=[3,1] if self.finished else [3]*8,logp=[0.]*2 if self.finished else [0.]*8,finished=self.finished)]
        template=SimpleNamespace(prompt=lambda *a,**kw:[1],tok=SimpleNamespace(decode=lambda *a,**kw:'plain prose'))
        task=dict(id='one',lang='en',kind='refund',mode='off')
        protocol=episodes([task],Sampler(True),template,Client(),policy_version='test',action_cap=8)
        limit=episodes([task],Sampler(False),template,Client(),policy_version='test',action_cap=8)
        self.assertEqual(protocol[0]['stop_reason'],'invalid_action')
        self.assertEqual(limit[0]['stop_reason'],'token_limit')


class InstructionQuality(unittest.TestCase):
    def test_capped_semantic_instruction_is_a_failure_in_both_metrics(self):
        from spark_cpt.opd_validation import score_response
        row=dict(id='semantic',family='one',lang='en',mode='off',check='ifeval_g',
                 semantic_gold=dict(check='letter',gold='B'))
        result=score_response(row,'unfinished',dict(finished=False,ids=[1,2]),2,None)
        self.assertFalse(result['semantic_correct'])
        self.assertFalse(result['constraint_correct'])
        self.assertTrue(result['capped'])

    def test_json_markdown_conflict_is_quarantined(self):
        row=dict(user='Convert units.',gold=dict(instruction_id_list=[
            'detectable_format:json_format','detectable_format:number_bullet_lists'],kwargs=[{},dict(num_bullets=9)]))
        self.assertEqual(constraint_conflict(row),'json_combined_with_external_text_format')

    def test_semantics_are_independent_of_valid_json(self):
        row=dict(semantic_gold=dict(check='letter',gold='B'))
        self.assertTrue(semantic_instruction(row,'{"answer":"B"}'))
        self.assertFalse(semantic_instruction(row,'{"answer":"A"}'))
        self.assertIsNone(semantic_instruction({},'{"answer":"A"}'))


class Instrumentation(unittest.TestCase):
    def test_teacher_probabilities_use_actual_states_without_creating_gradients(self):
        from spark_cpt.opd_objective import SharedSupport
        support=SharedSupport((0,1,2),(0,1,2),'a'*64,'b'*64)
        hs=torch.tensor([[[1.,0.],[0.,1.]]],requires_grad=True)
        ht=torch.tensor([[[0.,1.],[1.,0.]]],requires_grad=True)
        weight=torch.tensor([[1.,0.],[0.,1.],[0.,0.]],requires_grad=True)
        facts=distribution_sample(hs,weight,ht,weight,torch.tensor([[True,False]]),support)
        self.assertEqual(len(facts),1)
        self.assertEqual(facts[0]['student_top'][0]['id'],0)
        self.assertEqual(facts[0]['teacher_top'][0]['id'],1)
        self.assertIsNone(weight.grad);self.assertIsNone(hs.grad);self.assertIsNone(ht.grad)

    def test_training_trace_files_are_bounded(self):
        with tempfile.TemporaryDirectory() as tmp:
            for i in range(30):append_trace(tmp,0,dict(step=i,text='x'*50),maximum_bytes=160,backups=2)
            files=list(Path(tmp).iterdir())
            self.assertLessEqual(len(files),3)
            self.assertTrue(all(p.stat().st_size<=160 for p in files))
            self.assertEqual(json.loads((Path(tmp)/'rank-0.jsonl').read_text().splitlines()[-1])['step'],29)


class NativeAgentUpdate(unittest.TestCase):
    def test_native_actions_use_student_ce_without_teacher_input(self):
        from spark_cpt.test_opd_prepared import Probe, Toy, Sampler
        from spark_cpt.opd_objective import SharedSupport
        from spark_cpt.rl_train import Dist
        class NativeProbe(Probe):
            def _forward_hidden(self,batch,model=None,box=None):
                if model is self.teacher:
                    self.assert_teacher_safe(batch)
                return super()._forward_hidden(batch,model,box)
            def assert_teacher_safe(self,batch):
                if any(5 in row['inputs'] for row in batch):
                    raise AssertionError('native prefix reached stock teacher')
        with tempfile.TemporaryDirectory() as tmp:
            support=SharedSupport((0,1,3,4),(1,3,4),'a'*64,'b'*64)
            args=SimpleNamespace(output=tmp,seed='native',microbatch=2,pack_length=16,samples=1,
                prompts_per_rank=1,rollout_rows=1,temperature=1.,prefill_tokens=16,
                grad_clip=1.,warmup_steps=1,agent_native_share=.125,recent_curriculum=True)
            student,teacher=Toy(4),Toy(5);opt=torch.optim.AdamW(student.parameters(),lr=.01)
            for group in opt.param_groups:group['base_lr']=.01
            run=NativeProbe(args,student,Sampler(support),SimpleNamespace(token_to_id=lambda s:3),
                opt,Dist(),torch.device('cpu'),teacher=teacher,support=support,
                update_targets=100000,max_waves=5,autocast=contextlib.nullcontext)
            records=[]
            for bucket in BUCKETS:
                for mode in ('off','low','high'):
                    for lang in (('hi','bn','ta','te','kn','mr','gu') if bucket in
                                 ('indic_retention','agentic_customer_service') else ('en',)):
                        row=dict(id=f'{bucket}/{mode}/{lang}',family=bucket+'/'+lang,split='train',
                                 lang=lang,mode=mode,budget_bucket=bucket)
                        if bucket in ('indic_retention','agentic_customer_service'):
                            row.update(objective='replay' if bucket=='indic_retention' else 'native_agent_replay',
                                ids=[5,3,1],loss_spans=[[1,3]],native_visible_targets=True,
                                oracle_success=True,teacher_bypassed=True)
                        else:row.update(objective='opd',prompt_ids=[0,4],cap=2)
                        records.append(row)
            path=Path(tmp)/'train.jsonl';path.write_text('\n'.join(json.dumps(r) for r in records))
            run.load_prepared([path]);result=run.step_prepared()
            self.assertEqual(result['native_agent_targets'],2)
            self.assertEqual(result['replay_targets'],2)
            self.assertEqual(result['opd_targets'],6)
            self.assertGreater(result['native_agent_ce_sum'],0)
            self.assertTrue(all(p.grad is None for p in teacher.parameters()))


if __name__=='__main__':unittest.main()
