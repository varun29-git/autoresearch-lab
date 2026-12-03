"""CPU regressions for observed scoring, coverage and checkpoint-selection defects."""
import copy
import contextlib
import gzip
import json
from pathlib import Path
import random
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import torch

from agent_rl.sandbox_code import same_text
from spark_cpt.opd_validation_contract import (SCHEMA, balanced, code_issues,
    canonical_choices, compare, digest, load_manifest, monitor_due, summarize)
from spark_cpt.opd_validation_scoring import grade_code, instruction_contract, instruction_flags


def facts(n, correct, prefix='x', **extra):
    return [dict(id=prefix+str(i),family=prefix+str(i),lang='en',mode='off',
                 correct=i<correct,**extra) for i in range(n)]


def report(math, code):
    return dict(protocol_sha256='fixed',selection_domains=['math','code'],
        math=summarize(facts(36,math,'math')),code=summarize(facts(36,code,'code')),
        indic_retention=dict(ce=1.,languages={}),_composite=(math+code)/72)


class ValidationContracts(unittest.TestCase):
    def test_compressed_prepared_pack_preserves_records(self):
        from spark_cpt.opd_prepared import prepared_records
        records = [dict(id='first', family='a'), dict(id='second', family='b')]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'train.jsonl.gz'
            with gzip.open(path, 'wt') as target:
                for row in records:
                    target.write(json.dumps(row)+'\n')
            self.assertEqual(list(prepared_records([path])), records)

    def test_code_formatting_copies_share_a_cluster(self):
        from spark_cpt.prepare_opd_code_clusters import cluster
        problem = 'Given an array a_i, print the sum of its elements.'
        wrapped = ('Solve the following coding problem using the programming language python:\n'
                   'Given an array ai, print the sum of its elements.\n'
                   'The input will be given via stdin and the output should be printed to stdout.')
        groups, _ = cluster(dict(original=problem, copy=wrapped,
                                 different='Find a shortest path in a directed graph.'))
        self.assertEqual(len(groups), 2)
        self.assertTrue(any(set(v)=={'original','copy'} for v in groups.values()))

    def test_unreadable_and_nonunique_contracts_are_excluded(self):
        self.assertIn('missing_image_or_formula', code_issues('The function is [Image].'))
        self.assertIn('example_only_problem', code_issues('Example\nInput\n1\nOutput\n2'))
        self.assertIn('semantic_checker_required', code_issues(
            'Print any of the optimal solutions.', dict(tests=[{}], checker='tokens')))

    def test_explicit_case_insensitive_checker_keeps_numeric_outputs_exact(self):
        self.assertTrue(same_text('yes\n', 'YES', 'tokens_casefold'))
        self.assertFalse(same_text('yes', 'YES', 'tokens'))
        self.assertFalse(same_text('9007199254740993', '9007199254740992', 'tokens_casefold'))

    def test_numeric_source_options_are_remapped_without_changing_answer(self):
        labels,texts,gold=canonical_choices(dict(label=['1','2','3'],text=['wrong','right','wrong']), '2')
        self.assertEqual(gold,'B');self.assertEqual(texts[labels.index(gold)],'right')

    def test_multiple_valid_answers_require_semantic_checker(self):
        problem='Find a shortest common subsequence. If there are multiple solutions, output any.'
        self.assertIn('semantic_checker_required',code_issues(problem,{'tests':[{}],'checker':'tokens'}))
        self.assertFalse(same_text('YES\n1 1\n','YES\n1 5\n','tokens'))

    def test_token_whitespace_keeps_large_integers_exact(self):
        self.assertTrue(same_text('1  2\n3\n','1\n2 3','tokens'))
        self.assertFalse(same_text('9007199254740993','9007199254740992','tokens'))
        self.assertFalse(same_text('1.0','1','tokens'))

    def test_missing_definition_and_float_contract_quarantined(self):
        self.assertIn('missing_image_or_formula',code_issues('Define deviation as <image>.'))
        self.assertIn('float_checker_required',code_issues('Relative error below 1e-6',{'tests':[{}],'checker':'tokens'}))

    def test_more_math_cannot_hide_code_collapse(self):
        old,new=report(32,3),report(36,0)
        self.assertGreater(new['_composite'],old['_composite'])
        result=compare(new,old)
        self.assertFalse(result['can_select_best']);self.assertIn('code',result['blocked_domains'])

    def test_family_paired_domain_regression_and_native_guard(self):
        old,new=report(32,20),report(32,12)
        self.assertTrue(compare(new,old)['bad'])
        same=copy.deepcopy(old);same['indic_retention']['ce']=1.11
        self.assertTrue(compare(same,old)['native_bad'])
        same['protocol_sha256']='changed'
        with self.assertRaises(ValueError):compare(same,old)

    def test_english_and_indic_are_not_weighted_by_raw_case_counts(self):
        rows=facts(1,1,'en')+facts(100,0,'hi',target='hi')
        self.assertEqual(summarize(rows)['macro_accuracy'],.5)

    def test_language_variants_do_not_create_independent_confidence(self):
        one=facts(1,1)
        many=[dict(one[0],id='variant'+str(i)) for i in range(100)]
        a,b=summarize(one),summarize(many)
        self.assertEqual(b['families'],1)
        self.assertIsNone(b['accuracy_ci95'])
        self.assertEqual(a['family_mean_ci95'],b['family_mean_ci95'])

    def test_selection_counts_distinct_parents(self):
        rows=[dict(id=f'{i}/{mode}',family=str(i),mode=mode) for i in range(10) for mode in ('off','low','high')]
        result=balanced(rows,30,lambda r:r['mode'])
        self.assertEqual(len(result),10)
        self.assertEqual({r['mode'] for r in result},{'off','low','high'})

    def test_many_constraint_types_cannot_crowd_out_other_modes(self):
        rows=[dict(id=f'{mode}/{i}',family=f'{mode}/{i}',mode=mode,kind=i)
              for mode in ('off','low','high') for i in range(100)]
        result=balanced(rows,9,lambda r:(r['mode'],r['kind']))
        self.assertEqual([sum(r['mode']==m for r in result) for m in ('off','low','high')],[3,3,3])

    def test_cadence_uses_elapsed_time_and_measured_progress(self):
        state=dict(baseline={},last_monitor_seconds=100.,last_monitor_targets=1_000_000)
        self.assertFalse(monitor_due(state,seconds=5499.,targets=50_000_000,minutes=90))
        self.assertTrue(monitor_due(state,seconds=5500.,targets=6_000_000,minutes=90))
        self.assertFalse(monitor_due(state,seconds=5500.,targets=1_000_000,minutes=90))
        self.assertTrue(monitor_due(state,seconds=10900.,targets=1_000_000,minutes=90))

    def test_manifest_rejects_changed_bytes_and_training_overlap(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);data=root/'cases.jsonl';manifest=root/'manifest.json'
            data.write_text(json.dumps(dict(id='a',family='parent',split='monitor',lang='en',mode='off',validation_qualified=True))+'\n')
            manifest.write_text(json.dumps(dict(schema=SCHEMA,admitted=True,pools={'code':dict(path=str(data),sha256=digest(data),rows=1,selection_eligible=True)})))
            load_manifest(manifest)
            with self.assertRaises(ValueError):load_manifest(manifest,forbidden_families={'parent'})
            data.write_text(data.read_text()+'\n')
            with self.assertRaises(ValueError):load_manifest(manifest)


class ScoringContracts(unittest.TestCase):
    class Checker:
        def __init__(self,name):pass
        def build_description(self,keyword='hello'):self.keyword=keyword
        def get_instruction_args(self):return {'keyword':self.keyword}
        def check_following(self,text):return self.keyword in text

    def test_short_constraint_compliant_answer_has_no_invented_word_floor(self):
        row=dict(user='Say hello.',gold=dict(instruction_id_list=['keyword'],kwargs=[{'keyword':'hello'}]))
        self.assertEqual(instruction_flags(row,'hello',registry={'keyword':self.Checker}),[True])

    def test_random_defaults_rejected_without_changing_rng_state(self):
        class RandomChecker(self.Checker):
            def build_description(self,keyword=None):self.keyword=keyword if keyword else random.randint(1,100000)
        row=dict(user='Say hello.',gold=dict(instruction_id_list=['keyword'],kwargs=[{}]))
        state=random.getstate()
        self.assertEqual(instruction_contract(row,registry={'keyword':RandomChecker}),'unspecified_random_constraint')
        self.assertEqual(random.getstate(),state)

    def test_code_is_not_executed_locally_and_failures_remain_distinct(self):
        class Remote:
            calls=0
            def check_code(self,source,gold):
                self.calls+=1
                return dict(success=False,passed=1,total=2,attempted=2,error='wrong_answer')
        remote=Remote();row={'gold':{'tests':[{},{}]}}
        self.assertEqual(grade_code(row,'```python\ndef broken(:\n```',remote)['category'],'syntax_error')
        self.assertEqual(remote.calls,0)
        result=grade_code(row,'```python\nprint(3)\n```',remote)
        self.assertEqual(result['category'],'wrong_answer');self.assertEqual(result['passed'],1)
        self.assertEqual(remote.calls,1)


class ValidationExecution(unittest.TestCase):
    def run_fixture(self,root,unavailable=False):
        from agent_rl.sandbox_client import SandboxUnavailable
        from spark_cpt import opd_validation
        later_generation=threading.Event();main_thread=threading.get_ident();scoring_threads=[]
        class Sampler:
            calls=0
            def load_from(self,model):pass
            def evaluation_full_vocabulary(self):return contextlib.nullcontext()
            def generate(self,prompts,caps,**kwargs):
                self.calls+=1
                if self.calls>1:later_generation.set()
                return [dict(ids=[10 if self.calls==1 else 20,1],finished=True) for p in prompts]
        class Client:
            def check_code(self,source,gold):
                if unavailable:raise SandboxUnavailable('fixture unavailable')
                if not later_generation.wait(3):raise AssertionError('grading blocked later generation')
                return dict(success=True,passed=1,total=1,attempted=1,error=None)
        def row(pool,check):
            return dict(id=pool,family=pool,mode='off',lang='en',prompt_ids=[1],cap=128,
                check=check,gold={'tests':[dict(input='',output='1')]} if check=='code' else 'A')
        selected=dict(code=[row('code','code')],science=[row('science','letter')],native_replay=[],agent_episodes=[])
        manifest=dict(pools={k:dict(selection_eligible=k in ('code','science')) for k in selected})
        run=SimpleNamespace(out=root,state={'step':1},model=torch.nn.Linear(1,1),sampler=Sampler(),
            a=SimpleNamespace(pack_length=128,response_caps=dict(off=8192,low=16384,high=16384),prefill_tokens=128,
                              rollout_rows=1),
            tok=SimpleNamespace(decode=lambda ids,**kw:'```python\nprint(1)\n```' if ids[0]==10 else 'A'),
            dist=SimpleNamespace(world=1,rank=0,gather_objects=lambda value:[value]),template=None,
            stop_at=time.time()+60)
        original=opd_validation.score_response
        def score(*args,**kwargs):
            if args[0]['check']=='letter':scoring_threads.append(threading.get_ident())
            return original(*args,**kwargs)
        detector=SimpleNamespace(DetectorFactory=SimpleNamespace(seed=None),detect=lambda text:'en')
        with patch.dict('sys.modules',{'langdetect':detector}),patch('agent_rl.remote_episodes.episodes',return_value=[]),patch.object(opd_validation,'score_response',side_effect=score):
            result=opd_validation.evaluate(run,selected,manifest=manifest,protocol_sha256='fixture',
                                          code_client=Client(),agent_client=Client())
        self.assertEqual(scoring_threads,[main_thread])
        self.assertTrue(run.model.training)
        trace=list((Path(root)/'validation').rglob('*.jsonl.gz'))
        self.assertEqual(len(trace),1)
        with gzip.open(trace[0],'rt') as source:events=[json.loads(x) for x in source]
        self.assertEqual(sum(e.get('event')=='generation' for e in events),2)
        return result,events

    def test_remote_grading_overlaps_generation_and_math_style_checks_stay_on_main_thread(self):
        with tempfile.TemporaryDirectory() as tmp:
            result,events=self.run_fixture(tmp)
        self.assertTrue(result['valid']);self.assertEqual(result['code']['correct'],1)
        self.assertEqual(result['science']['correct'],1)

    def test_infrastructure_failure_preserves_generation_and_invalidates_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            result,events=self.run_fixture(tmp,unavailable=True)
        self.assertFalse(result['valid']);self.assertIsNone(result['_composite'])
        self.assertTrue(result['unavailable'])


if __name__=='__main__':unittest.main()
