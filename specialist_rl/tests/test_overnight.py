import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from specialist_rl.overnight import allocate, group_quality
from specialist_rl.overnight_rewards import grounded_score, centered_advantages, arithmetic_contradictions
from specialist_rl.overnight_data import grounded_rows, reference_text


class OvernightPolicyTests(unittest.TestCase):
    def test_arithmetic_curriculum_has_exact_unique_worked_solutions(self):
        from specialist_rl.arithmetic_curriculum import problems
        rows=list(problems(20))
        self.assertEqual(len(rows),60)
        self.assertEqual(len({row[:4] for row in rows}),60)
        for level,a,b,c,gold,steps in rows:
            self.assertEqual(gold,a+b if level==1 else a*b-c)
            self.assertEqual(arithmetic_contradictions(steps+'\n</think>answer'),0)

    def item(self, fmt='plain', mode='off'):
        return {'mode':mode,'answer_format':fmt,'verified_answers':['१६८३']}

    def test_semantics_and_format_both_required_with_no_minimum_length(self):
        self.assertEqual(grounded_score(self.item(), '1683'),1)
        self.assertEqual(grounded_score(self.item(), 'unrelatedword '*100),0)
        self.assertEqual(grounded_score(self.item('json'), '{"answer":"1683"}'),1)
        for text in ('{"answer":"1683","other":true}', '{"answer":"wrong"}',
                     '{"answer":"wrong","answer":"1683"}', 'The answer is 1683'):
            self.assertEqual(grounded_score(self.item('json'),text),0)

    def test_thinking_must_close_and_no_extraneous_claims(self):
        self.assertEqual(grounded_score(self.item(mode='low'),'1683'),0)
        self.assertEqual(grounded_score(self.item(mode='low'),'reason</think>1683'),1)
        self.assertEqual(grounded_score(self.item('bullet'),'- 1683\nExtra unsupported claim'),0)
        self.assertEqual(grounded_score(self.item('tag'),'<answer>1683</answer>'),1)

    def test_centering_does_not_amplify_tiny_shaping_differences(self):
        a=centered_advantages([.1,.100001])
        self.assertLess(max(abs(v) for v in a),.000001)
        self.assertAlmostEqual(sum(a),0)

    def test_partial_translation_scores_are_informative(self):
        facts=[{'score':s,'lang_ok':1,'finished':True,'correct':False} for s in (.2,.6)]
        self.assertEqual(group_quality([.2,.6],facts),2)
        for f in facts:f['score']=0
        self.assertEqual(group_quality([-.1,-.5],facts),.25)

    def test_quota_allocation_is_exact(self):
        import random
        self.assertEqual(allocate({'math':.6,'science':.4},8,random.Random(0)),{'math':5,'science':3})

    def test_numeric_checks_skip_non_arithmetic_and_check_exact_fractions(self):
        self.assertEqual(arithmetic_contradictions('2 + 2 = 5\n</think>4'),1)
        self.assertEqual(arithmetic_contradictions('1 / 2 = 0.5\n</think>0.5'),0)
        self.assertEqual(arithmetic_contradictions('x + 2 = 5\nroughly 2+2=5\n</think>3'),0)
        self.assertEqual(arithmetic_contradictions('1 / 0 = 3\n</think>3'),0)

    def test_grounded_variants_have_base_and_off_ids_and_reference_passes(self):
        row={'id':'qa/a','pool':'knowledge','mode':'off','lang':'hi','split':'train',
             'user':'वर्ष १६८३\n\nQuestion: कब?\n\nAnswer with the exact words from the passage.',
             'gold':{'answers':['१६८३']}}
        def fake_render(renderer,item,user,mode,cap):return dict(item,user=user,mode=mode,cap=cap)
        with mock.patch('specialist_rl.overnight_data.render',side_effect=fake_render):
            rows=list(grounded_rows([row],None))
        self.assertEqual({r['id'] for r in rows},{'grounded-if/qa/a','grounded-if/qa/a/off'})
        for item in rows:
            text=reference_text(item)
            if item['mode']=='low':text='reason</think>'+text
            self.assertEqual(grounded_score(item,text),1)


if __name__=='__main__':unittest.main()
