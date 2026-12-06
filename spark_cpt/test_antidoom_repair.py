import unittest
import json
from pathlib import Path
import tempfile
from spark_cpt.antidoom_repair import jsonl_snapshot
from spark_cpt.antidoom_repair import alternatives,partition,valid_pair,unique_pairs,distinct_alternatives,task_fingerprint,limit_closures,reasoning_loop_pair


class AntiDoomTests(unittest.TestCase):
    def test_jsonl_keeps_unicode_line_separators_inside_prompts(self):
        rows=[{'prompt':'a\u2028b\u2029c\x85d'},{'prompt':'next record'}]
        raw='\n'.join(json.dumps(r,ensure_ascii=False) for r in rows)+'\n'
        self.assertEqual(jsonl_snapshot(raw.encode()),rows)

    def test_live_jsonl_reader_waits_for_partial_utf8_tail(self):
        from spark_cpt.antidoom_mine import read_complete
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'live.jsonl';p.write_bytes(b'{"ok":true}\n{"text":"\xe2\x80')
            self.assertEqual(read_complete(p),[{'ok':True}])
    def test_conditional_filter_survives_extreme_logprobs(self):
        self.assertEqual(alternatives({1:0.,2:-800.,3:-2000.},1,temperature=.01,min_p=.01),[2])
        self.assertEqual(alternatives({1:0.,2:-8.,3:-20.},1,temperature=1.,min_p=.01),[2])

    def test_exact_ids_and_holdout_are_enforced(self):
        row=dict(context_token_ids=[0,4,11],rejected_token_id=12,chosen_token_ids=[13],partition='train')
        self.assertTrue(valid_pair(row,vocab_size=20))
        self.assertFalse(valid_pair({**row,'chosen_token_ids':[12]},vocab_size=20))
        self.assertFalse(valid_pair({**row,'partition':'holdout'},vocab_size=20))
        self.assertFalse(valid_pair(row,vocab_size=20,max_length=3))

    def test_duplicate_contexts_do_not_inflate_corpus(self):
        row=dict(context_token_ids=[0,4,11],rejected_token_id=12,prompt_fingerprint='same')
        self.assertEqual(len(unique_pairs([row,row])),1)
        self.assertEqual(partition('a  prompt'),partition('a prompt'))
        self.assertEqual(task_fingerprint('Question: A  Math Problem'),task_fingerprint('a math problem'))

    def test_surface_variants_of_loop_are_not_positive_labels(self):
        row=dict(rejected_decoded='Wait',chosen_token_ids=[3,4,5],
                 multi_chosen_decoded=[' wait','WAIT','Therefore'],chosen_logprobs=[-1,-2,-3])
        result=distinct_alternatives(row)
        self.assertEqual(result['chosen_token_ids'],[5])
        self.assertEqual(result['chosen_logprobs'],[-3])
        self.assertEqual(row['chosen_token_ids'],[3,4,5])

    def test_closure_limit_after_source_downsampling(self):
        # Keeping all closures after dropping loop rows would exceed 20%.
        rows=[dict(kind='verified_closure') for _ in range(20)]+[dict(kind='repetition') for _ in range(20)]
        result=limit_closures(rows)
        self.assertEqual(sum(r['kind']=='verified_closure' for r in result),5)
        self.assertEqual(sum(r['kind']=='repetition' for r in result),20)

    def test_code_literals_and_final_answers_are_not_thinking_negatives(self):
        make=lambda text:dict(kind='repetition',context_with_chat_template=text)
        self.assertTrue(reasoning_loop_pair(make('<think>Wait. Wait.')))
        self.assertFalse(reasoning_loop_pair(make('<think>Example:\n```python\nx="000000000000000"')))
        self.assertFalse(reasoning_loop_pair(make('<think>Done.</think>```python\n')))
        self.assertTrue(reasoning_loop_pair(dict(kind='reference_anchor')))

    def test_gate_rejects_faster_but_less_correct_model(self):
        from spark_cpt.antidoom_eval import gate
        base=dict(complete=True,tasks=64,errors=0,correct=40,loops=12,capped=20,
                  by_kind={'math':{'correct':40}},by_mode={'off':{'correct':16}})
        good={**base,'correct':41,'loops':0,'capped':1,'by_kind':{'math':{'correct':41}}}
        self.assertTrue(gate(base,good)['passed'])
        self.assertFalse(gate(base,{**good,'correct':39})['passed'])
        self.assertFalse(gate(base,{**good,'by_mode':{'off':{'correct':15}}})['passed'])


if __name__=='__main__':unittest.main()
