"""Small CPU regressions for the defects found in the live OPD audit."""
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

from spark_cpt.opd_monitor import choice_answer, regression
from spark_cpt.opd_prepared_main import validate_inputs
from spark_cpt.opd_objective import SharedSupport
from terminus.hashing import file_sha256


class MonitorChecks(unittest.TestCase):
    def test_all_ten_choices_and_no_reasoning_variable_guess(self):
        for letter in 'ABCDEFGHIJ':
            for text in (letter, f'Answer: {letter}', f'\\boxed{{{letter}}}', f'**{letter}**'):
                self.assertEqual(choice_answer('let A = x. </think>'+text), letter)
        self.assertIsNone(choice_answer('let A = x and B = 3'))
        self.assertIsNone(choice_answer('Answer: J', allowed='ABCD'))

    def test_native_answer_labels(self):
        for text in ('उत्तर: C', 'উত্তর: C', 'விடை: C', 'பதில்: C', 'సమాధానం: C', '**సమాధానం: C**',
                     'ಉತ್ತರ: C', 'જવાબ: C', '**અંતિમ જવાબ: C**', 'उत्तरः C'):
            self.assertEqual(choice_answer('</think>'+text), 'C')
        self.assertIsNone(choice_answer('</think>उत्तर: C है क्योंकि'))
        self.assertIsNone(choice_answer('</think>उत्तर: J', allowed='ABCD'))

    def test_paired_evidence_and_native_guard(self):
        old = dict(_outcomes={str(i):True for i in range(36)}, indic_retention=dict(ce=1.))
        new = dict(_outcomes=dict(old['_outcomes']), indic_retention=dict(ce=1.))
        for i in range(2):new['_outcomes'][str(i)]=False
        self.assertFalse(regression(new,old)['bad'])
        for i in range(6):new['_outcomes'][str(i)]=False
        self.assertTrue(regression(new,old)['bad'])
        new['_outcomes']=dict(old['_outcomes']);new['indic_retention']['ce']=1.2
        self.assertTrue(regression(new,old)['bad'])

    def test_tiny_native_span_cannot_force_a_rollback(self):
        import copy
        cells=[dict(lang='bn',mode='off',targets=12,nll=1.2),
               dict(lang='bn',mode='high',targets=512,nll=512.),
               dict(lang='hi',mode='high',targets=10000,nll=10000.)]
        old=dict(_outcomes={'same':True},indic_retention=dict(ce=10513.2/10524,cells=cells))
        new=copy.deepcopy(old);new['indic_retention']['cells'][0]['nll']=4.
        new['indic_retention']['ce']=10516/10524
        self.assertFalse(regression(new,old)['bad'])
        new['indic_retention']['cells'][1]['nll']=800.
        new['indic_retention']['ce']=10804/10524
        self.assertTrue(regression(new,old)['bad'])

    def test_receipt_rejects_changed_actual_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for name in ('train','monitor','tokenizer','weights','model.safetensors','id-map'):
                (root/name).write_text(name)
            args=SimpleNamespace(train=str(root/'train'), monitor_file=str(root/'monitor'),
                tokenizer=str(root/'tokenizer'), weights=str(root/'weights'),teacher_init=tmp,
                identities=str(root/'identities.json'), id_map=str(root/'id-map'))
            identity={str(root/n):dict(sha256=file_sha256(root/n)) for n in ('weights','model.safetensors')}
            Path(args.identities).write_text(json.dumps(identity))
            support=SharedSupport((0,1),(1,),file_sha256(args.tokenizer),file_sha256(args.id_map))
            receipt=dict(files={n:dict(sha256=file_sha256(root/n)) for n in ('train','monitor')})
            self.assertEqual(validate_inputs(args,receipt,support),{k:v['sha256'] for k,v in identity.items()})
            args.output=tmp;args.resume=True;args.fork_from=str(root/'retired-parent.pt');args.fork_sha256='f'*64
            (root/'ckpt-00000017.pt').touch()
            self.assertEqual(validate_inputs(args,receipt,support),{k:v['sha256'] for k,v in identity.items()})
            (root/'train').write_text('changed')
            with self.assertRaisesRegex(ValueError,'train content'):
                validate_inputs(args,receipt,support)


if __name__ == '__main__':unittest.main()
