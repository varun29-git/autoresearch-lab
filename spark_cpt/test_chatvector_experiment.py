import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from spark_cpt.chatvector_experiment import prepare,score,write


class Experiment(unittest.TestCase):
    def test_panel_freeze_and_natural_completion_gate(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);prepare(root);original=(root/'screen-tasks.jsonl').read_bytes()
            prepare(root);self.assertEqual(original,(root/'screen-tasks.jsonl').read_bytes())
            rows=[dict(id='finished',task='json',mode='high',lang='hi',gold={'x':1}),
                  dict(id='unfinished',task='json',mode='high',lang='hi',gold={'x':1}),
                  dict(id='unclosed',task='json',mode='high',lang='hi',gold={'x':1})]
            (root/'screen-tasks.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
            folder=root/'results/screen/baseline';folder.mkdir(parents=True)
            write(folder/'GENERATED.json',dict(complete=True))
            records=[dict(id=r['id'],text='reasoning</think>{"x":1}',token_ids=[4,9,1],
                          eos=r['id']!='unfinished',closed=r['id']!='unclosed',capped=r['id']=='unfinished') for r in rows]
            (folder/'generations.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
            report=score(root,'baseline','screen')
            self.assertEqual(report['groups']['all']['accuracy'],1/3)
            self.assertEqual(report['groups']['all']['natural_completion'],1/3)
            self.assertFalse(report['quality_qualified'])
            (root/'screen-tasks.jsonl').write_text('corrupt')
            with self.assertRaises(ValueError):prepare(root)

    def test_docker_verifier_isolation_and_complete_sample_identity(self):
        from spark_cpt.chatvector_experiment import verifier
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);samples=[dict(id='a',entry_point='sum_even',code='')]
            with patch('spark_cpt.chatvector_experiment.subprocess.run') as run:
                run.return_value.stdout='{"id":"a","passed":false}\n';run.return_value.stderr=''
                self.assertEqual(verifier(root,samples,'check'),{'a':False})
                args=run.call_args.args[0]
                for flag in ('--network=none','--read-only','--cap-drop=ALL','--security-opt=no-new-privileges'):
                    self.assertIn(flag,args)
                self.assertFalse(any('docker.sock' in a or a=='--gpus' for a in args))
                run.return_value.stdout=''
                with self.assertRaises(ValueError):verifier(root,samples,'omitted')


if __name__=='__main__':unittest.main()
