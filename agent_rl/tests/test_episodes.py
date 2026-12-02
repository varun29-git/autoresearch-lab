import unittest
import os
from pathlib import Path
from agent_rl.environment import scenario,oracle_calls
from agent_rl.protocol import Template,assistant_call,END
from agent_rl.episodes import episodes
from agent_rl.packing import pack


class CompleteEpisodeTests(unittest.TestCase):
    def test_multi_turn_native_template_roundtrip_masks_only_sampled_actions(self):
        root=Path(__file__).resolve().parents[2]/'specialist_rl/inputs'
        tokenizer=Path(os.environ.get('CI1_AGENT_TOKENIZER',root/'tokenizer.json'))
        if not tokenizer.exists():self.skipTest('requires the external campaign tokenizer artifact')
        template=Template(root/'chat_template.jinja',tokenizer)
        tasks=[scenario(i,'hi') for i in (0,4,5,10)]
        class OracleSampler:
            def generate(self,prompts,caps,**kwargs):
                out=[]
                for prompt in prompts:
                    text=template.tok.decode(prompt,skip_special_tokens=False)
                    task=next(s for s in tasks if s['customer'] in text)
                    # This fake sampler is only a CPU environment/packing test.
                    # The production trainer always uses the native model sampler.
                    index=text.count('<tool_call>')
                    name,args=oracle_calls(task)[index]
                    rendered=template.text([assistant_call(name,args)],[],False)
                    completion=rendered.split('</think>',1)[1]
                    ids=template.tok.encode(completion,add_special_tokens=False).ids
                    out.append({'ids':ids,'logp':[-1.]*len(ids),'finished':True})
                return out
        results=episodes(tasks,OracleSampler(),template,context=8192)
        self.assertTrue(all(r['success'] for r in results))
        self.assertTrue(any(len(r['decisions'])==8 for r in results))
        for result in results:
            for decision in result['decisions']:
                row=pack([decision],8192)[0]
                self.assertEqual(row['mask'].sum(),len(decision['logp']))
                self.assertFalse(row['mask'][:decision['loss_spans'][0][0]-1].any())
                self.assertTrue((row['targets'][~row['mask']]==-100).all())


if __name__=='__main__':unittest.main()
