"""Small real-autograd check of the replay path, without allocating a real model."""
import base64
import struct
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch


class ReplayAutogradTests(unittest.TestCase):
    def test_heldout_preserves_quarantine_and_excludes_legacy_monitor_families(self):
        import hashlib,json
        from specialist_rl.overnight import install
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            rows=[{'id':f'held-{i}','pool':'math','lang':'hi','mode':'off'} for i in range(100)]
            finalists=[r for r in rows if int(hashlib.sha256(r['id'].encode()).hexdigest()[:8],16)%4==0]
            bad,legacy=finalists[:2]
            train=root/'train.jsonl';held=root/'heldout.jsonl';exclude=root/'exclude.jsonl'
            train.write_text(json.dumps({'id':'train','pool':'math','lang':'hi','mode':'off'})+'\n')
            held.write_text(''.join(json.dumps(r)+'\n' for r in rows))
            exclude.write_text(json.dumps(bad)+'\n')
            historical=root/'legacy.jsonl';historical.write_text(json.dumps(legacy)+'\n')
            replay=root/'replay.jsonl';replay.write_text(json.dumps({'id':'train','pool':'math'})+'\n')
            cls=install({'replay_weight':.1,'role':'stem','replay_files':[str(replay)],
                         'required_replay_pools':['math'],'legacy_monitor_artifact':str(historical)},'test-policy')
            run=object.__new__(cls)
            run.a=SimpleNamespace(langs='!en',modes={'off':1.},mix={'math':1.},exclude=str(exclude),seed='test',eval_per_pool=20)
            run.load(str(train),str(held))
            monitor={r['id'] for r in run.heldout['math']};final={r['id'] for r in run.final_heldout['math']}
            self.assertNotIn(bad['id'],monitor|final)
            self.assertNotIn(legacy['id'],final)
            self.assertFalse(monitor&final)

    def test_final_alias_preserves_existing_regular_final_checkpoint(self):
        from specialist_rl.overnight import install
        from spark_cpt import rl_train
        install({'replay_weight':.1},'test-policy')
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'model-best.pt').write_bytes(b'selected weights')
            previous=root/'model-final.pt';previous.write_bytes(b'previous final')
            rl_train.save(previous,{'state':{'step':12}})
            self.assertEqual(previous.read_bytes(),b'previous final')
            self.assertTrue((root/'model-overnight-final.pt').is_symlink())
            self.assertEqual((root/'model-overnight-final.pt').read_bytes(),b'selected weights')

    def test_replay_teaches_correct_target_when_rl_batch_is_flat(self):
        from specialist_rl.overnight import install
        config={'replay_weight':.1}
        cls=install(config,'test-policy')
        run=object.__new__(cls)

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__();self.tok_embeddings=torch.nn.Embedding(12,4)
            def clear_fp8_weight_cache(self):pass

        torch.manual_seed(1)
        run.model=Model();run.device=torch.device('cpu');run.trained=list(run.model.parameters())
        run.opt=torch.optim.SGD([{'params':run.trained,'lr':.1,'base_lr':.1}],lr=.1)
        run.a=SimpleNamespace(microbatch=1,pack_length=16,grad_clip=1.,clip_low=.2,clip_high=.28,
                              tis_cap=2.,kl=0.,seed='test')
        run.kl_reference=None;run.state={'step':1,'counts':{}}
        prompt=base64.b64encode(struct.pack('<2H',3,4)).decode()
        run.replay={'math':[{'id':'a','prompt':prompt,'completion':[5,1]}]}
        run._forward_hidden=lambda batch:run.model.tok_embeddings(torch.from_numpy(np.stack([r['inputs'] for r in batch])))
        before=run.model.tok_embeddings.weight.detach().clone()
        first=run.update([],1.)
        self.assertGreater(first['replay_tokens'],0)
        self.assertEqual(first['replay_examples'],2)
        self.assertTrue(np.isfinite(first['grad_norm']))
        self.assertFalse(torch.equal(before,run.model.tok_embeddings.weight))
        second=run.update([],1.)
        self.assertLess(second['replay_ce'],first['replay_ce'])


if __name__=='__main__':unittest.main()
