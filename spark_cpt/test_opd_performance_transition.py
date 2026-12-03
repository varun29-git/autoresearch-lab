import copy
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
import torch

from spark_cpt.opd_performance_transition import contract_digest, qualify_transition, changes
from terminus.hashing import file_sha256


class Transition(unittest.TestCase):
    def fixture(self, root):
        old = dict(args=dict(lr=2e-6, deadline=10., hours=22., response_caps={'off':8192}),
            source_sha256={'spark_cpt/rollout.py':'a'*64}, recipe={'fp8':True},
            train_sha256='b'*64, validation_manifest_sha256='c'*64)
        old['contract_sha256']=contract_digest(old)
        new=copy.deepcopy(old)
        new['args'].update(hours=72., deadline=100., opd_head='fused')
        new['source_sha256']['spark_cpt/rollout.py']='d'*64
        new['performance_transition_sha256']='e'*64
        new['contract_sha256']=contract_digest(new)
        evidence=root/'qualification.json'
        evidence.write_text(json.dumps(dict(passed=True,native_gpu_checks_passed=True,
            source_sha256=new['source_sha256'],selected_profile={'opd_head':'fused'})))
        receipt=dict(schema='prepared_opd_performance_transition_v1',parent_contract_sha256=old['contract_sha256'],
            argument_changes=changes(old['args'],new['args']),
            source_changes=changes(old['source_sha256'],new['source_sha256']),
            qualification=dict(path=str(evidence),sha256=file_sha256(evidence)),
            parent_checkpoint=dict(contract_sha256=old['contract_sha256']))
        return old,new,receipt

    def test_reviewed_engine_change_preserves_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            old,new,receipt=self.fixture(Path(tmp))
            self.assertIs(qualify_transition(old,new,receipt),receipt)

    def test_data_validation_optimizer_and_unreviewed_source_fail_closed(self):
        for key in ('data','validation','optimizer','source'):
            with self.subTest(key=key),tempfile.TemporaryDirectory() as tmp:
                old,new,receipt=self.fixture(Path(tmp))
                if key=='data':new['train_sha256']='changed'
                elif key=='validation':new['validation_manifest_sha256']='changed'
                elif key=='optimizer':
                    new['args']['lr']=1.;receipt['argument_changes']=changes(old['args'],new['args'])
                else:
                    new['source_sha256']['spark_cpt/train.py']='changed'
                    receipt['source_changes']=changes(old['source_sha256'],new['source_sha256'])
                new['contract_sha256']=contract_digest(new)
                with self.assertRaises(ValueError):qualify_transition(old,new,receipt)

    def test_changed_or_failed_evidence_cannot_be_admitted(self):
        with tempfile.TemporaryDirectory() as tmp:
            old,new,receipt=self.fixture(Path(tmp))
            path=Path(receipt['qualification']['path'])
            path.write_text(json.dumps(dict(passed=False,source_sha256=new['source_sha256'])))
            with self.assertRaises(ValueError):qualify_transition(old,new,receipt)
            receipt['qualification']['sha256']=file_sha256(path)
            with self.assertRaises(ValueError):qualify_transition(old,new,receipt)

    def test_parent_weights_moments_rng_and_draw_cursor_survive_transition(self):
        from spark_cpt.opd_checkpoint import restore_exact, rank_rng
        with tempfile.TemporaryDirectory() as tmp:
            model=torch.nn.Linear(3,2);opt=torch.optim.AdamW(model.parameters(),lr=2e-6)
            model(torch.ones(1,3)).sum().backward();opt.step()
            state=dict(step=19,cursor={'math/high':13},baseline={'code':.25},lr_scale=.25)
            path=Path(tmp)/'ckpt-00000019.pt';device=torch.device('cpu')
            rng=rank_rng(device)
            torch.save(dict(schema='prepared_opd_exact_checkpoint_v1',model=model.state_dict(),
                optimizer=opt.state_dict(),run_state=state,rank_states=[dict(rank=0,rng=rng)],
                world_size=1,contract_sha256='a'*64,support_sha256='c'*64),path)
            expected=torch.rand(7)
            target=torch.nn.Linear(3,2);target_opt=torch.optim.AdamW(target.parameters(),lr=1.)
            run=SimpleNamespace(model=target,opt=target_opt,device=device,state={},
                support=SimpleNamespace(sha256='c'*64),dist=SimpleNamespace(world=1,rank=0))
            receipt=dict(parent_checkpoint=dict(path=str(path),step=19,sha256=file_sha256(path),
                contract_sha256='a'*64))
            restore_exact(run,path,contract_sha256='b'*64,performance_transition=receipt)
            self.assertEqual(run.state,state)
            self.assertTrue(torch.equal(torch.rand(7),expected))
            for actual,wanted in zip(target.parameters(),model.parameters()):
                self.assertTrue(torch.equal(actual,wanted))
            self.assertEqual(target_opt.param_groups[0]['lr'],opt.param_groups[0]['lr'])
            for key,value in opt.state_dict()['state'].items():
                for field,tensor in value.items():
                    self.assertTrue(torch.equal(target_opt.state_dict()['state'][key][field],tensor))
            receipt['parent_checkpoint']['sha256']='d'*64
            with self.assertRaises(ValueError):
                restore_exact(run,path,contract_sha256='b'*64,performance_transition=receipt)


if __name__=='__main__':unittest.main()
