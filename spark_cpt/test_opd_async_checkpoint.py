import copy
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from spark_cpt.opd_async_checkpoint import AsyncExactCheckpointer
from spark_cpt.opd_checkpoint import publish_exact_payload, restore_exact


def run_fixture(root):
    model=torch.nn.Linear(4,3)
    opt=torch.optim.AdamW(model.parameters(),lr=2e-6)
    model(torch.ones(1,4)).sum().backward();opt.step()
    return SimpleNamespace(model=model,opt=opt,out=root,device=torch.device('cpu'),
        state=dict(step=1,cursor={'math/high':7},seen={'a','b'},lr_scale=.25),
        support=SimpleNamespace(sha256='c'*64),
        dist=SimpleNamespace(on=False,rank=0,world=1,gather_objects=lambda value:[value]))


class AsyncPublication(unittest.TestCase):
    def test_transient_space_pressure_retries_the_same_snapshot_without_pruning(self):
        from specialist_rl.checkpoint_io import CheckpointSpaceError
        with tempfile.TemporaryDirectory() as tmp:
            run=run_fixture(Path(tmp));events=[];writer=self.writer(run,events)
            writer.space_wait_seconds=1.;writer.space_retry_seconds=.01
            expected=copy.deepcopy(run.model.state_dict());calls=[]
            def transient(out,payload,**policy):
                calls.append(payload)
                if len(calls)==1:raise CheckpointSpaceError('transient competing writer')
                self.assertIs(calls[0],payload)
                return publish_exact_payload(out,payload,**policy)
            try:
                with patch('spark_cpt.opd_async_checkpoint.publish_exact_payload',transient):
                    writer.submit()
                    with torch.no_grad():
                        for p in run.model.parameters():p.add_(100)
                    writer.poll(wait=True)
                saved=torch.load(run.out/'ckpt-00000001.pt',weights_only=False)
                for name,value in expected.items():self.assertTrue(torch.equal(value,saved['model'][name]))
                self.assertTrue(any(e['event']=='checkpoint_space_wait' for e in events))
                self.assertEqual(len(calls),2)
            finally:writer.close()

    def test_other_io_errors_are_not_retried_as_free_space_problems(self):
        with tempfile.TemporaryDirectory() as tmp:
            run=run_fixture(Path(tmp));writer=self.writer(run,[]);writer.space_wait_seconds=1.
            try:
                with patch('spark_cpt.opd_async_checkpoint.publish_exact_payload',side_effect=OSError('device error')) as publish:
                    writer.submit()
                    with self.assertRaisesRegex(RuntimeError,'device error'):writer.poll(wait=True)
                    self.assertEqual(publish.call_count,1)
            finally:writer.close()

    def writer(self,run,events):
        return AsyncExactCheckpointer(run,contract_sha256='a'*64,
            lock_path=run.out/'.checkpoint.lock',reserve_bytes=0,buffer_bytes=0,log=events.append)

    def test_snapshot_cannot_change_while_publication_overlaps_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            run=run_fixture(Path(tmp));events=[];writer=self.writer(run,events)
            expected_model=copy.deepcopy(run.model.state_dict())
            expected_opt=copy.deepcopy(run.opt.state_dict());expected_state=copy.deepcopy(run.state)
            entered,release=threading.Event(),threading.Event()
            def blocked(*args,**kwargs):
                entered.set()
                if not release.wait(5):raise RuntimeError('test publication timeout')
                return publish_exact_payload(*args,**kwargs)
            try:
                with patch('spark_cpt.opd_async_checkpoint.publish_exact_payload',blocked):
                    writer.submit();self.assertTrue(entered.wait(2))
                    self.assertIsNone(writer.poll(wait=False))
                    self.assertFalse((run.out/'ckpt-00000001.pt').exists())
                    with torch.no_grad():
                        for p in run.model.parameters():p.add_(1)
                        for state in run.opt.state.values():
                            for value in state.values():
                                if isinstance(value,torch.Tensor):value.add_(1)
                    run.state['cursor']['math/high']+=10;run.state['seen'].add('later')
                    release.set();writer.poll(wait=True)
                checkpoint=run.out/'ckpt-00000001.pt'
                payload=torch.load(checkpoint,map_location='cpu',weights_only=False)
                self.assertEqual(payload['run_state'],expected_state)
                for k,v in expected_model.items():self.assertTrue(torch.equal(v,payload['model'][k]))
                for k,state in expected_opt['state'].items():
                    for name,value in state.items():self.assertTrue(torch.equal(value,payload['optimizer']['state'][k][name]))
                torch.set_rng_state(payload['rank_states'][0]['rng']['torch']);expected_random=torch.rand(4)
                restore_exact(run,checkpoint,contract_sha256='a'*64)
                self.assertTrue(torch.equal(torch.rand(4),expected_random))
                self.assertEqual(events[0]['event'],'checkpoint_submitted')
                self.assertFalse(events[0]['durable'])
                self.assertEqual(events[1]['event'],'checkpoint')
            finally:release.set();writer.close()

    def test_rolling_two_and_pinned_best_follow_durable_publication(self):
        with tempfile.TemporaryDirectory() as tmp:
            run=run_fixture(Path(tmp));writer=self.writer(run,[])
            try:
                writer.submit();writer.poll(wait=True)
                (run.out/'best-training-state.pt').hardlink_to(run.out/'ckpt-00000001.pt')
                for step in (2,3):
                    run.state['step']=step;writer.submit();writer.poll(wait=True)
                self.assertEqual([p.name for p in sorted(run.out.glob('ckpt-*.pt'))],
                    ['ckpt-00000002.pt','ckpt-00000003.pt'])
                self.assertEqual(torch.load(run.out/'best-training-state.pt',weights_only=False)['run_state']['step'],1)
            finally:writer.close()

    def test_storage_failure_is_coordinated_and_preserves_durable_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            run=run_fixture(Path(tmp));writer=self.writer(run,[])
            try:
                writer.submit();writer.poll(wait=True)
                checkpoint=run.out/'ckpt-00000001.pt';before=checkpoint.read_bytes()
                run.state['step']=2
                with patch('spark_cpt.opd_checkpoint.shutil.disk_usage',return_value=SimpleNamespace(free=0)):
                    writer.submit()
                    with self.assertRaisesRegex(RuntimeError,'coordinated asynchronous checkpoint stop'):
                        writer.poll(wait=True)
                self.assertEqual(checkpoint.read_bytes(),before)
                self.assertFalse((run.out/'ckpt-00000002.pt').exists())
            finally:writer.close()


def distributed_qualification(backend):
    """Small real two-rank staging, restore and failure-broadcast qualification."""
    import os,json
    import torch.distributed as distributed
    rank=int(os.environ['LOCAL_RANK'])
    device=torch.device('cuda',rank) if backend=='nccl' else torch.device('cpu')
    if device.type=='cuda':torch.cuda.set_device(device)
    distributed.init_process_group(backend)
    world=distributed.get_world_size()
    assert world==2
    temporary=tempfile.TemporaryDirectory(prefix='opd-synthetic-async-checkpoint-') if rank==0 else None
    root=[temporary.name if temporary is not None else None]
    distributed.broadcast_object_list(root,src=0)
    torch.manual_seed(73)
    model=torch.nn.Linear(128,96,device=device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=2e-6)
    model(torch.ones(4,128,device=device)).sum().backward();optimizer.step()
    expected={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    expected_opt={k:{name:value.detach().cpu().clone() for name,value in state.items()}
                  for k,state in optimizer.state_dict()['state'].items()}
    def gather(value):
        values=[None]*world;distributed.all_gather_object(values,value);return values
    run=SimpleNamespace(model=model,opt=optimizer,device=device,out=Path(root[0]),
        state=dict(step=1,cursor={'agent/high':19}),support=SimpleNamespace(sha256='c'*64),
        dist=SimpleNamespace(on=True,rank=rank,world=world,dist=distributed,gather_objects=gather))
    writer=AsyncExactCheckpointer(run,contract_sha256='a'*64,
        lock_path=run.out/'.checkpoint.lock',reserve_bytes=0,buffer_bytes=0)
    try:
        torch.manual_seed(100+rank)
        # Exercise the actual background retry with both ranks participating.
        from specialist_rl.checkpoint_io import CheckpointSpaceError
        attempts=[]
        def transient(out,payload,**policy):
            attempts.append(payload)
            if len(attempts)==1:raise CheckpointSpaceError('synthetic transient pressure')
            assert attempts[0] is payload
            return publish_exact_payload(out,payload,**policy)
        writer.space_wait_seconds=2.;writer.space_retry_seconds=.01
        publication_patch=patch('spark_cpt.opd_async_checkpoint.publish_exact_payload',transient)
        publication_patch.start()
        writer.submit()
        wanted_cpu=torch.rand(4)
        wanted_device=torch.rand(4,device=device)
        with torch.no_grad():
            for p in model.parameters():p.add_(1)
        run.state['cursor']['agent/high']=999
        writer.poll(wait=True)
        publication_patch.stop()
        if rank==0:assert len(attempts)==2
        writer.space_wait_seconds=0.
        restore_exact(run,run.out/'ckpt-00000001.pt',contract_sha256='a'*64)
        assert torch.equal(torch.rand(4),wanted_cpu)
        assert torch.equal(torch.rand(4,device=device),wanted_device)
        assert run.state['cursor']['agent/high']==19
        for k,v in model.state_dict().items():assert torch.equal(v.cpu(),expected[k])
        for k,state in optimizer.state_dict()['state'].items():
            for name,value in state.items():assert torch.equal(value.cpu(),expected_opt[k][name])
        run.state['step']=2
        with patch('spark_cpt.opd_checkpoint.shutil.disk_usage',return_value=SimpleNamespace(free=0)):
            writer.submit()
            try:writer.poll(wait=True)
            except RuntimeError as error:assert 'coordinated asynchronous checkpoint stop' in str(error)
            else:raise AssertionError('storage failure was not broadcast')
        if rank==0:print(json.dumps(dict(passed=True,world=world,backend=backend,
            model_optimizer_rng_cursor_preserved=True,transient_space_retry_passed=True,
            storage_failure_coordinated=True)),flush=True)
    finally:
        writer.close();distributed.barrier()
        if temporary is not None:temporary.cleanup()
        distributed.destroy_process_group()


if __name__=='__main__':
    import sys
    if '--distributed' in sys.argv:
        distributed_qualification('nccl' if '--gpu' in sys.argv else 'gloo')
    else:unittest.main()
