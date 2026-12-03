"""Bounded asynchronous publication using PyTorch's public checkpoint stager.

GPU-to-CPU staging completes before training can mutate any model/moment tensor.
Only disk serialization overlaps the next update. Exactly one snapshot may be
in flight; durable completion and failures are coordinated across both ranks.
"""
from concurrent.futures import ThreadPoolExecutor
import math
import time

from spark_cpt.opd_checkpoint import rank_rng, exact_payload, publish_exact_payload
from specialist_rl.checkpoint_io import CheckpointSpaceError


class AsyncExactCheckpointer:
    def __init__(self, run, *, contract_sha256, lock_path, reserve_bytes, buffer_bytes,
                 log=lambda row:None, space_wait_seconds=0., space_retry_seconds=15.):
        if (not math.isfinite(space_wait_seconds) or space_wait_seconds<0
                or not math.isfinite(space_retry_seconds) or space_retry_seconds<=0):
            raise ValueError('invalid checkpoint space-wait budget')
        self.run,self.log=run,log
        self.space_wait_seconds=space_wait_seconds
        self.space_retry_seconds=space_retry_seconds
        self.contract_sha256=contract_sha256
        self.policy=dict(lock_path=lock_path,reserve_bytes=reserve_bytes,buffer_bytes=buffer_bytes)
        self.pool=ThreadPoolExecutor(max_workers=1) if run.dist.rank==0 else None
        self.future=None
        self.pending_step=None

    def broadcast(self,value):
        box=[value]
        if self.run.dist.on:self.run.dist.dist.broadcast_object_list(box,src=0)
        return box[0]

    def poll(self, *, wait=False):
        verdict=None
        if self.run.dist.rank==0:
            if self.future is None:verdict=dict(ready=False)
            elif not wait and not self.future.done():verdict=dict(ready=False)
            else:
                try:verdict=dict(ready=True,**self.future.result())
                except Exception as error:
                    verdict=dict(ready=True,ok=False,error=type(error).__name__+': '+str(error))
                self.future=None
        verdict=self.broadcast(verdict)
        if not verdict['ready']:return None
        step=self.pending_step;self.pending_step=None
        if not verdict['ok']:
            raise RuntimeError('coordinated asynchronous checkpoint stop: '+verdict['error'])
        self.log(dict(event='checkpoint',step=step,asynchronous=True,
            **{k:v for k,v in verdict.items() if k!='ready'}))
        return verdict

    def submit(self):
        # Drain before staging a new snapshot: never hold two CPU copies or
        # allow two simultaneous writes against the volume reserve.
        self.poll(wait=True)
        start=time.monotonic()
        run=self.run
        rank_states=run.dist.gather_objects(dict(rank=run.dist.rank,rng=rank_rng(run.device)))
        verdict=None
        if run.dist.rank==0:
            try:
                from torch.distributed.checkpoint.staging import BlockingAsyncStager
                payload=exact_payload(run,rank_states,self.contract_sha256)
                staged=BlockingAsyncStager(cache_staged_state_dict=False).stage(payload)
                staging=time.monotonic()-start
                def publish():
                    begin=time.monotonic()
                    deadline=begin+self.space_wait_seconds
                    while True:
                        try:
                            result=publish_exact_payload(run.out,staged,**self.policy)
                            break
                        except CheckpointSpaceError as error:
                            remaining=deadline-time.monotonic()
                            if remaining<=0:raise
                            self.log(dict(event='checkpoint_space_wait',step=staged['run_state']['step'],
                                remaining_seconds=remaining,error=str(error),
                                reserve_and_retention_unchanged=True))
                            time.sleep(min(self.space_retry_seconds,remaining))
                    return dict(**result,staging_seconds=staging,write_seconds=time.monotonic()-begin)
                self.future=self.pool.submit(publish)
                verdict=dict(ok=True,step=run.state['step'],staging_seconds=staging)
            except Exception as error:
                verdict=dict(ok=False,error=type(error).__name__+': '+str(error))
        verdict=self.broadcast(verdict)
        if not verdict['ok']:
            raise RuntimeError('coordinated checkpoint staging stop: '+verdict['error'])
        self.pending_step=verdict['step']
        self.log(dict(event='checkpoint_submitted',**verdict,durable=False))
        return verdict

    def close(self):
        try:self.poll(wait=True)
        finally:
            if self.pool is not None:self.pool.shutdown(wait=True)
