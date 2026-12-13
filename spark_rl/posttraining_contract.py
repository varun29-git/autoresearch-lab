"""Opt-in contracts for the existing packed Spark SFT trainer.

No architecture, optimizer, packing, or gradient-reduction implementation is
replaced. Full model/optimizer state and rank-local RNG are saved unchanged.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import random
import time


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8<<20),b''):h.update(block)
    return h.hexdigest()


def require_mi300x(torch, index, world):
    if world != 2 or not torch.version.hip:
        raise ValueError('posttraining requires exactly two approved ROCm MI300X devices')
    props=torch.cuda.get_device_properties(index)
    label=(torch.cuda.get_device_name(index)+' '+str(getattr(props,'gcnArchName',''))).lower()
    if 'h100' in label or not ('mi300x' in label or 'gfx942' in label):
        raise ValueError('H100 and unqualified devices are prohibited')


def seed_rank(seed,rank):
    import numpy as np
    import torch
    value=int(hashlib.sha256(f'{seed}/{rank}'.encode()).hexdigest()[:8],16)
    random.seed(value);np.random.seed(value);torch.manual_seed(value);torch.cuda.manual_seed(value)


def admit_runtime(receipt_path,receipts,deadline):
    if not receipt_path or not math.isfinite(deadline) or deadline <= time.time():
        raise ValueError('pinned runtime and a future finite deadline are required')
    if int(os.environ.get('CI1_CHECKPOINT_RESERVE_BYTES','0')) < 440*2**30:
        raise ValueError('posttraining requires at least 440 GiB checkpoint reserve')
    path=Path(receipt_path);r=json.loads(path.read_text())
    if r.get('schema')!='spark_code_posttraining_runtime_v1' or r.get('admitted') is not True:
        raise ValueError('posttraining runtime was not admitted')
    if not r.get('files') or not isinstance(r.get('source_root'),str):
        raise ValueError('complete runtime source hashes required')
    root=Path(r['source_root']).resolve()
    for relative,digest in r['files'].items():
        source=(root/relative).resolve()
        if not source.is_relative_to(root) or sha256(source)!=digest:
            raise ValueError('runtime source changed: '+relative)
    source_files={str(p.relative_to(root)) for p in root.rglob('*.py')}
    if source_files-set(r['files']):raise ValueError('runtime receipt omits Python source files')
    proof=Path(r['data_admission']['path'])
    if sha256(proof)!=r['data_admission']['sha256']:
        raise ValueError('data admission changed')
    data=json.loads(proof.read_text())
    if data.get('admitted') is not True:raise ValueError('training data not admitted')
    current={p.name:sha256(p) for p in Path(receipts).glob('*.json')}
    if not current or current!=data.get('packed_receipts'):
        raise ValueError('packed receipts differ from admitted data')
    # The wall-clock deadline is an operational control, not run semantics.  It is
    # validated here but deliberately kept out of the returned contract: the
    # contract feeds the run identity, and a deadline extension must not make an
    # otherwise identical checkpoint unresumable.
    return dict(runtime_sha256=sha256(path),data_admission_sha256=sha256(proof),
                deadline_checked=True,rank_rng=True,optimizer_precision='unmodified')


def restore_rank_rng(payload,*,rank,world,device):
    if payload.get('checkpoint_format')!='spark_cpt_exact_posttraining_v1' or payload.get('world_size')!=world:
        raise ValueError('exact posttraining checkpoint/world identity required')
    states=payload.get('rng_by_rank')
    if not isinstance(states,list) or len(states)!=world or [x['rank'] for x in states]!=list(range(world)):
        raise ValueError('rank-local RNG states missing or reordered')
    from spark_cpt.opd_checkpoint import restore_rng
    restore_rng(states[rank]['rng'],device)


def save_checkpoint(*,out,model,optimizer,state,contract,identity,rank,world,distributed,device,log):
    from spark_cpt.opd_checkpoint import rank_rng
    from spark_rl.checkpoint import atomic_save
    mine=dict(rank=rank,rng=rank_rng(device));states=[None]*world
    if distributed is not None:distributed.all_gather_object(states,mine)
    else:states=[mine]
    verdict=[None]
    if rank==0:
        try:
            started=time.monotonic();path=Path(out)/f"ckpt-{state['update']:07d}.pt"
            atomic_save(path,dict(model=model.state_dict(),optimizer=optimizer.state_dict(),
                state=dict(state),contract=contract,identity=identity,
                checkpoint_format='spark_cpt_exact_posttraining_v1',world_size=world,rng_by_rank=states))
            for old in sorted(Path(out).glob('ckpt-*.pt'))[:-2]:old.unlink()
            log(dict(event='checkpoint',file=path.name,update=state['update'],
                     seconds=round(time.monotonic()-started,2),optimizer_precision='unmodified'))
        except Exception as error:verdict[0]=type(error).__name__+': '+str(error)
    if distributed is not None:distributed.broadcast_object_list(verdict,src=0)
    if verdict[0] is not None:raise RuntimeError('coordinated posttraining checkpoint failure: '+verdict[0])
