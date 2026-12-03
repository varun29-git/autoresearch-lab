"""Exact optimizer/RNG/cursor checkpoints for the opt-in prepared OPD engine.

Only rank zero writes. All ranks receive the write verdict before proceeding.
Pruning follows an atomic durable save and keeps two resume points. The shared
volume reserve is never reduced to make a checkpoint fit.
"""
from __future__ import annotations

import copy
import contextlib
import os
from pathlib import Path
import random
import shutil

import numpy as np
import torch

from specialist_rl.checkpoint_io import checkpoint_lock, storage_bytes, CheckpointSpaceError
from spark_cpt.train import save as atomic_save
from terminus.hashing import file_sha256


def rank_rng(device):
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                device=torch.cuda.get_rng_state(device) if device.type == 'cuda' else None)


def restore_rng(state, device):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'].cpu())
    if device.type == 'cuda':
        torch.cuda.set_rng_state(state['device'].cpu(), device)


def link_best_checkpoint(source, destination, *, lock_path):
    """Pin an exact checkpoint inode as best, without a second tensor write."""
    source,destination=Path(source),Path(destination)
    with checkpoint_lock(lock_path):
        if source.is_symlink() or not source.is_file() or destination.is_symlink():
            raise ValueError('best checkpoint must be a regular local file')
        if destination.exists() and os.path.samefile(source,destination):return
        temporary=destination.with_suffix('.link.tmp')
        if temporary.exists():temporary.unlink()
        os.link(source,temporary)
        os.replace(temporary,destination)
        descriptor=os.open(destination.parent,os.O_RDONLY)
        try:os.fsync(descriptor)
        finally:os.close(descriptor)


def save_exact(run, *, contract_sha256, lock_path, reserve_bytes, buffer_bytes,
               other_pending_bytes=0, controller_state=None, pinned_copy=False):
    if min(reserve_bytes, buffer_bytes, other_pending_bytes) < 0:
        raise ValueError('negative storage policy')
    rank_states = run.dist.gather_objects(dict(rank=run.dist.rank, rng=rank_rng(run.device)))
    verdict = [None]
    if run.dist.rank == 0:
        try:
            payload = exact_payload(run,rank_states,contract_sha256,controller_state)
            verdict[0] = publish_exact_payload(run.out,payload,lock_path=lock_path,
                reserve_bytes=reserve_bytes,buffer_bytes=buffer_bytes,
                other_pending_bytes=other_pending_bytes,pinned_copy=pinned_copy)
        except Exception as error:
            verdict[0] = dict(ok=False, error=type(error).__name__+': '+str(error))
    if run.dist.on:
        run.dist.dist.broadcast_object_list(verdict, src=0)
    if not verdict[0]['ok']:
        raise RuntimeError('coordinated checkpoint stop: '+verdict[0]['error'])
    return verdict[0]


def exact_payload(run, rank_states, contract_sha256, controller_state=None):
    return dict(schema='prepared_opd_exact_checkpoint_v1',
        model=run.model.state_dict(),optimizer=run.opt.state_dict(),
        run_state=copy.deepcopy(run.state),controller_state=copy.deepcopy(controller_state),
        rank_states=rank_states,world_size=run.dist.world,
        contract_sha256=contract_sha256,support_sha256=run.support.sha256)


def publish_exact_payload(out, payload, *, lock_path, reserve_bytes, buffer_bytes,
                          other_pending_bytes=0, pinned_copy=False, retained_resume_points=2):
    """One writer and atomic durable publication; two resume points by default.

    A separate reviewed phase may explicitly retain one rolling resume while
    pinning its best checkpoint and preserving the parent phase's best inode.
    """
    if min(reserve_bytes,buffer_bytes,other_pending_bytes)<0:
        raise ValueError('negative storage policy')
    if retained_resume_points not in (1,2):
        raise ValueError('one or two rolling resume points required')
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    path=out/f'ckpt-{payload["run_state"]["step"]:08d}.pt'
    with checkpoint_lock(lock_path):
        previous=sorted(out.glob('ckpt-????????.pt'))
        if any(p.is_symlink() for p in previous) or path.is_symlink():
            raise ValueError('unexpected checkpoint symlink')
        if path.exists():
            raise ValueError('checkpoint step already exists; do not overwrite its resume point')
        estimated=int(storage_bytes(payload)*1.02)+64*2**20
        free=shutil.disk_usage(out).free
        required=reserve_bytes+buffer_bytes+other_pending_bytes+estimated
        if free<required:
            raise CheckpointSpaceError(f'{free} bytes free; exact-state save requires {required}')
        if pinned_copy:
            from torch.utils.serialization import config as serialization_config
            copying=serialization_config.patch({'save.use_pinned_memory_for_d2h':True})
        else:copying=contextlib.nullcontext()
        with copying:atomic_save(path,payload)
        for old in sorted(out.glob('ckpt-????????.pt'))[:-retained_resume_points]:old.unlink()
    return dict(ok=True,path=str(path),estimated_bytes=estimated,
        optimizer_precision='unmodified',retained_resume_points=retained_resume_points)


def restore_exact(run, path, *, contract_sha256, performance_transition=None):
    payload = torch.load(path, map_location='cpu', mmap=True, weights_only=False)
    compatible = payload.get('contract_sha256') == contract_sha256
    if not compatible and performance_transition is not None:
        parent = performance_transition['parent_checkpoint']
        compatible = (str(Path(path).resolve()) == str(Path(parent['path']).resolve())
            and payload.get('contract_sha256') == parent['contract_sha256']
            and payload.get('run_state', {}).get('step') == parent['step']
            and file_sha256(path) == parent['sha256'])
    if (payload.get('schema') != 'prepared_opd_exact_checkpoint_v1'
            or not compatible
            or payload['support_sha256'] != run.support.sha256
            or payload['world_size'] != run.dist.world):
        raise ValueError('resume identity differs; declare a reviewed forward-only fork')
    states = payload['rank_states']
    if [s['rank'] for s in states] != list(range(run.dist.world)):
        raise ValueError('rank RNG state is missing or reordered')
    run.model.load_state_dict(payload['model'], strict=True)
    run.opt.load_state_dict(payload['optimizer'])
    run.state = payload['run_state']
    # Restore after model/optimizer allocation, immediately before the next draw.
    restore_rng(states[run.dist.rank]['rng'], run.device)
    return payload.get('controller_state')


def restore_forward_fork(run, path, *, expected_sha256, preserve_state=False):
    """Carry exact weights/moments and exposure ledger into declared new data.

    This is a forward-only data fork, not an exact cursor resume: the new
    catalog starts a new draw order and establishes its own fixed monitor.
    """
    if file_sha256(path) != expected_sha256:raise ValueError('fork checkpoint content changed')
    payload=torch.load(path,map_location='cpu',mmap=True,weights_only=False)
    if (payload.get('schema')!='prepared_opd_exact_checkpoint_v1'
            or payload['support_sha256']!=run.support.sha256 or payload['world_size']!=run.dist.world):
        raise ValueError('incompatible forward fork model support or world')
    if [r['rank'] for r in payload['rank_states']]!=list(range(run.dist.world)):
        raise ValueError('missing fork rank state')
    defaults=copy.deepcopy(run.state)
    run.model.load_state_dict(payload['model'],strict=True)
    run.opt.load_state_dict(payload['optimizer'])
    run.state.update(payload['run_state'])
    for bucket,modes in defaults.get('source_group_targets',{}).items():
        run.state.setdefault('source_group_targets',{}).setdefault(bucket,modes)
    anchor=run.state.get('retention_anchor')
    ancestor=payload
    visited=set()
    while anchor is None:
        baseline=ancestor['run_state'].get('baseline')
        if baseline:anchor=baseline.get('indic_retention')
        parent=ancestor['run_state'].get('forward_fork_parent')
        if not parent or parent['path'] in visited or len(visited)>=8 or not Path(parent['path']).is_file():break
        visited.add(parent['path'])
        if file_sha256(parent['path'])!=parent['sha256']:raise ValueError('retention ancestry hash differs')
        ancestor=torch.load(parent['path'],map_location='cpu',mmap=True,weights_only=False)
        # Earlier data forks can carry a different monitor, but native cell
        # identities/target counts must still agree before sharing its anchor.
        candidate=ancestor['run_state'].get('retention_anchor') or (ancestor['run_state'].get('baseline') or {}).get('indic_retention')
        if candidate and (not anchor or {(r['lang'],r['mode'],r['targets']) for r in candidate.get('cells',[])} ==
                                      {(r['lang'],r['mode'],r['targets']) for r in anchor.get('cells',[])}):anchor=candidate
    if anchor is not None:run.state['retention_anchor']=anchor
    updates=dict(strikes=0,
        forward_fork_parent=dict(path=str(path),sha256=expected_sha256,step=payload['run_state']['step'],
            contract_sha256=payload['contract_sha256'],draw_order_reset=not preserve_state,
            weights_and_moments_preserved=True,exposure_ledger_preserved=True))
    if not preserve_state:updates.update(cursor={},baseline=None,best=None,restores=0)
    run.state.update(updates)
    if not preserve_state:run.state.pop('best_report',None)
    restore_rng(payload['rank_states'][run.dist.rank]['rng'],run.device)
