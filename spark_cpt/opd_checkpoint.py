"""Exact optimizer/RNG/cursor checkpoints for the opt-in prepared OPD engine.

Only rank zero writes. All ranks receive the write verdict before proceeding.
Pruning follows an atomic durable save and keeps two resume points. The shared
volume reserve is never reduced to make a checkpoint fit.
"""
from __future__ import annotations

import copy
import random
import shutil

import numpy as np
import torch

from specialist_rl.checkpoint_io import checkpoint_lock, storage_bytes, CheckpointSpaceError
from spark_cpt.train import save as atomic_save


def rank_rng(device):
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                device=torch.cuda.get_rng_state(device) if device.type == 'cuda' else None)


def restore_rng(state, device):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'].cpu())
    if device.type == 'cuda':
        torch.cuda.set_rng_state(state['device'].cpu(), device)


def save_exact(run, *, contract_sha256, lock_path, reserve_bytes, buffer_bytes,
               other_pending_bytes=0, controller_state=None):
    if min(reserve_bytes, buffer_bytes, other_pending_bytes) < 0:
        raise ValueError('negative storage policy')
    rank_states = run.dist.gather_objects(dict(rank=run.dist.rank, rng=rank_rng(run.device)))
    verdict = [None]
    if run.dist.rank == 0:
        path = run.out/f'ckpt-{run.state["step"]:08d}.pt'
        try:
            run.out.mkdir(parents=True, exist_ok=True)
            with checkpoint_lock(lock_path):
                previous = sorted(run.out.glob('ckpt-????????.pt'))
                if any(p.is_symlink() for p in previous) or path.is_symlink():
                    raise ValueError('unexpected checkpoint symlink')
                if path.exists():
                    raise ValueError('checkpoint step already exists; do not overwrite its resume point')
                payload = dict(schema='prepared_opd_exact_checkpoint_v1',
                    model=run.model.state_dict(), optimizer=run.opt.state_dict(),
                    run_state=copy.deepcopy(run.state), controller_state=controller_state,
                    rank_states=rank_states, world_size=run.dist.world,
                    contract_sha256=contract_sha256, support_sha256=run.support.sha256)
                estimated = int(storage_bytes(payload)*1.02) + 64*2**20
                free = shutil.disk_usage(run.out).free
                required = reserve_bytes+buffer_bytes+other_pending_bytes+estimated
                if free < required:
                    raise CheckpointSpaceError(f'{free} bytes free; exact-state save requires {required}')
                atomic_save(path, payload)
                for old in sorted(run.out.glob('ckpt-????????.pt'))[:-2]:
                    old.unlink()
                verdict[0] = dict(ok=True, path=str(path), estimated_bytes=estimated,
                                  optimizer_precision='unmodified', retained_resume_points=2)
        except Exception as error:
            verdict[0] = dict(ok=False, error=type(error).__name__+': '+str(error))
    if run.dist.on:
        run.dist.dist.broadcast_object_list(verdict, src=0)
    if not verdict[0]['ok']:
        raise RuntimeError('coordinated checkpoint stop: '+verdict[0]['error'])
    return verdict[0]


def restore_exact(run, path, *, contract_sha256):
    payload = torch.load(path, map_location='cpu', mmap=True, weights_only=False)
    if (payload.get('schema') != 'prepared_opd_exact_checkpoint_v1'
            or payload['contract_sha256'] != contract_sha256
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
