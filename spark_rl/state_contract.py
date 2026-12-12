"""Pinned lineage and complete rank-local RNG state for exact recovery."""
from __future__ import annotations
import hashlib
import json
import random
import sys
from pathlib import Path
import numpy as np
import torch


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def training_contract(init_dir, train_path, heldout_path):
    root = Path(init_dir)
    files = {name: file_sha256(root / name) for name in (
        'model.safetensors', 'config.json', 'tokenizer.json', 'chat_template.jinja')}
    files.update(train=file_sha256(train_path), heldout=file_sha256(heldout_path))
    source = Path(__file__).parent.parent
    files['implementation'] = {str(p.relative_to(source)): file_sha256(p)
        for folder in ('spark_rl','spark_cpt','terminus','agent_rl')
        for p in sorted((source/folder).rglob('*.py')) if 'tests' not in p.parts and not p.name.startswith('test_')}
    files['runtime']=dict(torch=str(torch.__version__),numpy=np.__version__,python=list(sys.version_info[:2]),
                          hip=torch.version.hip,cuda=torch.version.cuda)
    encoded = json.dumps(files, sort_keys=True, separators=(',', ':')).encode()
    return {'schema': 'spark_training_contract_v2', 'sha256': hashlib.sha256(encoded).hexdigest(), 'files': files}


def assert_resume_contract(payload, contract):
    if contract is None or payload.get('contract') != contract:
        raise ValueError('checkpoint/data/model/code contract mismatch; use an explicit weights-only warm start in a new output directory')


def bind_recipe(contract, recipe, weights_path=None):
    """Pin the complete effective recipe and any weights-only warm start."""
    result=dict(contract,recipe=recipe,warm_start_sha256=file_sha256(weights_path) if weights_path else None)
    result['sha256']=hashlib.sha256(json.dumps({k:v for k,v in result.items() if k!='sha256'},
        sort_keys=True,separators=(',',':'),default=str).encode()).hexdigest()
    return result


def capture_rng():
    return {'python': random.getstate(), 'numpy': np.random.get_state(), 'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state() if torch.cuda.is_available() else None}


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'].cpu())
    if state['cuda'] is not None:
        torch.cuda.set_rng_state(state['cuda'].cpu())


def restore_training_state(model, optimizer, payload, *, rank, world, contract):
    assert_resume_contract(payload, contract)
    if payload.get('world_size') != world or len(payload.get('rng_by_rank', [])) != world:
        raise ValueError('checkpoint rank/RNG contract mismatch')
    model.load_state_dict(payload['model'], strict=True)
    from spark_rl.checkpoint import restore_optimizer_state
    restore_optimizer_state(optimizer, payload['optimizer'],preserve_dtypes=True)
    restore_rng(payload['rng_by_rank'][rank])
    if hasattr(model, 'clear_fp8_weight_cache'):
        model.clear_fp8_weight_cache()
