"""Explicit, qualified performance transitions within one checkpoint lineage.

Data, model, objective allocation, optimizer policy and monitor identities are
immutable. The archived parent contract and pinned qualification receipt make
the source/engine change auditable without cloning multi-gigabyte checkpoints.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from terminus.hashing import file_sha256


ARGUMENTS = frozenset(('hours', 'deadline', 'opd_head', 'rollout_engine', 'flash_prefill', 'pinned_checkpoint_copy',
    'async_checkpoints', 'checkpoint_space_wait_seconds'))
SOURCES = frozenset(('spark_cpt/rollout.py', 'spark_cpt/decode_kernels.py',
    'spark_cpt/rollout_prefill.py', 'spark_cpt/opd_fused_head.py',
    'spark_cpt/opd_fused_head_kernel.py', 'spark_cpt/opd_objective.py',
    'spark_cpt/opd_prepared.py', 'spark_cpt/opd_prepared_main.py',
    'spark_cpt/opd_checkpoint.py', 'spark_cpt/opd_performance_transition.py',
    'spark_cpt/test_opd_speed.py', 'spark_cpt/test_opd_performance_transition.py',
    'spark_cpt/opd_async_checkpoint.py', 'spark_cpt/test_opd_async_checkpoint.py'))


def contract_digest(document):
    payload = {k:v for k,v in document.items() if k != 'contract_sha256'}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def changes(old, new):
    return {k:[old.get(k), new.get(k)] for k in sorted(old.keys() | new.keys())
            if old.get(k) != new.get(k)}


def qualify_transition(old, new, receipt):
    if receipt.get('schema') != 'prepared_opd_performance_transition_v1':
        raise ValueError('unknown performance transition schema')
    if old['contract_sha256'] != contract_digest(old) or new['contract_sha256'] != contract_digest(new):
        raise ValueError('contract content digest differs')
    if receipt['parent_contract_sha256'] != old['contract_sha256']:
        raise ValueError('performance transition has a different parent')
    excluded = {'contract_sha256', 'args', 'source_sha256', 'performance_transition_sha256'}
    if {k:v for k,v in old.items() if k not in excluded} != {k:v for k,v in new.items() if k not in excluded}:
        raise ValueError('performance transition changed data, model, transport or monitor identity')
    delta = changes(old['args'], new['args'])
    if not set(delta) <= ARGUMENTS or delta != receipt['argument_changes']:
        raise ValueError('unreviewed optimizer, allocation or runtime argument change')
    delta = changes(old['source_sha256'], new['source_sha256'])
    if not set(delta) <= SOURCES or delta != receipt['source_changes']:
        raise ValueError('unreviewed source transition')
    qualification = receipt['qualification']
    if file_sha256(qualification['path']) != qualification['sha256']:
        raise ValueError('qualification evidence changed')
    evidence = json.loads(Path(qualification['path']).read_text())
    if (evidence.get('passed') is not True or evidence.get('native_gpu_checks_passed') is not True
            or evidence['source_sha256'] != new['source_sha256']):
        raise ValueError('performance source was not qualified')
    if any(new['args'].get(k) != v for k,v in evidence['selected_profile'].items()):
        raise ValueError('runtime profile differs from native qualification')
    checkpoint = receipt['parent_checkpoint']
    if checkpoint['contract_sha256'] != old['contract_sha256']:
        raise ValueError('checkpoint is outside the parent lineage')
    return receipt


def admit_transition(contract_path, new, receipt_path, receipt_sha256, *, primary, dist):
    if file_sha256(receipt_path) != receipt_sha256:
        raise ValueError('performance transition receipt changed')
    receipt = json.loads(Path(receipt_path).read_text())
    current = json.loads(Path(contract_path).read_text())
    history = Path(contract_path).parent / 'contract-history'
    parent_path = history / (receipt['parent_contract_sha256'] + '.json')
    parent = current if current != new else json.loads(parent_path.read_text())
    qualify_transition(parent, new, receipt)
    if current != new and primary:
        history.mkdir(exist_ok=True)
        if parent_path.exists() and json.loads(parent_path.read_text()) != parent:
            raise ValueError('parent contract history collision')
        if not parent_path.exists():
            with parent_path.open('x') as handle:
                json.dump(parent, handle, indent=2);handle.flush();os.fsync(handle.fileno())
        temporary = Path(contract_path).with_suffix('.transition.tmp')
        with temporary.open('x') as handle:
            json.dump(new, handle, indent=2);handle.flush();os.fsync(handle.fileno())
        os.replace(temporary, contract_path)
        descriptor=os.open(Path(contract_path).parent,os.O_RDONLY)
        try:os.fsync(descriptor)
        finally:os.close(descriptor)
    dist.barrier()
    if json.loads(Path(contract_path).read_text()) != new:
        raise ValueError('performance transition was not durably installed')
    return receipt
