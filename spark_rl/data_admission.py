"""Family-disjoint post-training splits and fail-closed data admission."""
from __future__ import annotations
from collections import Counter, defaultdict
import hashlib
import json
import re
import unicodedata
from pathlib import Path

INDIC_LANGS = ('hi', 'bn', 'ta', 'te', 'kn', 'mr', 'gu')


def prompt_fingerprint(row):
    payload = {'messages':row['messages'],'tools':row.get('tools')} if row.get('messages') else {
        'user': row.get('user'), 'scenario': row.get('scenario'), 'env_kind': row.get('env_kind'),
        'prompt_ids':row.get('prompt_ids'),'tools':row.get('tools')}
    text = unicodedata.normalize('NFKC', json.dumps(payload, sort_keys=True, ensure_ascii=False))
    return hashlib.sha256(re.sub(r'\s+', ' ', text).strip().casefold().encode()).hexdigest()


def family_split(rows, *, heldout_ratio=.05, heldout_cap=300, family_budget=None):
    """Union both declared families and duplicate prompts before choosing a split."""
    parents = {}
    def find(x):
        parents.setdefault(x, x)
        if parents[x] != x:
            parents[x] = find(parents[x])
        return parents[x]
    first = {}
    for row in rows:
        family = str(row.get('family') or row['id'])
        prompt = prompt_fingerprint(row)
        if prompt in first:
            parents[find(family)] = find(first[prompt])
        first[prompt] = family
        find(family)
    groups = defaultdict(list)
    for row in rows:
        groups[find(str(row.get('family') or row['id']))].append(row)
    keys = sorted(groups, key=lambda k: hashlib.sha256(k.encode()).digest())
    if family_budget is not None:
        keys = keys[:family_budget]
    n = min(heldout_cap, max(1, int(len(keys) * heldout_ratio))) if len(keys) > 1 else 0
    heldout_keys = set(keys[:n])
    return ([r for k in keys if k not in heldout_keys for r in groups[k]],
            [r for k in keys if k in heldout_keys for r in groups[k]])


def audit_domain(train, heldout, domain, *, min_train=1000, min_heldout=100):
    failures = []
    ids = [str(r['id']) for r in train + heldout]
    if len(ids) != len(set(ids)):
        failures.append('duplicate_record_ids')
    if len(train) < min_train:
        failures.append('insufficient_training_rows')
    if len({prompt_fingerprint(r) for r in train}) < min_train:
        failures.append('insufficient_unique_training_prompts')
    if len({r.get('family') or r['id'] for r in train}) < min_train:
        failures.append('insufficient_unique_training_families')
    if len(heldout) < min_heldout:
        failures.append('insufficient_heldout_rows')
    if len({r.get('family') or r['id'] for r in heldout}) < min_heldout:
        failures.append('insufficient_unique_heldout_families')
    for key, fingerprint in [('prompt', prompt_fingerprint), ('family', lambda r: str(r.get('family') or r['id']))]:
        if {fingerprint(r) for r in train} & {fingerprint(r) for r in heldout}:
            failures.append(f'{key}_overlap')
    if domain == 'indic_if':
        for split, rows in [('train', train), ('heldout', heldout)]:
            langs = Counter(r.get('target') or r.get('lang') for r in rows)
            for lang in INDIC_LANGS:
                if langs[lang] < (100 if split == 'train' else 20):
                    failures.append(f'missing_native_{split}_{lang}')
    if domain == 'agentic_harness':
        for split, rows in [('train', train), ('heldout', heldout)]:
            repos = {r.get('family', r['id']) for r in rows if r.get('env_kind') == 'workspace_repo'}
            if len(repos) < (20 if split == 'train' else 5):
                failures.append(f'insufficient_repo_{split}_families')
    return {'admitted': not failures, 'domain': domain, 'failures': failures,
            'train': len(train), 'heldout': len(heldout),
            'unique_train_prompts': len({prompt_fingerprint(r) for r in train})}


def assert_training_data(train, heldout, domain):
    report = audit_domain(train, heldout, domain)
    if not report['admitted']:
        raise ValueError('dataset admission failed: ' + ', '.join(report['failures']))
    return report


def assert_dataset_receipt(train_path,heldout_path,domain,*,purpose='learning'):
    from spark_rl.state_contract import file_sha256
    root=Path(train_path).resolve().parent.parent
    manifest=root/'MANIFEST.json'
    if not manifest.is_file():raise ValueError('versioned dataset receipt missing')
    receipt=json.loads(manifest.read_text())
    if receipt.get('schema')!='spark_rl_dataset_v2' or not receipt.get('decontamination_ready'):
        raise ValueError('dataset requires a fresh split and benchmark exclusion receipt')
    if receipt.get('domains',{}).get(domain,{}).get('admitted') is not True:
        raise ValueError('domain data was not admitted')
    if receipt.get('roles',{}).get(domain)=='retention_only' and purpose!='retention':
        raise ValueError('parent-retention data is not admitted for learning a new specialist')
    for path in (train_path,heldout_path):
        relative=str(Path(path).resolve().relative_to(root))
        if receipt.get('files',{}).get(relative)!=file_sha256(path):
            raise ValueError('dataset bytes differ from the admitted receipt')
    return file_sha256(manifest)
