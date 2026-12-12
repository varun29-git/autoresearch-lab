"""Teacher-qualified OPD pack: per-mode caps the teacher can finish within.

``measure`` samples the teacher once per selected OPD prompt (one shard per GPU,
resumable, time-boxed). ``repack`` writes a new admitted pack that keeps only
OPD rows whose teacher sample was verifier-correct, ended and did not loop.
Qualification is bound to teacher weights, prompt, verifier and token budget.
Replay and agent-episode
rows pass through unchanged; final-test rows are re-capped but never filtered.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from collections import Counter, defaultdict
from pathlib import Path
from spark_cpt.teacher_reliability import teacher_fingerprint, qualification_key, verify_teacher, admitted_teacher_sample

# Most teacher failures at 16K-sequence caps ran out of room rather than looped.
CAPS = {
    'math': {'off': 4096, 'low': 8192, 'high': 16384},
    'science': {'off': 4096, 'low': 8192, 'high': 16384},
    'code': {'off': 8192, 'low': 16384, 'high': 24576},
    'agentic_customer_service': {'off': 4096, 'low': 12288, 'high': 16384},
}
MONITOR_POOLS = ('math', 'code', 'science')


def order_key(row_id):
    return hashlib.sha256(row_id.encode()).digest()


def lines(path):
    with Path(path).open(encoding='utf-8') as stream:
        yield from stream


def monitor_qualified(row):
    pool = row['budget_bucket']
    return (pool == 'science' or row.get('rlvr_gold_qualified') is True
            or (pool == 'code' and row.get('reference_passed_all_cases') is True))


def candidates(pack, per_cell, monitor_per_cell, targets=None):
    """Hash-ordered OPD rows: ``per_cell`` train and ``monitor_per_cell`` monitor rows per bucket and mode.

    ``targets`` ({'bucket/mode': n}), when given, replaces ``per_cell`` for train
    rows; unlisted train cells get none."""
    cells = defaultdict(list)
    for split, limit in (('train', per_cell), ('monitor', monitor_per_cell)):
        for line in lines(Path(pack, split + '.jsonl')):
            row = json.loads(line)
            if row['objective'] != 'opd' or row['budget_bucket'] not in CAPS:
                continue
            if split == 'monitor' and (row['budget_bucket'] not in MONITOR_POOLS or not monitor_qualified(row)):
                continue
            cells[split, row['budget_bucket'], row['mode']].append(row)
    chosen = []
    for (split, bucket, mode), rows in sorted(cells.items()):
        limit = monitor_per_cell if split == 'monitor' else (
            per_cell if targets is None else targets.get(f'{bucket}/{mode}', 0))
        chosen += [dict(r, split=split) for r in sorted(rows, key=lambda r: order_key(r['id']))[:limit]]
    return chosen


def new_cap(row, prompt_tokens, pack_length):
    return min(CAPS[row['budget_bucket']][row['mode']], pack_length + 1 - prompt_tokens)


def measure(a):
    import torch
    from types import SimpleNamespace
    from spark_cpt.opd_prepared import PreparedOPDRun
    from spark_cpt.rl_rewards import looped
    from spark_cpt.rollout import Sampler, rollout_attention
    from spark_cpt.train import build_model
    from tokenizers import Tokenizer

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    path = out / f'teacher-{a.shard:02d}.jsonl'
    teacher_sha=teacher_fingerprint(a.teacher)
    # A verdict stands unless the row hit a smaller cap than it now gets.
    done = {}
    if path.exists():
        for line in lines(path):
            v = json.loads(line)
            done[v['split'], v['id']] = v
    rows = []
    for i, r in enumerate(candidates(a.pack, a.per_cell, a.monitor_per_cell, a.targets)):
        if i % a.shards != a.shard:
            continue
        r['_prompt'] = list(PreparedOPDRun._prompt(r))
        r['_cap'] = new_cap(r, len(r['_prompt']), a.pack_length)
        old = done.get((r['split'], r['id']))
        if old is None or old.get('qualification_key') != qualification_key(r,teacher_sha,cap=r['_cap']):
            rows.append(r)
    # Monitor rows first so the selection set is complete even if time runs out;
    # then cells round-robin so every bucket/mode gets rows early.
    rank = defaultdict(int)
    for r in rows:
        key = (r['split'], r['budget_bucket'], r['mode']); r['_rank'] = rank[key]; rank[key] += 1
    rows.sort(key=lambda r: (r['split'] != 'monitor', r['_rank'] // a.wave, r['mode'], r['_cap'], len(r['_prompt'])))
    client=None
    if getattr(a,'sandbox_endpoint',None):
        from agent_rl.sandbox_client import SandboxClient
        client=SandboxClient(a.sandbox_endpoint,Path(a.sandbox_token_file).read_text().strip(),cafile=a.sandbox_ca)
    if any(r['budget_bucket']=='code' for r in rows) and client is None:
        raise ValueError('code qualification requires the approved external sandbox connection')
    tok = Tokenizer.from_file(a.tokenizer)
    torch.cuda.set_device(0)
    model, _ = build_model(SimpleNamespace(portable=False), a.pack_length + 8, path=a.teacher)
    model.eval()
    sampler = Sampler(model, eos_ids=(1,), pad_id=2)
    deadline = time.time() + a.hours * 3600
    with path.open('a') as handle:
        while rows and time.time() < deadline:
            head = rows[0]
            # The fast sampler allocates prompt+cap rounded up to 4,096, at least 16,384, per row.
            span = max(16384, -(-(max(len(r['_prompt']) for r in rows[:a.wave]) + head['_cap']) // 4096) * 4096)
            wave = [r for r in rows if r['mode'] == head['mode'] and r['_cap'] == head['_cap']][:max(1, min(a.wave, a.row_tokens // span))]
            ids = {id(r) for r in wave}
            rows = [r for r in rows if id(r) not in ids]
            started = time.time()
            with torch.no_grad(), rollout_attention():
                generated = sampler.generate([r['_prompt'] for r in wave], [r['_cap'] for r in wave], group=1,
                                             temperature=a.temperature, seed=a.shard, prefill_tokens=65536)
            for r, g in zip(wave, generated):
                text = tok.decode(g['ids'][:-1] if g['finished'] else g['ids'], skip_special_tokens=False)
                handle.write(json.dumps(dict(id=r['id'], split=r['split'], bucket=r['budget_bucket'], mode=r['mode'],
                    cap=r['_cap'], tokens=len(g['ids']), finished=bool(g['finished']),
                    closed=r['mode'] == 'off' or '</think>' in text, looped=bool(looped(text[-4000:])),
                    verified_correct=verify_teacher(r,text,client=client),
                    qualification_key=qualification_key(r,teacher_sha,cap=r['_cap']))) + '\n')
            handle.flush()
            print(json.dumps(dict(event='wave', shard=a.shard, rows=len(wave), mode=head['mode'], cap=head['_cap'],
                finished=sum(g['finished'] for g in generated), tokens=sum(len(g['ids']) for g in generated),
                seconds=round(time.time() - started), remaining=len(rows))), flush=True)


def sha(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def repack(a):
    from spark_cpt.opd_prepared import PreparedOPDRun
    source, out = Path(a.pack), Path(a.out)
    teacher_sha=teacher_fingerprint(a.teacher)
    if getattr(a,'trust_buckets',None):
        raise ValueError('unmeasured teacher cells cannot bypass outcome qualification')
    if out.exists() and any(out.iterdir()):
        raise ValueError('teacher-qualified pack output must be a new empty directory')
    out.mkdir(parents=True, exist_ok=True)
    verdicts = {}
    for path in sorted(Path(a.measured).glob('teacher-*.jsonl')):
        for line in lines(path):
            v = json.loads(line)
            verdicts[v['split'], v['id']] = v
    # A cell average cannot certify an unmeasured prompt's correctness.
    trusted = []
    stats = defaultdict(Counter)
    counts = Counter()
    expected_train_cells=set()
    for split in ('train', 'monitor', 'final'):
        with open(out / f'{split}.jsonl', 'w') as handle:
            for line in lines(source / f'{split}.jsonl'):
                row = json.loads(line)
                cell = f"{split}/{row['budget_bucket']}/{row['mode']}"
                if split=='train':expected_train_cells.add(cell)
                if row['objective'] == 'opd' and row['budget_bucket'] in CAPS:
                    row['cap'] = new_cap(row, len(PreparedOPDRun._prompt(row)), a.pack_length)
                    if split != 'final':
                        v = verdicts.get((split, row['id']))
                        if v is None:
                            stats[cell]['unmeasured'] += 1
                            continue
                        if not admitted_teacher_sample(row,v,teacher_sha):
                            stats[cell]['teacher_not_qualified'] += 1
                            continue
                        stats[cell]['kept'] += 1
                        row['teacher_tokens'] = v['tokens']
                handle.write(json.dumps(row) + '\n')
                counts[cell] += 1
    parent = json.loads((source / 'receipt.json').read_text())
    short = sorted(c for c in expected_train_cells if counts[c] < a.min_rows)
    receipt = dict(parent, schema='opd_pack_teacher_qualified_v6', counts=dict(sorted(counts.items())),
        files={s: dict(path=str(out / f'{s}.jsonl'), sha256=sha(out / f'{s}.jsonl')) for s in ('train', 'monitor', 'final')},
        parent_pack=str(source), parent_receipt_sha256=sha(source / 'receipt.json'),
        teacher_filter=dict(caps=CAPS, teacher=a.teacher,teacher_sha256=teacher_sha,temperature=a.temperature,
            measured=len(verdicts), trusted_cells=trusted, trust_rate=a.trust_rate, trust_min=a.trust_min,
            cells={k: dict(v) for k, v in sorted(stats.items())},
            rule='require current-contract verifier correctness, EOS, thought closure and no looping; unmeasured cells never bypass admission'),
        short_train_cells=short, model_inference_performed=True)
    receipt['admitted'] = bool(parent['admitted']) and not short
    (out / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(dict(admitted=receipt['admitted'], short=short, cells=receipt['teacher_filter']['cells'])))
    return receipt['admitted']


def main(argv=None):
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='command', required=True)
    m = sub.add_parser('measure')
    m.add_argument('--pack', required=True); m.add_argument('--teacher', required=True)
    m.add_argument('--tokenizer', required=True); m.add_argument('--out', required=True)
    m.add_argument('--per-cell', type=int, default=3000); m.add_argument('--monitor-per-cell', type=int, default=120)
    m.add_argument('--shard', type=int, default=int(os.environ.get('SHARD', 0)))
    m.add_argument('--shards', type=int, default=int(os.environ.get('SHARDS', 1)))
    m.add_argument('--temperature', type=float, default=0.6); m.add_argument('--wave', type=int, default=120)
    m.add_argument('--row-tokens', type=int, default=3_000_000)
    m.add_argument('--no-remeasure', dest='remeasure', action='store_false')
    m.add_argument('--targets', default=None, type=lambda s: {k: int(v) for k, v in (p.split('=') for p in s.split(','))})
    m.add_argument('--pack-length', type=int, default=32768); m.add_argument('--hours', type=float, default=1.0)
    m.add_argument('--sandbox-endpoint');m.add_argument('--sandbox-token-file');m.add_argument('--sandbox-ca')
    r = sub.add_parser('repack')
    r.add_argument('--pack', required=True); r.add_argument('--measured', required=True)
    r.add_argument('--out', required=True); r.add_argument('--teacher', required=True)
    r.add_argument('--temperature', type=float, default=0.6); r.add_argument('--pack-length', type=int, default=32768)
    r.add_argument('--min-rows', type=int, default=64)
    r.add_argument('--trust-rate', type=float, default=0.85); r.add_argument('--trust-min', type=int, default=100)
    r.add_argument('--trust-buckets', type=lambda s: set(filter(None, s.split(','))), default=set())
    a = p.parse_args(argv)
    if a.command == 'measure':
        measure(a)
    else:
        raise SystemExit(0 if repack(a) else 1)


if __name__ == '__main__':
    main()
