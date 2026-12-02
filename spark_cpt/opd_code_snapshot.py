"""Freeze only complete, fully verified parents from an ongoing CPU intake.

The active OPD pack remains immutable while the larger full-test intake runs.
This does not relabel pending questions as verified or inspect final outcomes.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda:source.read(8<<20),b''):h.update(block)
    return h.hexdigest()


def freeze(running, previous, qualifier, output, minimum=200):
    output=Path(output)
    if output.exists():raise ValueError('immutable snapshot already exists')
    previous=Path(previous)/'receipt.json'
    admitted=json.loads(previous.read_text())
    for source in admitted['source_files']:
        if sha(source['path']) != source['sha256']:
            raise ValueError('pinned source cache changed')
    grouped=defaultdict(dict)
    for split in ('train','monitor','final'):
        with Path(running,split+'.jsonl').open() as source:
            for line in source:
                if not line.endswith('\n'):break  # concurrently written tail
                row=json.loads(line)
                if (row['split'] != split or row['source_revision'] != admitted['revision']
                        or row.get('reference_passed_all_cases') is not True
                        or row.get('empty_program_failed') is not True
                        or row['full_case_count'] != len(row['gold']['tests'])):
                    raise ValueError('not a full-suite-qualified parent')
                grouped[split,row['family']][row['mode']]=row
    complete={key:rows for key,rows in grouped.items() if set(rows)=={'off','low','high'}}
    if len(complete)<minimum:raise ValueError('qualified snapshot too small')
    output.mkdir()
    counts={}
    for split in ('train','monitor','final'):
        rows=[row for (s,f),modes in sorted(complete.items()) if s==split for row in modes.values()]
        with (output/(split+'.jsonl')).open('w') as target:
            for row in rows:target.write(json.dumps(row,separators=(',',':'))+'\n')
        counts[split]=len(rows)//3
    receipt=dict(schema='frozen_verified_code_subset_v1',source=admitted['source'],revision=admitted['revision'],
        source_files=admitted['source_files'], source_receipt_sha256=sha(previous),
        qualifier_sha256=sha(qualifier), running_intake=str(running), parent_counts=counts,
        all_cases_required=True, pending_questions_admitted_for_rewards=False,
        prompt_variants_share_parent_split=True,
        output_sha256={s:sha(output/(s+'.jsonl')) for s in counts})
    (output/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ('running','previous','qualifier','output'):p.add_argument('--'+n,required=True)
    p.add_argument('--minimum',type=int,default=200)
    args=p.parse_args();freeze(args.running,args.previous,args.qualifier,args.output,args.minimum)
