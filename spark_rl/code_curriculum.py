"""Deterministic training-only curriculum and an explicit teacher-repair queue."""
from __future__ import annotations
import hashlib
import json
import math
import random


def observe(history, observations):
    for row in observations:
        key=str(row['id']);good=row['correct'];total=row['total']
        if type(good) is not int or type(total) is not int or not 0 <= good <= total or total < 1:
            raise ValueError('invalid code curriculum outcome counts')
        old=history.setdefault(key,dict(correct=0,total=0))
        old['correct']+=good;old['total']+=total


def priority(counts):
    n=counts.get('total',0);good=counts.get('correct',0)
    if not n:return 1.
    if good==0:return .05 if n>=16 else .25
    if good==n:return .1
    p=(good+1)/(n+2)
    return 1.+4.*p*(1.-p)


def outcome_support_window(history, *, window=20, minimum_fraction=.25):
    """Use only ordinary training outcomes; sparse signal needs expert repair."""
    accepted=[r for r in history if not r.get('skipped') and r.get('code_signal')]
    if len(accepted)<window:return None
    rows=accepted[-window:]
    groups=sum(r['code_signal']['groups'] for r in rows)
    mixed=sum(r['code_signal']['learning_groups'] for r in rows)
    if groups<1:raise ValueError('missing ordinary code outcome groups')
    return dict(updates=window,groups=groups,mixed_groups=mixed,
                mixed_fraction=mixed/groups,repair_required=mixed/groups<minimum_fraction)


def draw(items, history, *, count, seed, cursor):
    """One global, reproducible batch: 25% exploration; no rank collisions.

    The history and selection depend solely on training outcomes. Development
    or benchmark answers must never be used to estimate task difficulty.
    """
    if count < 1 or not items:raise ValueError('positive batch and nonempty curriculum required')
    ordered=sorted(items,key=lambda r:r['id'])
    if len({r['id'] for r in ordered})!=len(ordered):raise ValueError('duplicate curriculum IDs')
    rng=random.Random(f'{seed}/curriculum/{cursor}')
    chosen=[]
    while len(chosen)<count:
        k=min(count-len(chosen),len(ordered));explore=max(1,k//4)
        uniform=rng.sample(ordered,explore);used={r['id'] for r in uniform}
        weighted=sorted((r for r in ordered if r['id'] not in used),
            key=lambda r:-math.log(max(rng.random(),1e-12))/priority(history.get(str(r['id']),{})))
        batch=uniform+weighted[:k-explore];rng.shuffle(batch);chosen.extend(batch)
    return chosen


def repair_request(item, response, feedback, *, step, finished):
    if item.get('domain')!='code' or item.get('check')!='code':raise ValueError('code training tasks only')
    reference=item.get('reference')
    if not isinstance(reference,str) or not reference.strip():return None
    payload=dict(schema='spark_code_repair_request_v1',item=item,failed_response=response,
                 execution_feedback=str(feedback or 'No fully correct, completed program was produced.'),
                 step=step,finished=bool(finished),reference_sha256=hashlib.sha256(reference.encode()).hexdigest())
    payload['request_id']=hashlib.sha256(json.dumps(payload,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
    return payload
