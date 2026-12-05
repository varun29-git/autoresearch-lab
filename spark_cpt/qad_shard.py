"""CPU building blocks for exact-budget, native-visible QAD shards.

Uses the selected tokenizer and the existing whole-conversation Spark packer.
No cloud provisioning, model generation or training. Artifacts stay outside Git.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from spark_cpt.data import CONTRACT, decode, file_sha
from spark_cpt.sft_pack import best_fit_decreasing, write_shard

LANGS = ('hi', 'bn', 'ta', 'te', 'kn', 'mr', 'gu')
ENGLISH_PARENT = re.compile(r'-(?P<parent>[0-9a-f]{16})-\d+-\d+$')


def original_family(identifier):
    """Original English renderer hashes user turns independently of source/trace."""
    match = ENGLISH_PARENT.search(identifier)
    return 'english-user-turns/'+match['parent'] if match else 'original-id/'+identifier


def target_count(row):
    return sum(hi-lo for lo, hi in row['loss_spans'])


def view_digest(family, ids, spans):
    """Response identity conditioned on canonical user turns, independent of source."""
    digest=hashlib.blake2b(digest_size=16)
    digest.update(family.encode()+b'\0')
    tokens=np.asarray(ids,dtype='<u2')
    for lo,hi in spans: digest.update(tokens[lo:hi].tobytes())
    return digest.digest()


def native_spans(ids, spans, think_close):
    """Keep visible answer spans; English thought remains in the input context."""
    out=[]
    for lo, hi in spans:
        closes=[i for i in range(lo, hi) if ids[i] == think_close]
        start=closes[-1]+1 if closes else lo
        if start < hi:
            out.append([start, hi])
    return out


def validate_row(row, length):
    ids=row['ids']; spans=row['loss_spans']
    if not 2 < len(ids) <= length or ids[0] != CONTRACT['bos'] or ids[-1] != CONTRACT['eod']:
        raise ValueError('a complete BOS-to-EOD conversation must fit the pack')
    if any(type(i) is not int or not 0 <= i < 65536 for i in ids):
        raise ValueError('invalid uint16 token ID')
    end=0
    for lo, hi in spans:
        if not 0 < lo < hi <= len(ids) or lo < end:
            raise ValueError('invalid or overlapping scored spans')
        end=hi
    if not spans:
        raise ValueError('no scored answer targets')
    if row['mode'] not in ('off','low','high') or row['lang'] not in ('en',*LANGS):
        raise ValueError('unknown language or reasoning mode')
    if not row.get('family') or not row.get('original_id'):
        raise ValueError('family and original view identity are required')


class ExactBudget:
    """Greedy whole records, then an exact subset sum of the final small tail.

    Never cut an answer, mask an arbitrary suffix, or fabricate target tokens
    to reach the budget. A pool shortfall stays a shortfall.
    """
    def __init__(self, targets, *, tail=32768):
        if type(targets) is not int or targets <= 0 or tail <= 0:
            raise ValueError('positive integer target budget and tail required')
        self.total=targets; self.remaining=targets; self.tail=tail
        self.pending=[]; self.bits=1; self.parents={}; self.closed=False

    def offer(self, row):
        if self.closed: return []
        count=target_count(row)
        if count <= 0: raise ValueError('empty target record')
        if not self.pending and self.remaining > self.tail and count <= self.remaining-self.tail:
            self.remaining -= count
            self.closed = self.remaining == 0
            return [row]
        if count > self.remaining: return []
        # The remaining sum is fixed while collecting the tail.
        number=len(self.pending); self.pending.append(row)
        shifted=(self.bits << count) & ((1 << (self.remaining+1))-1)
        new=shifted & ~self.bits
        while new:
            lowest=new & -new; value=lowest.bit_length()-1
            self.parents[value]=(value-count,number)
            new ^= lowest
        self.bits |= shifted
        if not (self.bits >> self.remaining) & 1: return []
        accepted=[]; value=self.remaining
        while value:
            value, index=self.parents[value]
            accepted.append(self.pending[index])
        accepted.reverse(); self.remaining=0; self.closed=True
        self.pending=[]; self.parents={}; self.bits=0
        return accepted

    def finish(self):
        if self.remaining:
            raise ValueError(f'whole-record target budget short by {self.remaining}; no replay or truncation fallback')


def pack_batch(rows, out, *, number, length, tokenizer_sha256, exclusions_sha256,
               plan_sha256, uri, seed):
    """Pack a bounded batch, preserve provenance and audit every emitted label."""
    if not rows: raise ValueError('empty pack batch')
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    for row in rows: validate_row(row,length)
    langs={r['lang'] for r in rows}
    if len(langs) != 1: raise ValueError('one language per batch is required by the existing mixer')
    lang=langs.pop()
    rendered=out/f'input-{number:06d}.jsonl'
    offsets=[]
    with rendered.open('wb') as handle:
        for row in rows:
            offsets.append(handle.tell())
            handle.write(json.dumps(row,ensure_ascii=False,separators=(',',':')).encode()+b'\n')
    bins=best_fit_decreasing([len(r['ids']) for r in rows],length)
    shuffle=np.random.default_rng(int.from_bytes(hashlib.sha256(f'{seed}/{number}'.encode()).digest()[:8],'little'))
    bins=[bins[i] for i in shuffle.permutation(len(bins))]
    job=dict(length=length,bins=[[(0,offsets[i]) for i in b] for b in bins],paths=[str(rendered)],
             shards=str(out),number=number,uri=uri,leaf=lang+'/qad',stratum=lang+'/qad/first5b',
             tokenizer_sha256=tokenizer_sha256,exclusions_sha256=exclusions_sha256,
             plan_sha256=plan_sha256,seed=seed,stage='first5b')
    receipt=write_shard(job)
    payload=np.memmap(out/f'part-{number:06d}.uint16',dtype='<u2',mode='r').reshape(-1,length)
    labels=Counter(); views=Counter(); families=set()
    with (out/f'part-{number:06d}.segments.jsonl').open() as handle:
        for ids,line in zip(payload,handle):
            descriptor=json.loads(line); targets,_,_=decode(ids,descriptor)
            for segment in descriptor['segments']:
                doc=segment['document']; n=int(np.count_nonzero(targets[segment['start']:segment['end']] != -100))
                labels['bucket/'+doc['bucket']]+=n; labels['language/'+doc['lang']]+=n
                labels['mode/'+doc['mode']]+=n
                labels['replay/'+str(doc['replay']).lower()]+=n
                views[doc['original_id']]+=1; families.add(doc['family'])
    if receipt['valid_targets'] != sum(target_count(r) for r in rows):
        raise ValueError('packed target total differs from selected records')
    if sum(v for k,v in labels.items() if k.startswith('bucket/')) != receipt['valid_targets']:
        raise ValueError('decoded label audit differs from receipt')
    receipt['qad_counts']=dict(labels); receipt['qad_views']=len(rows)
    receipt['qad_unique_original_views']=len(views); receipt['qad_unique_family_keys']=len(families)
    receipt['qad_native_visible_only']=lang != 'en'
    rendered.unlink()
    return receipt
