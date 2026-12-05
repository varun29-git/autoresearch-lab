"""Deterministic validation coverage for English domains and native Indic modes.

CPU selection and label decoding reuse the admitted packed data. No model load,
generation, cloud allocation, or execution of downloaded programs.
"""
from collections import Counter
import json
import math

import numpy as np

from spark_cpt.data import decode

LANGS=('hi','bn','ta','te','kn','mr','gu')
MODES=('off','low','high')
CELLS=tuple(f'{bucket}/en/{mode}' for bucket in ('math','code','science','agents_and_instructions') for mode in MODES)+tuple(
    f'indic_retention/{lang}/{mode}' for lang in LANGS for mode in MODES)


def cell(document,mapping):
    return '/'.join((mapping[document['source']],document['lang'],document['mode']))


def make_plan(data,mapping,minimum_targets=128,maximum_rows=96):
    candidates=[]; available=Counter()
    for shard in data.shards:
        _,metadata,offsets=data._load(shard)
        numbers=data.subsets.get(shard['payload']['uri'],range(shard['sequences']))
        for number in numbers:
            descriptor=json.loads(metadata[int(offsets[number]):int(offsets[number+1])].tobytes())
            counts=Counter()
            for segment in descriptor['segments']:
                key=cell(segment['document'],mapping)
                if key not in CELLS: raise ValueError('unclassified validation cell: '+key)
                counts[key]+=sum(hi-lo for lo,hi in segment['loss_spans'])
            available.update(counts)
            candidates.append(dict(payload_uri=shard['payload']['uri'],payload_sha256=shard['payload']['sha256'],
                payload_row=int(number),targets=dict(counts)))
    missing=set(CELLS)-set(available)
    if missing: raise ValueError('validation lacks required cells: '+','.join(sorted(missing)))
    required={key:min(minimum_targets,available[key]) for key in CELLS}
    chosen=[]; covered=Counter()
    while any(covered[key]<required[key] for key in CELLS):
        def gain(row):return sum(min(n,max(0,required[k]-covered[k])) for k,n in row['targets'].items())
        best=max(range(len(candidates)),key=lambda i:(gain(candidates[i]),-i))
        item=candidates.pop(best)
        if not gain(item) or len(chosen)>=maximum_rows: raise ValueError('validation coverage exceeds row budget')
        chosen.append(item);covered.update(item['targets'])
    return dict(schema='spark_qad_validation_cells_v1',data_identity=data.identity,cells=list(CELLS),
        rows=chosen,targets=dict(covered),required_targets=required,available_targets=dict(available),
        limited_cells=[key for key in CELLS if available[key]<minimum_targets],
        end_task_quality_qualified=False)


def load_row(data,entry,mapping):
    shard=next(s for s in data.shards if s['payload']['uri']==entry['payload_uri'])
    if shard['payload']['sha256']!=entry['payload_sha256']: raise ValueError('validation payload binding differs')
    number=entry['payload_row']
    payload,metadata,offsets=data._load(shard)
    if not 0<=number<len(payload): raise ValueError('validation row outside payload')
    descriptor=json.loads(metadata[int(offsets[number]):int(offsets[number+1])].tobytes())
    inputs=np.asarray(payload[number],dtype=np.int64)
    targets,positions,segments=decode(inputs,descriptor); groups=np.full(len(inputs),-1,dtype=np.int16)
    counts=Counter()
    for segment in descriptor['segments']:
        key=cell(segment['document'],mapping); group=CELLS.index(key)
        lo,hi=segment['start'],segment['end']; mask=targets[lo:hi]!=-100
        groups[lo:hi][mask]=group;counts[key]+=int(np.count_nonzero(mask))
    if dict(counts)!=entry['targets']: raise ValueError('decoded validation cells differ')
    return dict(inputs=inputs[None,:],targets=targets[None,:],positions=positions[None,:],
        segment_ids=segments[None,:],groups=groups[None,:])


def summarize(sums,targets,baseline=None):
    if len(sums)!=len(CELLS) or len(targets)!=len(CELLS): raise ValueError('validation cell inventory differs')
    slices={}; groups={}
    for key,value,count in zip(CELLS,sums,targets):
        if not math.isfinite(value) or value < -1e-3 or count<=0: raise ValueError('invalid held-out divergence or count')
        value=max(0.,value);bucket,lang,mode=key.split('/')
        slices[key]=dict(teacher_kl=value/count,targets=int(count))
        for group in ('domain/'+bucket+'/'+lang,'mode/'+mode):
            pair=groups.setdefault(group,[0.,0]);pair[0]+=value;pair[1]+=count
    averages={key:value/count for key,(value,count) in groups.items()}
    if baseline is None: baseline=averages
    if set(baseline)!=set(averages): raise ValueError('validation baseline groups differ')
    ratios={key:value/max(1e-4,baseline[key]) for key,value in averages.items()}
    return dict(teacher_kl=sum(max(0.,x) for x in sums)/sum(targets),targets=int(sum(targets)),
        slices=slices,groups={key:dict(teacher_kl=value,targets=int(groups[key][1]),relative_to_initial=ratios[key])
            for key,value in averages.items()},baseline=baseline,worst_relative_kl=max(ratios.values()),
        end_task_quality_qualified=False)
