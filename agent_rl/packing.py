"""Assistant-only masks for full supervised conversations or sampled decisions."""
from __future__ import annotations
import numpy as np


def pack(records, length):
    bins=[];room=[]
    for record in sorted(records,key=lambda r:-len(r['ids'])):
        n=len(record['ids'])-1
        if n<1 or n>length:raise ValueError('record exceeds pack length or is empty')
        for i,free in enumerate(room):
            if free>=n:bins[i].append(record);room[i]-=n;break
        else:bins.append([record]);room.append(length-n)
    rows=[]
    for records_in_bin in bins:
        row={'inputs':np.full(length,2,np.int64),'targets':np.full(length,-100,np.int64),
             'positions':np.zeros(length,np.int64),'segments':np.full(length,-1,np.int64),
             'mask':np.zeros(length,bool),'advantage':np.zeros(length,np.float32),
             'sampler_logp':np.zeros(length,np.float32),'forced':np.zeros(length,bool),
             'members':list(range(len(records_in_bin)))}
        at=0
        for segment,r in enumerate(records_in_bin):
            ids=np.asarray(r['ids'],np.int64);n=len(ids)-1
            row['inputs'][at:at+n]=ids[:-1];row['positions'][at:at+n]=np.arange(n)
            row['segments'][at:at+n]=segment
            previous=0;log_at=0
            for lo,hi in r['loss_spans']:
                if not 1<=lo<hi<=len(ids) or lo<previous:raise ValueError('invalid or overlapping assistant spans')
                previous=hi;start=at+lo-1;end=at+hi-1
                row['targets'][start:end]=ids[lo:hi];row['mask'][start:end]=True
                row['advantage'][start:end]=r.get('advantage',0.)
                if 'logp' in r:
                    count=hi-lo
                    values=r['logp'][log_at:log_at+count]
                    if len(values)!=count or not np.isfinite(values).all():raise ValueError('unaligned sampler log probabilities')
                    row['sampler_logp'][start:end]=values;log_at+=count
            if 'logp' in r and log_at!=len(r['logp']):raise ValueError('unused sampler log probabilities')
            at+=n
        rows.append(row)
    return rows
