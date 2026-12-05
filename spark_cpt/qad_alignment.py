"""Align a finite pack to two ranks by moving one whole document to a new row.

No new examples, duplicate targets or truncated conversations are introduced.
Per-document inputs and supervised token spans are verified before publication.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

from spark_cpt.data import decode
from spark_cpt.qad_shard import view_digest
from spark_cpt.sft_pack import write_shard


def repack(receipt,payload_path,index_path,out,uri):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    length=receipt['sequence_length']
    payload=np.memmap(payload_path,dtype='<u2',mode='r').reshape(-1,length)
    rendered=out/'source.jsonl'; bins=[]; identities={}; offsets=[]
    with Path(index_path).open() as index,rendered.open('wb') as target:
        for number,line in enumerate(index):
            descriptor=json.loads(line); members=[]
            for segment in descriptor['segments']:
                doc=segment['document']; ids=payload[number,segment['start']:segment['end']].tolist()
                row=dict(doc,ids=ids,loss_spans=segment['loss_spans'])
                offset=target.tell(); target.write(json.dumps(row,ensure_ascii=False,separators=(',',':')).encode()+b'\n')
                members.append((0,offset))
                key=doc['id']
                if key in identities: raise ValueError('duplicate exposure ID in alignment source')
                identities[key]=(hashlib.sha256(np.asarray(ids,dtype='<u2').tobytes()).hexdigest(),
                                 view_digest(doc['family'],ids,segment['loss_spans']))
            bins.append(members)
    chosen=next((i for i,b in enumerate(bins) if len(b)>1),None)
    if chosen is None:
        rendered.unlink(); return None
    bins.append([bins[chosen].pop()])
    proof=dict(schema='spark_qad_document_alignment_v1',original_payload=receipt['payload'],
               original_index=receipt['index'],split_bin=chosen,added_sequences=1,
               original_plan_sha256=receipt['plan_sha256'])
    identity=hashlib.sha256(json.dumps(proof,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    job=dict(length=length,bins=bins,paths=[str(rendered)],shards=str(out),number=1,uri=uri,
             leaf=receipt['leaf'],stratum=receipt['stratum'],tokenizer_sha256=receipt['tokenizer_sha256'],
             exclusions_sha256=receipt['exclusions_sha256'],plan_sha256=identity,
             seed=receipt['source_order_seed']+'/two-rank-alignment',stage='first5b')
    replacement=write_shard(job)
    for key in ('qad_counts','qad_views','qad_unique_original_views','qad_unique_family_keys','qad_native_visible_only'):
        replacement[key]=receipt[key]
    replacement['alignment_proof']=proof
    check=np.memmap(out/'part-000001.uint16',dtype='<u2',mode='r').reshape(-1,length)
    verified=set(); count=0
    with (out/'part-000001.segments.jsonl').open() as handle:
        for number,line in enumerate(handle):
            descriptor=json.loads(line); targets,_,_=decode(check[number],descriptor)
            count+=int(np.count_nonzero(targets!=-100))
            for segment in descriptor['segments']:
                doc=segment['document']; ids=check[number,segment['start']:segment['end']]
                actual=(hashlib.sha256(ids.tobytes()).hexdigest(),view_digest(doc['family'],ids,segment['loss_spans']))
                if doc['id'] in verified or identities.get(doc['id'])!=actual:
                    raise ValueError('alignment changed or duplicated a conversation')
                verified.add(doc['id'])
    if verified!=set(identities) or count!=receipt['valid_targets'] or replacement['valid_targets']!=count:
        raise ValueError('alignment changed the scored-target budget')
    rendered.unlink()
    return replacement
