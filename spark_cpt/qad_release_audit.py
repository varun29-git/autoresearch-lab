"""Independent CPU receipt/index audit and bounded real-reader checks.

Runs beside the approved preparation worker, using its scoped download maps.
Reads every released descriptor but downloads full token payloads only for one
shard per cell and split. Does not load a model or launch training.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import time

import numpy as np
import orjson

from spark_cpt.data import SparkPackedData
from spark_cpt.qad_release import validate
from spark_cpt.qad_public_code import LICENSES


def fetch(maps,spec):
    import requests
    prefix=next((p for p in sorted(maps,key=len,reverse=True) if spec['uri'].startswith(p)),None)
    if prefix is None: raise ValueError('artifact outside approved download roots')
    relative=spec['uri'][len(prefix):]
    response=requests.get(maps[prefix][relative]['get'],timeout=(30,300))
    if response.status_code!=200: raise RuntimeError('audit artifact GET failed: '+relative)
    data=response.content
    if len(data)!=spec['bytes'] or hashlib.sha256(data).hexdigest()!=spec['sha256']:
        raise ValueError('independent audit checksum differs: '+relative)
    return data


def descriptors(receipt,data,split,seen):
    totals=Counter(); views=0
    for line in data.splitlines():
        if not line: continue
        descriptor=orjson.loads(line)
        for segment in descriptor['segments']:
            doc=segment['document']; key=(doc['id'],doc['lang'],doc['mode'])
            if key in seen: raise ValueError('duplicate release view')
            seen.add(key); views+=1
            heldout=int.from_bytes(hashlib.sha256(doc['family'].encode()).digest()[:8],'little')%1000==0
            if heldout!=(split=='validation'): raise ValueError('train/validation family split differs')
            n=sum(hi-lo for lo,hi in segment['loss_spans'])
            for category,value in [('bucket',doc['bucket']),('language',doc['lang']),('mode',doc['mode']),
                                   ('replay',str(doc['replay']).lower())]:
                totals[category+'/'+value]+=n
            if doc['bucket']=='indic_retention' and (doc['loss_kind']!='native_visible' or not doc['replay']):
                raise ValueError('native replay provenance differs')
            if doc['source']=='en_ocr2_pass1':
                provenance=doc['provenance']
                if (provenance.get('publisher_execution_pass_rate')!=1.0
                        or provenance.get('executed_solution_matches_final_code') is not True
                        or provenance.get('license','').lower() not in LICENSES):
                    raise ValueError('public code execution/license selection differs')
    if dict(totals)!=receipt['qad_counts'] or views!=receipt['qad_views']:
        raise ValueError('independent descriptor count differs from receipt')
    return views


def full_readback(config,selected,maps,root):
    """Reuse the QAD admission audit on every real payload, with a disk reserve."""
    from spark_cpt.qad_data import audit as audit_data
    from spark_cpt.qad_materialize import location
    output=root/'full-reader'; output.mkdir(exist_ok=True)
    required=sum(r[field]['bytes'] for items in selected.values() for r in items
                 for field in ('payload','index','index_offsets'))
    reserve=config.get('full_reader_reserve_gib',20)*(1<<30)
    if shutil.disk_usage(output).free-required<reserve:
        raise ValueError('full CPU reader audit would breach its disk reserve')
    jobs=[]
    for split,items in selected.items():
        folder=output/split/'receipts'; folder.mkdir(parents=True,exist_ok=True)
        for i,receipt in enumerate(items):
            (folder/f'{i:06}.json').write_text(json.dumps(receipt)+'\n')
            for field in ('payload','index','index_offsets'):
                spec=receipt[field]
                _,target=location(spec['uri'],config['bucket'],config['output_prefix'],output,split)
                jobs.append((spec,target))
    def download(job):
        spec,target=job; target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes(fetch(maps,spec))
    with ThreadPoolExecutor(max_workers=4) as pool:
        for _ in pool.map(download,jobs): pass
    reports={}; families={}
    for split in selected:
        data=SparkPackedData(output/split/'receipts',output/split,seed='qad-full-reader-audit',
            block_sequences=64,microbatch=1,rank=0,world_size=1,tokenizer_sha256=config['tokenizer_sha256'])
        reports[split],families[split]=audit_data(data,config['source_to_bucket'])
        data.open.clear()
        print(json.dumps(dict(event='full_reader_audit',split=split,
            targets=reports[split]['scored_targets'],views=reports[split]['unique_views'])),flush=True)
    if families['train'] & families['validation']: raise ValueError('actual reader train/validation families overlap')
    if reports['train']['targets_by_bucket']!=config['budgets']: raise ValueError('actual reader target budgets differ')
    return reports


def audit(config):
    import requests
    root=Path(config['work']); complete=root/'COMPLETE.json'
    deadline=time.time()+config.get('wait_seconds',10800)
    while not complete.exists() or not (root/'READY').exists():
        if time.time()>deadline: raise TimeoutError('release is not ready for audit')
        time.sleep(30)
    report=json.loads(complete.read_text())
    if not report.get('complete') or (root/'READY').read_text().strip()!=report['plan_sha256']:
        raise ValueError('release completion identity differs')
    maps={}
    for prefix,path in config['payload_download_maps'].items():
        with gzip.open(path,'rt') as handle: maps[prefix]=json.load(handle)
    base='s3://'+config['bucket']+'/'+config['output_prefix'].rstrip('/')+'/'
    with gzip.open(config['upload_map'],'rt') as handle: maps.setdefault(base,{}).update(json.load(handle))
    selected={}; counts={}; sample_root=root/'reader-samples'; samples=[]; summaries={}
    for split in ('train','validation'):
        selected[split]=[]
        for cell,folder in config['cell_sources'].items():
            paths=sorted((Path(folder)/split).glob('*.receipt.json'))
            for number,path in enumerate(paths):
                relative=f'release/{split}/receipts/{cell}-{path.name.split(".")[0]}.json'
                response=requests.get(maps[base][relative]['get'],timeout=(30,180))
                if response.status_code!=200: raise RuntimeError('released receipt GET failed: '+relative)
                receipt=orjson.loads(response.content); selected[split].append(receipt)
                if number==0 or (cell=='en_code' and number==len(paths)-1):
                    samples.append((split,cell,receipt))
        seen=set(); views=0
        # Keep only eight descriptor bodies resident at a time.
        entries=selected[split]
        with ThreadPoolExecutor(max_workers=8) as pool:
            for start in range(0,len(entries),8):
                batch=entries[start:start+8]
                data=pool.map(lambda r:fetch(maps,r['index']),batch)
                for receipt,body in zip(batch,data): views+=descriptors(receipt,body,split,seen)
        summaries[split]=dict(views=views,shards=len(entries),family_split_verified=True)
        print(json.dumps(dict(event='index_audit_complete',split=split,**summaries[split])),flush=True)
    result=validate(selected['train'],config['budgets'],config['tokenizer_sha256'],config['exclusions_sha256'])
    if result['two_rank_trailing_sequences']: raise ValueError('two-rank row alignment differs')
    full=None
    if config.get('full_reader'):
        full=full_readback(config,selected,maps,root)
        samples=[]
    for split,cell,receipt in samples:
        folder=sample_root/split/cell; receipts=folder/'receipts'; receipts.mkdir(parents=True,exist_ok=True)
        (receipts/'sample.json').write_text(json.dumps(receipt)+'\n')
        for field in ('payload','index','index_offsets'):
            spec=receipt[field]; name=spec['uri'].rsplit('/',1)[-1]
            (folder/name).write_bytes(fetch(maps,spec))
        data=SparkPackedData(receipts,folder,seed='qad-release-audit',block_sequences=64,
            microbatch=1,rank=0,world_size=1,tokenizer_sha256=config['tokenizer_sha256'])
        data.verify_files(); targets=0; rows=0
        for shard in data.shards:
            for i in range(shard['sequences']):
                row=data.row(i); targets+=int(np.count_nonzero(row['targets']!=-100)); rows+=1
        if targets!=receipt['valid_targets']: raise ValueError('real training reader target total differs')
        summaries[split].setdefault('reader_targets',0); summaries[split]['reader_targets']+=targets
        summaries[split].setdefault('reader_sequences',0); summaries[split]['reader_sequences']+=rows
        data.open.clear()
        for field in ('payload','index','index_offsets'):
            (folder/receipt[field]['uri'].rsplit('/',1)[-1]).unlink()
    out=dict(schema='spark_qad_independent_release_audit_v1',passed=True,plan_sha256=report['plan_sha256'],
        scored_targets=result['scored_targets'],splits=summaries,
        all_descriptor_checksums_verified=True,all_view_ids_unique=True,
        real_training_reader_checked=True,full_payloads_independently_rechecked=full is not None,
        full_reader=full,
        native_gpu_qualified=False,training_launched=False)
    (root/'independent-audit.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out),flush=True)
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--config',required=True)
    audit(json.loads(Path(p.parse_args().config).read_text()))
