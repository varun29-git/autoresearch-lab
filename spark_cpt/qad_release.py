"""Publish a complete dataset catalog from independently durable CPU data cells.

Only receipts are copied into the release catalog; existing token payloads
remain immutable. Incomplete or replaced candidate cells are never registered.
No GPU work, deletion, cloud provisioning, or model execution.
"""
from collections import Counter
import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import time

from spark_cpt.qad_build5b import Store
from spark_cpt.data import file_sha


def validate(receipts,budgets,tokenizer_sha256,exclusions_sha256):
    totals=Counter(); counts=Counter(); sequences=0; allocated=0; content=0; plans=set()
    seen=set()
    for receipt in receipts:
        uri=receipt['payload']['uri']
        if uri in seen: raise ValueError('duplicate released payload: '+uri)
        seen.add(uri)
        if receipt['tokenizer_sha256']!=tokenizer_sha256 or receipt['exclusions_sha256']!=exclusions_sha256:
            raise ValueError('release tokenizer or exclusion mismatch')
        if sum(v for k,v in receipt['qad_counts'].items() if k.startswith('bucket/'))!=receipt['valid_targets']:
            raise ValueError('receipt label counter differs')
        for key,value in receipt['qad_counts'].items():
            counts[key]+=value
            if key.startswith('bucket/'): totals[key[7:]]+=value
        sequences+=receipt['sequences']; allocated+=receipt['sequence_length']*receipt['sequences']
        content+=receipt['content_tokens']; plans.add(receipt['plan_sha256'])
    if dict(totals)!=budgets: raise ValueError('release target budgets differ: '+str(dict(totals)))
    return dict(scored_targets=sum(totals.values()),targets_by_bucket=dict(totals),counts=dict(counts),
                sequences=sequences,allocated_slots=allocated,content_tokens=content,
                source_plan_sha256=sorted(plans),two_rank_trailing_sequences=sequences%2)


def release(config):
    store=Store(config); root=Path(config['work']); root.mkdir(parents=True,exist_ok=True)
    started=time.time(); sources=config['cell_sources']
    while True:
        pending=[name for name,path in sources.items() if not (Path(path)/'COMPLETE.json').exists()]
        if not pending: break
        if time.time()-started>config.get('wait_seconds',10800): raise TimeoutError('data cells remain incomplete: '+','.join(pending))
        print(json.dumps(dict(event='release_wait',pending=pending)),flush=True); time.sleep(30)
    cells={name:json.loads((Path(path)/'COMPLETE.json').read_text()) for name,path in sources.items()}
    for name,cell in cells.items():
        if not cell.get('complete') or set(cell['mode_targets'])!={'off','low','high'}:
            raise ValueError('incomplete mode coverage in '+name)
    sets={}
    for split in ('train','validation'):
        selected=[]
        for name,folder in sources.items():
            paths=sorted((Path(folder)/split).glob('*.receipt.json'))
            if not paths: raise ValueError('missing durable receipts: '+name+'/'+split)
            for path in paths:
                receipt=json.loads(path.read_text()); selected.append((name,path,receipt))
        sets[split]=selected
    result=validate([r for _,_,r in sets['train']],config['budgets'],config['tokenizer_sha256'],config['exclusions_sha256'])
    if result['two_rank_trailing_sequences']:
        from spark_cpt.qad_alignment import repack
        import requests
        maps={}
        for prefix,path in config['payload_download_maps'].items():
            with gzip.open(path,'rt') as handle: maps[prefix]=json.load(handle)
        for item,(name,path,receipt) in enumerate(sets['train']):
            folder=root/'alignment'; folder.mkdir(exist_ok=True)
            inputs={}
            for field in ('payload','index'):
                spec=receipt[field]
                prefix=next((p for p in sorted(maps,key=len,reverse=True) if spec['uri'].startswith(p)),None)
                if prefix is None: raise ValueError('alignment source outside approved dataset roots')
                relative=spec['uri'][len(prefix):]
                target=folder/('old-'+field)
                digest=hashlib.sha256()
                with requests.get(maps[prefix][relative]['get'],stream=True,timeout=(30,300)) as response:
                    if response.status_code!=200: raise RuntimeError('alignment source read failed')
                    with target.open('wb') as handle:
                        for block in response.iter_content(4<<20): handle.write(block); digest.update(block)
                if target.stat().st_size!=spec['bytes'] or digest.hexdigest()!=spec['sha256']:
                    raise ValueError('alignment source checksum differs')
                inputs[field]=target
            uri='s3://'+store.bucket+'/'+store.prefix+'/release/alignment/shards'
            replacement=repack(receipt,inputs['payload'],inputs['index'],folder,uri)
            if replacement is None: continue
            for field in ('payload','index','index_offsets'):
                filename=replacement[field]['uri'].rsplit('/',1)[-1]
                stored=store.publish(folder/filename,'release/alignment/shards/'+filename)
                if stored!=replacement[field]: raise ValueError('alignment output binding differs')
            changed=folder/path.name; changed.write_text(json.dumps(replacement,indent=2)+'\n')
            sets['train'][item]=(name,changed,replacement)
            break
        else: raise ValueError('no whole-document split available for two-rank alignment')
        result=validate([r for _,_,r in sets['train']],config['budgets'],config['tokenizer_sha256'],config['exclusions_sha256'])
        if result['two_rank_trailing_sequences']: raise ValueError('two-rank alignment failed')
    if result['counts'].get('replay/true')!=config['budgets']['indic_retention']:
        raise ValueError('native replay accounting differs')
    manifest=dict(schema='spark_qad_composite_release_v1',budgets=config['budgets'],
        tokenizer_sha256=config['tokenizer_sha256'],exclusions_sha256=config['exclusions_sha256'],
        sequence_length=config['sequence_length'],source_plan_sha256=result['source_plan_sha256'],
        cell_sources=config['cell_plans'],
        receipt_prefixes={s:'release/'+s+'/receipts/' for s in sets},
        source_to_bucket=config['source_to_bucket'],bucket_shares=config['bucket_shares'],
        assets=config.get('assets',{}),
        exposure_notes='Indic replay comes from the old selected SFT catalog. Code can use a new response to a known parent only after exact old response exclusion; semantic and later OPD overlap remain unverified.')
    identity=hashlib.sha256(json.dumps(manifest,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    manifest['plan_sha256']=identity
    p=root/'release-manifest.json'; p.write_text(json.dumps(manifest,indent=2)+'\n')
    manifest_spec=store.publish(p,'preparation/release-manifest.json')
    publications=[]
    for split,items in sets.items():
        for name,path,receipt in items:
            number=path.name.split('.')[0]
            publications.append((path,f'release/{split}/receipts/{name}-{number}.json'))
    def publish(item): return store.publish(*item)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for _ in pool.map(publish,publications): pass
    report=dict(schema='spark_qad_first5b_release_v1',complete=True,**result,
        cells=list(cells.values()),tokenizer_sha256=config['tokenizer_sha256'],
        exclusions_sha256=config['exclusions_sha256'],sequence_length=config['sequence_length'],
        plan_sha256=identity,manifest=manifest_spec,receipt_prefixes=manifest['receipt_prefixes'],
        validation_scored_targets=sum(r['valid_targets'] for _,_,r in sets['validation']),
        train_shards=len(sets['train']),validation_shards=len(sets['validation']),
        mode_targets={k[5:]:v for k,v in result['counts'].items() if k.startswith('mode/')},
        upload_checksums_verified=True,native_thinking_counted_as_retention=False,
        native_gpu_qualified=False,training_launched=False,
        quality_limits='Publisher reference checks and CPU structural/language/benchmark filters; every reasoning step and program was not independently verified. No measured model-quality claim.')
    p=root/'COMPLETE.json'; p.write_text(json.dumps(report,indent=2)+'\n'); store.publish(p,'COMPLETE.json')
    p=root/'READY'; p.write_text(identity+'\n'); store.publish(p,'READY')
    print(json.dumps(dict(event='release_complete',scored_targets=report['scored_targets'],train_shards=report['train_shards'],plan_sha256=identity)),flush=True)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--config',required=True)
    release(json.loads(Path(p.parse_args().config).read_text()))
