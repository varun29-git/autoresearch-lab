"""Fetch a completed QAD release into the existing Spark reader's local layout.

Requires READY, checks the exact target budget, and hashes each downloaded file
before atomically publishing it. The default disk reserve matches the trainer.
No model loading, GPU operation or cloud provisioning.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil

from spark_cpt.data import CONTRACT, file_sha
from spark_cpt.qad_release import validate

NAME=re.compile(r'part-\d{6}\.(?:uint16|segments\.jsonl|offsets\.uint64)$')


def claim_output(root,identity):
    """Bind partial downloads too, so a failed attempt cannot mix two releases."""
    marker=Path(root)/'release-identity.json'
    if marker.exists():
        if json.loads(marker.read_text())['plan_sha256']!=identity:
            raise ValueError('output already belongs to a different release')
        return
    previous=Path(root)/'materialization.json'
    if previous.exists():
        if json.loads(previous.read_text())['plan_sha256']!=identity:
            raise ValueError('output already belongs to a different release')
    elif any(Path(root).iterdir()):
        raise ValueError('output is nonempty without a release identity; use a fresh directory')
    with marker.open('x') as handle:
        json.dump(dict(plan_sha256=identity),handle); handle.write('\n'); handle.flush(); os.fsync(handle.fileno())


def location(uri,bucket,prefix,root,split):
    base='s3://'+bucket+'/'+prefix.rstrip('/')+'/'
    if not uri.startswith(base): raise ValueError('artifact outside approved dataset prefix')
    pieces=uri[len(base):].split('/')
    if len(pieces)<3 or pieces[-2]!='shards' or not NAME.fullmatch(pieces[-1]):
        raise ValueError('unexpected packed artifact path')
    cell=pieces[-3]
    if not re.fullmatch('[a-z_]+',cell): raise ValueError('unsafe cell path')
    return uri[5:].split('/',1)[1],Path(root)/split/cell/pieces[-1]


def download(s3,bucket,key,spec,target):
    target=Path(target); target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():
        if target.stat().st_size==spec['bytes'] and file_sha(target)==spec['sha256']:
            return
        raise ValueError('existing artifact differs from its immutable descriptor: '+str(target))
    temporary=target.with_name(target.name+'.download-'+str(os.getpid()))
    digest=hashlib.sha256(); count=0
    try:
        if temporary.exists():
            count=temporary.stat().st_size
            if count>spec['bytes']:temporary.unlink();count=0
            else:
                with temporary.open('rb') as source:
                    while block:=source.read(8<<20):digest.update(block)
        headers={'Range':f'bytes={count}-'} if count else {}
        response=s3.get_object(Bucket=bucket,Key=key,**headers)
        try:
            with temporary.open('ab') as out:
                for data in response['Body'].iter_chunks(chunk_size=8<<20):
                    if data: out.write(data); digest.update(data); count+=len(data)
                out.flush(); os.fsync(out.fileno())
        finally: response['Body'].close()
        if count!=spec['bytes'] or digest.hexdigest()!=spec['sha256']:
            raise ValueError('downloaded artifact checksum differs: '+key)
        os.replace(temporary,target)
    finally: temporary.unlink(missing_ok=True)


def materialize(dataset,output,*,reserve_gib=440,workers=8,metadata_only=False,access_capsule=None):
    import boto3
    from botocore.config import Config
    if type(workers) is not int or workers < 1 or workers > 64:
        raise ValueError('workers must be between 1 and 64')
    if not math.isfinite(reserve_gib) or reserve_gib < 0:
        raise ValueError('disk reserve must be finite and nonnegative')
    if not dataset.startswith('s3://'): raise ValueError('S3 dataset URI required')
    bucket,prefix=dataset[5:].rstrip('/').split('/',1)
    root=Path(output).resolve()
    if root.is_relative_to(Path(__file__).resolve().parents[1]): raise ValueError('data must stay outside Git')
    root.mkdir(parents=True,exist_ok=True)
    if access_capsule:
        from spark_cpt.qad_access import SignedS3
        s3=SignedS3(access_capsule)
    else:s3=boto3.client('s3',config=Config(max_pool_connections=max(16,workers*2),read_timeout=180))
    def get(key):
        response=s3.get_object(Bucket=bucket,Key=prefix+'/'+key)
        try:return response['Body'].read()
        finally:response['Body'].close()
    ready=get('READY').decode().strip(); report=json.loads(get('COMPLETE.json'))
    if not report.get('complete') or report['plan_sha256']!=ready: raise ValueError('dataset is not completely released')
    claim_output(root,ready)
    manifest_spec=report['manifest']
    base='s3://'+bucket+'/'+prefix+'/'
    if not manifest_spec['uri'].startswith(base): raise ValueError('manifest outside approved dataset prefix')
    manifest_data=get(manifest_spec['uri'][len(base):])
    if len(manifest_data)!=manifest_spec['bytes'] or hashlib.sha256(manifest_data).hexdigest()!=manifest_spec['sha256']:
        raise ValueError('release manifest checksum differs')
    manifest=json.loads(manifest_data)
    if manifest['plan_sha256']!=ready: raise ValueError('release manifest identity differs')
    assets={}
    for name,spec in manifest.get('assets',{}).items():
        if name not in ('tokenizer','template') or not spec['uri'].startswith(base):
            raise ValueError('unapproved release asset')
        if name=='tokenizer' and spec['sha256']!=manifest['tokenizer_sha256']:
            raise ValueError('release tokenizer asset identity differs')
        target=root/'assets'/('tokenizer.json' if name=='tokenizer' else 'chat_template.jinja')
        download(s3,bucket,spec['uri'][5:].split('/',1)[1],spec,target)
        assets[name]=str(target)
    if set(report['receipt_prefixes'])!={'train','validation'}: raise ValueError('train and validation receipts required')
    sets={}; jobs=[]; targets={}
    def read_receipt(key):
        response=s3.get_object(Bucket=bucket,Key=key)
        try: return key,response['Body'].read()
        finally: response['Body'].close()
    for split,relative in report['receipt_prefixes'].items():
        keys=[o['Key'] for page in s3.get_paginator('list_objects_v2').paginate(Bucket=bucket,Prefix=prefix+'/'+relative)
              for o in page.get('Contents',[]) if o['Key'].endswith('.json')]
        if not keys: raise ValueError('released receipts missing: '+split)
        entries=[]; folder=root/split/'receipts'; folder.mkdir(parents=True,exist_ok=True)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            fetched=list(pool.map(read_receipt,sorted(keys)))
        for key,data in fetched:
            receipt=json.loads(data)
            if (receipt.get('token_contract')!=CONTRACT or receipt['sequence_length']!=report['sequence_length']
                    or receipt['index_offsets_bind_to_sha256']!=receipt['index']['sha256']):
                raise ValueError('receipt does not follow the selected Spark contract')
            entries.append(receipt)
            (folder/key.rsplit('/',1)[-1]).write_bytes(data)
            for field in ('payload','index','index_offsets'):
                spec=receipt[field]; source,target=location(spec['uri'],bucket,prefix,root,split)
                if target in targets and targets[target]!=spec: raise ValueError('artifact path collision')
                if target not in targets: jobs.append((source,spec,target)); targets[target]=spec
        sets[split]=entries
    audit=validate(sets['train'],manifest['budgets'],manifest['tokenizer_sha256'],manifest['exclusions_sha256'])
    needed=sum(spec['bytes'] for _,spec,target in jobs if not target.exists()
               or target.stat().st_size!=spec['bytes'] or file_sha(target)!=spec['sha256'])
    free=shutil.disk_usage(root).free
    if not metadata_only:
        if free-needed < reserve_gib*(1<<30):
            raise ValueError(f'download needs {needed} bytes plus {reserve_gib} GiB reserve; only {free} bytes free')
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for _ in pool.map(lambda job:download(s3,bucket,*job),jobs): pass
    result=dict(schema='spark_qad_materialization_v1',dataset=dataset,plan_sha256=ready,
        metadata_only=metadata_only,scored_targets=audit['scored_targets'],download_bytes=needed,
        train=dict(receipts=str(root/'train/receipts'),root=str(root/'train')),
        validation=dict(receipts=str(root/'validation/receipts'),root=str(root/'validation')),
        source_to_bucket=manifest['source_to_bucket'],bucket_shares=manifest['bucket_shares'],
        assets=assets,
        tokenizer_sha256=manifest['tokenizer_sha256'],native_gpu_qualified=False,training_launched=False)
    (root/'materialization.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--dataset',required=True); p.add_argument('--out',required=True)
    p.add_argument('--reserve-gib',type=float,default=440); p.add_argument('--workers',type=int,default=8)
    p.add_argument('--access-capsule')
    p.add_argument('--metadata-only',action='store_true'); a=p.parse_args()
    print(json.dumps(materialize(a.dataset,a.out,reserve_gib=a.reserve_gib,workers=a.workers,
        metadata_only=a.metadata_only,access_capsule=a.access_capsule),indent=2))
