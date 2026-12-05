"""CPU-only catalog of original SFT view identities; no token payload download."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import time

import orjson

from spark_cpt.qad_shard import original_family


def build(config):
    import boto3
    from botocore.config import Config
    from botocore.exceptions import BotoCoreError
    s3=boto3.client('s3',region_name=config['region'],config=Config(max_pool_connections=24,read_timeout=180,retries={'max_attempts':8,'mode':'standard'}))
    root=Path(config['work']); root.mkdir(parents=True,exist_ok=True)
    bucket=config['bucket']
    keys=[o['Key'] for p in s3.get_paginator('list_objects_v2').paginate(Bucket=bucket,Prefix=config['old_pack_prefix'])
          for o in p.get('Contents',[]) if '/receipts/' in o['Key'] and o['Key'].endswith('.json')]
    if not keys: raise ValueError('original SFT receipts missing')
    def scan(key):
        receipt=orjson.loads(s3.get_object(Bucket=bucket,Key=key)['Body'].read())
        if receipt['tokenizer_sha256'] != config['tokenizer_sha256']:
            raise ValueError('original pack uses a different tokenizer')
        spec=receipt['index']; uri=spec['uri']
        if uri.startswith('s3://'):
            b,k=uri[5:].split('/',1)
            if b != bucket: raise ValueError('unexpected source bucket')
        else:
            stage=key.split('/receipts/')[0]
            k=stage+'/shards/'+uri.rsplit('/',1)[-1]
        for attempt in range(4):
            try:
                response=s3.get_object(Bucket=bucket,Key=k)
                try: data=response['Body'].read()
                finally: response['Body'].close()
                break
            except (BotoCoreError, OSError, TimeoutError):
                if attempt==3: raise
                time.sleep(2**attempt)
        if len(data) != spec['bytes'] or hashlib.sha256(data).hexdigest() != spec['sha256']:
            raise ValueError('old selected-family metadata checksum mismatch: '+k)
        english=set(); native=0
        for line in data.splitlines():
            descriptor=orjson.loads(line)
            for segment in descriptor['segments']:
                doc=segment['document']
                if doc['lang']=='en': english.add(original_family(doc['id']))
                else: native+=1
        return dict(key=key,receipt=receipt,index_key=k,index_etag=response['ETag']),english,native
    families=set(); receipts=[]; native_views=0
    with ThreadPoolExecutor(max_workers=config.get('catalog_threads',8)) as pool:
        for i,(entry,found,native) in enumerate(pool.map(scan,keys),1):
            families.update(found); receipts.append(entry); native_views+=native
            if i%50==0:
                print(json.dumps(dict(event='old_catalog',receipts=i,total=len(keys),english_family_keys=len(families))),flush=True)
    with gzip.open(root/'old-english-families.txt.gz','wt') as handle:
        for family in sorted(families): handle.write(family+'\n')
    with gzip.open(root/'old-receipts.json.gz','wt') as handle: json.dump(receipts,handle)
    result=dict(complete=True,receipts=len(receipts),english_family_keys=len(families),native_catalog_views=native_views,
                tokenizer_sha256=config['tokenizer_sha256'],identity_basis='original selected SFT catalog, not exact later OPD exposure',
                original_metadata_checksums_verified=True)
    (root/'old-catalog-summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--config',required=True)
    build(json.loads(Path(p.parse_args().config).read_text()))
