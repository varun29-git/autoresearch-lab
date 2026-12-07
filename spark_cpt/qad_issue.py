"""Refresh seven-day narrowly scoped access for a prepared external QAD bundle.

Run on the CPU preparation workstation with its existing AWS identity. Account
credentials are never copied into the bundle, image, or training allocation.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timedelta,timezone
import gzip
import json
from pathlib import Path

from spark_cpt.data import file_sha


def issue(root,seconds=604800):
    import boto3
    from botocore.config import Config
    if not 60<=seconds<=604800:raise ValueError('S3 scoped access must be at most seven days')
    root=Path(root);config=json.loads((root/'campaign.json').read_text())
    s3=boto3.client('s3',region_name='us-east-1',config=Config(signature_version='s3v4',request_checksum_calculation='when_required'))
    session=boto3.Session();credentials=session.get_credentials();expiry=getattr(credentials,'_expiry_time',None)
    end=datetime.now(timezone.utc)+timedelta(seconds=seconds)
    if expiry is not None and expiry<end:raise ValueError('AWS session expires before requested scoped access; use the existing long-lived preparation identity')
    bucket=config['dataset'][5:].split('/',1)[0];prefix=config['dataset'][5:].split('/',1)[1].rstrip('/')
    keys={prefix+'/READY',prefix+'/COMPLETE.json'}
    def get(key):
        response=s3.get_object(Bucket=bucket,Key=key)
        try:return json.loads(response['Body'].read())
        finally:response['Body'].close()
    complete=get(prefix+'/COMPLETE.json');keys.add(complete['manifest']['uri'][5:].split('/',1)[1])
    manifest=get(complete['manifest']['uri'][5:].split('/',1)[1])
    for spec in manifest['assets'].values():keys.add(spec['uri'][5:].split('/',1)[1])
    for relative in complete['receipt_prefixes'].values():
        receipt_keys=[obj['Key'] for page in s3.get_paginator('list_objects_v2').paginate(Bucket=bucket,Prefix=prefix+'/'+relative)
                      for obj in page.get('Contents',[]) if obj['Key'].endswith('.json')]
        with ThreadPoolExecutor(max_workers=12) as pool:receipts=list(pool.map(get,receipt_keys))
        for key,receipt in zip(receipt_keys,receipts):
            keys.add(key)
            for field in ('payload','index','index_offsets'):keys.add(receipt[field]['uri'][5:].split('/',1)[1])
    for category in ('teacher','development_validation','native_template','benchmark'):
        if config[category].get('local_only'):continue
        for relative,spec in config[category]['files'].items():
            if spec.get('local_only'):
                if file_sha(root/config[category]['directory']/relative)!=spec['sha256']:
                    raise ValueError('local prepared artifact checksum differs: '+relative)
                continue
            other,key=spec['uri'][5:].split('/',1)
            if other!=bucket:raise ValueError('prepared artifact belongs to another bucket')
            keys.add(key)
    def signed(method,key):return s3.generate_presigned_url(method,Params=dict(Bucket=bucket,Key=key),ExpiresIn=seconds)
    read=dict(schema='spark_qad_read_access_v1',bucket=bucket,expires_at_utc=end.isoformat(),
              objects={key:dict(get=signed('get_object',key)) for key in sorted(keys)})
    recovery_keys=['controls.json']
    for slot in ('slot-0','slot-1','best'):
        recovery_keys += [slot+'/manifest.json',*(f'{slot}/part-{i:02d}.bin' for i in range(8))]
    recovery=dict(schema='spark_qad_recovery_access_v1',expires_at_utc=end.isoformat(),
        objects={key:dict(get=signed('get_object',config['recovery_prefix']+'/'+key),
                          put=signed('put_object',config['recovery_prefix']+'/'+key)) for key in recovery_keys})
    directory=root/'private';directory.mkdir(mode=0o700,exist_ok=True);directory.chmod(0o700)
    for name,spec in [('read-access.json.gz',read),('recovery-access.json.gz',recovery)]:
        path=directory/name
        with gzip.open(path,'wt') as handle:json.dump(spec,handle)
        path.chmod(0o600)
    result=dict(expires_at_utc=end.isoformat(),read_objects=len(keys),recovery_objects=len(recovery_keys),account_credentials_copied=False)
    (root/'access-status.json').write_text(json.dumps(result,indent=2)+'\n');return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--seconds',type=int,default=604800)
    a=p.parse_args();print(json.dumps(issue(a.root,a.seconds),indent=2))
