"""Complete uploaded archive objects and independently verify their checksums.

Run on the trusted control host. This emits a credential-free verified-object
manifest; it never deletes local source files itself.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
from pathlib import Path


def main():
    p=argparse.ArgumentParser()
    for n in ('plan','uploaded','output','profile'):p.add_argument('--'+n,required=True)
    a=p.parse_args()
    import boto3
    from botocore.config import Config
    from botocore.exceptions import ClientError
    plan=json.loads(Path(a.plan).read_text());uploaded=json.loads(Path(a.uploaded).read_text())
    out=Path(a.output);verified=json.loads(out.read_text()) if out.exists() else {'files':[]}
    client=boto3.Session(profile_name=a.profile,region_name='us-east-1').client('s3',config=Config(signature_version='s3v4'))
    by_path={r['path']:r for r in plan['files']};seen={r['path'] for r in verified['files']}
    for done in uploaded['files']:
        row=by_path[done['path']]
        if row['path'] in seen:continue
        parts=sorted(done['parts'],key=lambda r:r['PartNumber'])
        if (done['upload_id']!=row['upload_id'] or done['bucket']!=row['bucket'] or done['key']!=row['key']
                or [p['PartNumber'] for p in parts]!=list(range(1,len(row['parts'])+1))
                or any(p['ChecksumSHA256']!=wanted['sha256'] for p,wanted in zip(parts,row['parts']))):
            raise ValueError('uploaded part receipt does not match the frozen plan')
        expected=base64.b64encode(hashlib.sha256(b''.join(base64.b64decode(r['sha256']) for r in row['parts'])).digest()).decode()+'-'+str(len(parts))
        try:head=client.head_object(Bucket=row['bucket'],Key=row['key'],ChecksumMode='ENABLED')
        except ClientError as error:
            if error.response['Error']['Code'] not in ('404','NoSuchKey'):raise
            client.complete_multipart_upload(Bucket=row['bucket'],Key=row['key'],UploadId=row['upload_id'],MultipartUpload={'Parts':parts})
            head=client.head_object(Bucket=row['bucket'],Key=row['key'],ChecksumMode='ENABLED')
        if (head['ContentLength']!=row['bytes'] or head.get('ChecksumSHA256')!=expected
                or head.get('Metadata',{}).get('source-sha256')!=row['sha256']):
            raise ValueError('independent S3 object checksum or source identity differs')
        verified['files'].append({k:row[k] for k in ('path','bucket','key','bytes','signature','sha256')} |
            dict(s3_verified=True,s3_checksum_sha256=expected))
        temporary=out.with_suffix('.tmp');temporary.write_text(json.dumps(verified,indent=2)+'\n');temporary.replace(out)
        print(json.dumps(dict(event='s3_object_verified',file=Path(row['path']).name,bytes=row['bytes'])),flush=True)
    print(json.dumps(dict(verified_files=len(verified['files']),verified_bytes=sum(r['bytes'] for r in verified['files']))))


if __name__=='__main__':main()
