"""Read-only, dataset-scoped S3 access without copying account credentials."""
from datetime import datetime,timezone
import gzip
import io
import json
from pathlib import Path
import threading
from urllib.parse import urlparse


class Body:
    def __init__(self,response):self.response=response
    def read(self):return self.response.content
    def iter_chunks(self,chunk_size):yield from self.response.iter_content(chunk_size)
    def close(self):self.response.close()


class SignedS3:
    """Small read-only implementation of the boto3 methods used by materialize."""
    def __init__(self,path):
        path=Path(path)
        if path.suffix=='.gz':
            with gzip.open(path,'rt') as handle:self.spec=json.load(handle)
        else:self.spec=json.loads(path.read_text())
        if self.spec.get('schema')!='spark_qad_read_access_v1':raise ValueError('unrecognized read-access capsule')
        expiry=datetime.fromisoformat(self.spec['expires_at_utc'].replace('Z','+00:00'))
        if expiry<=datetime.now(timezone.utc):raise ValueError('read access expired; refresh the scoped capsule')
        self.objects=self.spec['objects'];self.local=threading.local()

    def get_object(self,*,Bucket,Key,**kwargs):
        import requests
        if kwargs or Bucket!=self.spec['bucket'] or Key not in self.objects:
            raise ValueError('read outside approved artifact inventory')
        url=self.objects[Key]['get'];parsed=urlparse(url)
        if parsed.scheme!='https' or not parsed.hostname.endswith('.amazonaws.com'):
            raise ValueError('artifact URL is not an approved S3 HTTPS endpoint')
        if not hasattr(self.local,'session'):self.local.session=requests.Session()
        try:response=self.local.session.get(url,stream=True,timeout=(30,300))
        except requests.RequestException:raise RuntimeError('scoped S3 transport failed: '+Key) from None
        if response.status_code!=200:
            response.close();raise RuntimeError(f'scoped S3 read failed ({response.status_code}): '+Key)
        return {'Body':Body(response)}

    def get_paginator(self,name):
        if name!='list_objects_v2':raise ValueError('only approved artifact listing is available')
        parent=self
        class Paginator:
            def paginate(self,*,Bucket,Prefix):
                if Bucket!=parent.spec['bucket']:raise ValueError('bucket outside artifact inventory')
                yield {'Contents':[{'Key':key} for key in sorted(parent.objects) if key.startswith(Prefix)]}
        return Paginator()
