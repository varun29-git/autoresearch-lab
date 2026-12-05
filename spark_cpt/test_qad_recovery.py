import gzip
import json
from datetime import datetime,timedelta,timezone

import pytest

from spark_cpt import qad_recovery as recovery
from spark_cpt.qad_access import SignedS3


def memory_store(tmp_path,monkeypatch):
    objects={};urls={}
    for slot in ('slot-0','slot-1','best'):
        for name in [*(f'part-{i:02d}.bin' for i in range(8)),'manifest.json']:
            key=slot+'/'+name;urls[key]=dict(put=key,get=key)
    urls['controls.json']=dict(put='controls.json',get='controls.json')
    path=tmp_path/'access.json.gz'
    with gzip.open(path,'wt') as handle:json.dump(dict(schema='spark_qad_recovery_access_v1',
        expires_at_utc=(datetime.now(timezone.utc)+timedelta(days=1)).isoformat(),objects=urls),handle)
    class Response:
        def __init__(self,data):self.content=data
        def close(self):pass
        def json(self):return json.loads(self.content)
        def iter_content(self,n):
            for i in range(0,len(self.content),n):yield self.content[i:i+n]
    def request(method,url,**kwargs):
        if method=='PUT':
            data=kwargs['data']
            if isinstance(data,recovery.Window):
                blocks=[]
                while True:
                    chunk=data.read(3)
                    if not chunk:break
                    blocks.append(chunk)
                data=b''.join(blocks)
            objects[url]=data;return Response(b'')
        if url not in objects:raise RuntimeError('missing object')
        return Response(objects[url])
    monkeypatch.setattr(recovery,'request',request)
    return path,objects


def test_chunked_roundtrip_and_corruption_preserve_existing_destination(tmp_path,monkeypatch):
    access,objects=memory_store(tmp_path,monkeypatch)
    source=tmp_path/'checkpoint.pt';source.write_bytes(bytes(range(100)))
    manifest=recovery.publish(source,'slot-0',access,chunk_bytes=17,step=12)
    assert len(manifest['parts'])==6 and manifest['independent_readback_verified']
    destination=tmp_path/'recovered.pt';recovery.recover('slot-0',access,destination)
    assert source.read_bytes()==destination.read_bytes()
    objects['slot-0/part-03.bin']=b'bad'
    with pytest.raises(ValueError,match='checksum'):recovery.recover('slot-0',access,destination)
    assert destination.read_bytes()==source.read_bytes()
    assert not destination.with_name('recovered.pt.recovering').exists()


def test_exact_campaign_recovery_restores_controls_and_best(tmp_path,monkeypatch):
    access,_=memory_store(tmp_path,monkeypatch)
    root=tmp_path/'campaign';out=root/'run';out.mkdir(parents=True)
    (root/'campaign.json').write_text('{"version":1}')
    checkpoint=out/'ckpt-00000002.pt';checkpoint.write_bytes(b'exact optimizer RNG model')
    best=out/'best-balanced-training-state.pt';best.write_bytes(b'preserved best')
    recovery.publish(checkpoint,'slot-0',access,step=2);recovery.publish(best,'best',access)
    recovery.backup_controls(out,access)
    checkpoint.unlink();best.unlink();(root/'campaign.json').unlink()
    restored=recovery.restore_campaign(root,access)
    assert restored['step']==2 and checkpoint.read_bytes()==b'exact optimizer RNG model'
    assert best.read_bytes()==b'preserved best'
    assert json.loads((root/'campaign.json').read_text())=={'version':1}


def test_signed_reads_fail_closed_without_leaking_bearer_url(tmp_path,monkeypatch):
    import requests
    path=tmp_path/'read.json';path.write_text(json.dumps(dict(schema='spark_qad_read_access_v1',bucket='owned',
        expires_at_utc=(datetime.now(timezone.utc)+timedelta(days=1)).isoformat(),
        objects={'allowed':dict(get='https://owned.s3.amazonaws.com/allowed?secret=DO_NOT_PRINT')})))
    reader=SignedS3(path)
    with pytest.raises(ValueError):reader.get_object(Bucket='owned',Key='other')
    def failure(*args,**kwargs):raise requests.ConnectionError('DO_NOT_PRINT')
    monkeypatch.setattr(requests.Session,'get',failure)
    with pytest.raises(RuntimeError) as result:reader.get_object(Bucket='owned',Key='allowed')
    assert 'DO_NOT_PRINT' not in str(result.value)
