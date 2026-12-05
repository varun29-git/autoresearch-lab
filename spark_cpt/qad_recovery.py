"""Verified off-host QAD recovery using narrowly scoped S3 URLs.

Exact checkpoints are split into objects smaller than S3's single-PUT limit.
Two rotating slots and a separate selected-best slot commit their manifest last.
No AWS account credentials, VM provisioning, or GPU operations are needed.
"""
import argparse
from datetime import datetime,timezone
import gzip
import hashlib
import json
import os
from pathlib import Path
import time


def capsule(path):
    with gzip.open(path,'rt') as handle:spec=json.load(handle)
    if spec.get('schema')!='spark_qad_recovery_access_v1':raise ValueError('invalid recovery capsule')
    if datetime.fromisoformat(spec['expires_at_utc'])<=datetime.now(timezone.utc):raise ValueError('recovery access expired')
    return spec


class Window:
    def __init__(self,handle,length,*digests):self.handle=handle;self.length=length;self.position=0;self.digests=digests
    def __len__(self):return self.length
    def tell(self):return self.position
    def read(self,size=-1):
        remaining=self.length-self.position
        if not remaining:return b''
        block=self.handle.read(remaining if size<0 else min(size,remaining));self.position+=len(block)
        for digest in self.digests:digest.update(block)
        return block


def request(method,url,**kwargs):
    import requests
    try:response=requests.request(method,url,timeout=(30,600),**kwargs)
    except requests.RequestException:raise RuntimeError('scoped recovery transport failed') from None
    if response.status_code!=200:
        status=response.status_code;response.close();raise RuntimeError(f'recovery {method} failed ({status})')
    return response


def publish(path,slot,access,*,chunk_bytes=4<<30,step=None):
    if slot not in ('slot-0','slot-1','best'):raise ValueError('invalid recovery slot')
    if not 0<chunk_bytes<=4<<30:raise ValueError('recovery chunks must fit a single S3 PUT')
    spec=capsule(access);objects=spec['objects'];whole=hashlib.sha256();parts=[]
    path=Path(path)
    with path.open('rb') as source:
        stat=os.fstat(source.fileno());number=0
        if stat.st_size<=0:raise ValueError('empty recovery file')
        while source.tell()<stat.st_size:
            name=f'{slot}/part-{number:02d}.bin'
            if name not in objects:raise ValueError('checkpoint exceeds reserved recovery slots')
            size=min(chunk_bytes,stat.st_size-source.tell());digest=hashlib.sha256();window=Window(source,size,digest,whole)
            response=request('PUT',objects[name]['put'],data=window,headers={'Content-Length':str(size)});response.close()
            if window.position!=size:raise ValueError('incomplete checkpoint upload')
            expected=digest.hexdigest();check=hashlib.sha256();count=0
            response=request('GET',objects[name]['get'],stream=True)
            try:
                for block in response.iter_content(8<<20):check.update(block);count+=len(block)
            finally:response.close()
            if count!=size or check.hexdigest()!=expected:raise ValueError('off-host recovery checksum differs')
            parts.append(dict(name=name,bytes=size,sha256=expected));number+=1
        final=os.fstat(source.fileno())
        if (stat.st_size,stat.st_mtime_ns)!=(final.st_size,final.st_mtime_ns):raise ValueError('checkpoint changed during backup')
    manifest=dict(schema='spark_qad_exact_chunk_backup_v1',slot=slot,step=step,bytes=stat.st_size,
        sha256=whole.hexdigest(),parts=parts,source_name=path.name,
        source_inode=stat.st_ino,source_mtime_ns=stat.st_mtime_ns,
        committed_at_utc=datetime.now(timezone.utc).isoformat(),independent_readback_verified=True)
    data=(json.dumps(manifest,sort_keys=True)+'\n').encode();name=slot+'/manifest.json'
    response=request('PUT',objects[name]['put'],data=data);response.close()
    response=request('GET',objects[name]['get'])
    try:
        if response.content!=data:raise ValueError('recovery commit manifest differs')
    finally:response.close()
    return manifest


def recover(slot,access,destination):
    spec=capsule(access);objects=spec['objects'];response=request('GET',objects[slot+'/manifest.json']['get'])
    try:manifest=response.json()
    finally:response.close()
    if manifest.get('schema')!='spark_qad_exact_chunk_backup_v1' or manifest['slot']!=slot:
        raise ValueError('invalid recovery commit manifest')
    destination=Path(destination);destination.parent.mkdir(parents=True,exist_ok=True)
    temporary=destination.with_name(destination.name+'.recovering');whole=hashlib.sha256();total=0
    try:
        with temporary.open('wb') as target:
            for i,part in enumerate(manifest['parts']):
                if part['name']!=f'{slot}/part-{i:02d}.bin':raise ValueError('invalid recovery object ordering')
                response=request('GET',objects[part['name']]['get'],stream=True);digest=hashlib.sha256();count=0
                try:
                    for block in response.iter_content(8<<20):
                        target.write(block);digest.update(block);whole.update(block);count+=len(block);total+=len(block)
                finally:response.close()
                if count!=part['bytes'] or digest.hexdigest()!=part['sha256']:raise ValueError('recovery part checksum differs')
            target.flush();os.fsync(target.fileno())
        if total!=manifest['bytes'] or whole.hexdigest()!=manifest['sha256']:raise ValueError('recovery whole-file checksum differs')
        os.replace(temporary,destination)
    finally:temporary.unlink(missing_ok=True)
    return manifest


def watch(output,access,*,once=False):
    root=Path(output);state_path=root/'offsite-recovery.json'
    state=json.loads(state_path.read_text()) if state_path.exists() else dict(generation=0,mirrored={})
    while True:
        backup_controls(root,access)
        checkpoints=sorted(root.glob('ckpt-????????.pt'));items=[]
        if checkpoints:items.append(('latest',checkpoints[-1],int(checkpoints[-1].stem.split('-')[-1])))
        best=root/'best-balanced-training-state.pt'
        if best.exists():items.append(('best',best,None))
        for kind,path,step in items:
            try:stat=path.stat()
            except FileNotFoundError:continue
            binding=[stat.st_ino,stat.st_size,stat.st_mtime_ns]
            if state['mirrored'].get(kind,{}).get('binding')==binding:continue
            slot='best' if kind=='best' else 'slot-'+str(state['generation']%2)
            manifest=publish(path,slot,access,step=step)
            state['mirrored'][kind]=dict(binding=binding,manifest=manifest)
            if kind=='latest':state['generation']+=1
            temporary=state_path.with_suffix('.tmp');temporary.write_text(json.dumps(state,indent=2)+'\n');os.replace(temporary,state_path)
            print(json.dumps(dict(event='offsite_checkpoint_verified',slot=slot,step=step,bytes=manifest['bytes'],sha256=manifest['sha256'])),flush=True)
        if once:return state
        time.sleep(10)


CONTROL_FILES=('campaign.json','active-config.json','runtime.json','PILOT.json',
    'admission/config.json','admission/data-admission.json','admission/validation-plan.json',
    'admission/preparation.json','run/contract.json','run/native-admission.json')


def backup_controls(output,access):
    """Keep resume contracts and admission proofs with the exact checkpoint."""
    root=Path(output).parent;files={}
    names=list(CONTROL_FILES)
    names += [str(p.relative_to(root)) for p in (root/'admission/validation-receipts').glob('*.json')]
    for name in names:
        path=root/name
        if path.exists():files[name]=path.read_text()
    body=json.dumps(dict(schema='spark_qad_recovery_controls_v1',root=str(root),files=files),sort_keys=True).encode()
    if len(body)>16<<20:raise ValueError('recovery controls exceed metadata bound')
    digest=hashlib.sha256(body).hexdigest();marker=Path(output)/'offsite-controls.sha256'
    if marker.exists() and marker.read_text()==digest:return
    urls=capsule(access)['objects']['controls.json']
    response=request('PUT',urls['put'],data=body);response.close()
    response=request('GET',urls['get'])
    try:
        if response.content!=body:raise ValueError('off-host control readback differs')
    finally:response.close()
    marker.write_text(digest)


def restore_campaign(root,access):
    """Restore the newest valid rotating checkpoint and its original path contract."""
    root=Path(root).resolve();objects=capsule(access)['objects']
    response=request('GET',objects['controls.json']['get'])
    try:controls=response.json()
    finally:response.close()
    if controls.get('schema')!='spark_qad_recovery_controls_v1' or controls['root']!=str(root):
        raise ValueError('exact recovery requires the original absolute campaign path')
    if list((root/'run').glob('ckpt-????????.pt')):raise ValueError('existing checkpoints; resume without restoring')
    candidates=[]
    for slot in ('slot-0','slot-1'):
        try:
            response=request('GET',objects[slot+'/manifest.json']['get'])
            try:manifest=response.json()
            finally:response.close()
            candidates.append((manifest['step'],slot))
        except (RuntimeError,ValueError,KeyError):continue
    restored=None
    for step,slot in sorted(candidates,reverse=True):
        try:restored=recover(slot,access,root/'run'/f'ckpt-{step:08d}.pt');break
        except (RuntimeError,ValueError):continue
    if restored is None:raise ValueError('no complete independently verified recovery slot')
    recover('best',access,root/'run/best-balanced-training-state.pt')
    allowed=set(CONTROL_FILES)
    for name,body in controls['files'].items():
        path=Path(name)
        if name not in allowed and not (str(path.parent)=='admission/validation-receipts' and path.suffix=='.json'):
            raise ValueError('unexpected recovery control path')
        target=root/path;target.parent.mkdir(parents=True,exist_ok=True);target.write_text(body)
    return restored


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output');p.add_argument('--access',required=True)
    p.add_argument('--once',action='store_true');p.add_argument('--recover',choices=['slot-0','slot-1','best']);p.add_argument('--destination')
    a=p.parse_args()
    if a.recover:
        if not a.destination:p.error('--destination required for recovery')
        print(json.dumps(recover(a.recover,a.access,a.destination)))
    else:
        if not a.output:p.error('--output required for backup')
        watch(a.output,a.access,once=a.once)
