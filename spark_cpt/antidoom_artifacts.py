"""Scoped, independently verified backups for AntiDoom workers.

The capability file is private run configuration and must never be committed.
Only complete JSONL prefixes are published while a writer is active.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import time
import urllib.error
import urllib.request


class Objects:
    def __init__(self,path):self.spec=json.loads(Path(path).read_text())
    def get(self,key,optional=False):
        try:
            with urllib.request.urlopen(self.spec[key]['get'],timeout=180) as r:return r.read()
        except urllib.error.HTTPError as e:
            if optional and e.code in (403,404):return None
            raise RuntimeError(f'object GET failed: {key}; HTTP {e.code}') from None
    def put(self,key,data):
        req=urllib.request.Request(self.spec[key]['put'],data=data,method='PUT',headers={'Content-Length':str(len(data))})
        with urllib.request.urlopen(req,timeout=300) as r:
            if r.status!=200:raise RuntimeError(f'object PUT failed: {key}')
        actual=self.get(key)
        h=hashlib.sha256(data).hexdigest()
        if hashlib.sha256(actual).hexdigest()!=h:raise ValueError(f'object readback mismatch: {key}')
        return h


def publish(args):
    obj=Objects(args.access);root=Path(args.root);seen={};last_pairs=0;last_success=time.monotonic()
    while True:
        done=(root/'DONE.json').exists()
        for name in ['PROGRESS.json','DONE.json','pairs.jsonl']:
            p=root/name
            if not p.exists():continue
            sig=(p.stat().st_size,p.stat().st_mtime_ns)
            if seen.get(name)==sig:continue
            if name=='pairs.jsonl' and not done and time.monotonic()-last_pairs<90:continue
            try:
                data=p.read_bytes()
                if name.endswith('.jsonl') and not data.endswith(b'\n'):
                    data=data[:data.rfind(b'\n')+1]
                h=obj.put(args.prefix+'/'+name,data);seen[name]=sig;last_success=time.monotonic()
                if name=='pairs.jsonl':last_pairs=time.monotonic()
                print(json.dumps(dict(file=name,bytes=len(data),sha256=h,verified=True)),flush=True)
            except Exception as e:
                print(json.dumps(dict(file=name,backup_error=type(e).__name__)),flush=True)
        if time.monotonic()-last_success>900:
            (root/'STOP').touch();raise RuntimeError('backups unavailable for 15 minutes; stopped collection')
        if done:
            required=[n for n in ['pairs.jsonl','DONE.json'] if (root/n).exists()]
            if all(n in seen for n in required):
                p=root/'generations.jsonl'
                if p.exists():obj.put(args.prefix+'/generations.jsonl',p.read_bytes())
                (root/'BACKUP-VERIFIED.json').write_text(json.dumps(dict(files=list(seen),complete=True))+'\n')
                return
        time.sleep(20)


def main():
    p=argparse.ArgumentParser();p.add_argument('--access',required=True);p.add_argument('--root',required=True);p.add_argument('--prefix',required=True)
    publish(p.parse_args())


if __name__=='__main__':main()
