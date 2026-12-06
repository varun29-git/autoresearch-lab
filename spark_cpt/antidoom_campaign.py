"""Bounded AntiDoom collection, repair candidates and independent release gate.

Run configs/capabilities/data are external. Workers only act on a sealed,
checksum-bound request and only stop mining processes belonging to this run.
The controller never changes another campaign's process or cloud instance.
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import tarfile
import time

from spark_cpt.antidoom_artifacts import Objects
from spark_cpt.antidoom_repair import fingerprint,load_rows,sha,unique_pairs,valid_pair,write
from spark_cpt.antidoom_eval import gate

PY='/opt/ad/bin/python'


def environment():
    env=os.environ.copy();env.update(PYTHONPATH='/data/antidoom_v2/source:/opt/antidoom/src',
        PATH='/opt/ad/bin:/usr/local/cuda-13.0/bin:'+env.get('PATH',''),CUDA_HOME='/usr/local/cuda-13.0',
        CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',HF_HOME='/data/hf',MAX_JOBS='2')
    return env


def job(command,log,timeout=3600):
    Path(log).parent.mkdir(parents=True,exist_ok=True)
    with Path(log).open('w') as f:
        subprocess.run(command,stdout=f,stderr=subprocess.STDOUT,env=environment(),check=True,timeout=timeout)


def start(command,log):
    f=Path(log).open('w')
    proc=subprocess.Popen(command,stdout=f,stderr=subprocess.STDOUT,env=environment(),start_new_session=True)
    f.close();return proc


def stop(proc):
    if proc is None or proc.poll() is not None:return
    proc.send_signal(signal.SIGINT)
    try:proc.wait(timeout=90)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid,signal.SIGTERM)
        try:proc.wait(timeout=30)
        except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()


def sealed_rows(path,rows):
    path=Path(path);tmp=path.with_suffix('.tmp')
    with tmp.open('w') as f:
        for r in rows:f.write(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n')
        f.flush();os.fsync(f.fileno())
    tmp.replace(path);return sha(path)


def export(obj,prefix,folder):
    folder=Path(folder);receipt=json.loads((folder/'DONE.json').read_text())
    previous=obj.get(prefix+'/DONE.json',optional=True)
    if previous:
        previous=json.loads(previous)
        if previous.get('complete') and previous.get('model_sha256')==receipt['model_sha256'] and previous.get('archive_sha256'):
            return previous  # Already uploaded and independently read back.
    archive=folder.with_suffix('.tar.gz')
    subprocess.run(['tar','-I','pigz -p 2 -1','-cf',str(archive),'-C',str(folder),
                    'model','DONE.json','TRAINING.json'],check=True)
    receipt['archive_sha256']=obj.put_file(prefix+'/model.tar.gz',archive)
    obj.put(prefix+'/DONE.json',json.dumps(receipt).encode())
    return receipt


def worker(c):
    root=Path(c['root']);i=c['worker'];obj=Objects(c['access']);out=root/f'worker-{i}'
    out.mkdir(parents=True,exist_ok=True);proc=None;backup=None;adopt=c.get('adopt_unit')
    request=None
    try:
        if not adopt:
            command=[PY,'-u','-m','spark_cpt.antidoom_mine','mine','--model',c['model'],
                '--model-sha256',c['model_sha256'],'--output',str(out),'--worker',str(i),
                '--workers',str(c['workers']),'--target','6000','--cap',str(c.get('mining_cap',16384))]
            proc=start(command,root/'miner.log')
            backup=start([PY,'-u','-m','spark_cpt.antidoom_artifacts','--access',c['access'],
                '--root',str(out),'--prefix',f'worker-{i}'],root/'backup.log')
        while time.time()<c['deadline']:
            data=obj.get('CONTROL.json',optional=True)
            if data:
                control=json.loads(data)
                if control.get('phase')=='fit_variants':request=control;break
                if control.get('phase')=='stop':break
            if proc is not None and proc.poll() is not None and not (out/'DONE.json').exists():
                raise RuntimeError('mining process failed; inspect miner log')
            time.sleep(15)
        (out/'STOP').touch()
        if adopt:
            subprocess.run(['systemctl','stop',adopt],check=True,timeout=120)
        else:stop(proc)
        # The sealed cohort already lives in S3; an interrupted collection tail
        # is retained locally and never silently counted as a training record.
        if not (out/'DONE.json').exists():write(out/'DONE.json',dict(complete=False,stopped=True,reason='sealed cohort ready'))
        if backup is not None:
            try:backup.wait(timeout=300)
            except subprocess.TimeoutExpired:stop(backup)
        if not request:
            if c.get('auto_shutdown') and (out/'BACKUP-VERIFIED.json').exists():
                subprocess.run(['shutdown','-h','now'],check=True)
            return
        if request['model_sha256']!=c['model_sha256']:raise ValueError('control/base mismatch')
        path=root/'main-data.jsonl'
        obj.get_file('training/main.jsonl',path,request['data_sha256'])
        variant=request['variants'][str(i)]
        if not 1e-7<=variant['lr']<=2e-5 or not .1<=variant['stop_win']<=.4:raise ValueError('unsafe variant config')
        folder=root/f'variant-{i}'
        write(root/'WORKER-STATE.json',dict(phase='training',variant=variant,data_sha256=request['data_sha256']))
        job([PY,'-u','-m','spark_cpt.antidoom_repair','train','--model',c['model'],
            '--model-sha256',c['model_sha256'],'--data',str(path),'--output',str(folder),
            '--examples','12000','--lr',str(variant['lr']),'--stop-win',str(variant['stop_win'])],root/'train.log',5400)
        receipt=export(obj,f'variant-{i}',folder)
        write(root/'WORKER-DONE.json',dict(complete=True,receipt=receipt))
        if c.get('auto_shutdown'):
            subprocess.run(['shutdown','-h','now'],check=True)
    finally:
        stop(proc)


def summaries(root,folder,model,prompts):
    path=root/folder
    cached=json.loads((path/'SUMMARY.json').read_text()) if (path/'SUMMARY.json').exists() else None
    if cached and (cached.get('prompts_sha256')!=sha(prompts) or cached.get('model_sha256')!=sha(Path(model)/'model.safetensors')):
        raise ValueError('cached validation is bound to different model weights or prompts')
    if cached is None:
        job([PY,'-u','-m','spark_cpt.antidoom_eval','run','--model',str(model),
            '--prompts',str(prompts),'--output',str(path)],root/(folder+'.log'),2400)
    return json.loads((path/'SUMMARY.json').read_text())


def controller(c):
    root=Path(c['root']);obj=Objects(c['access']);late=None
    pilot_name=c.get('pilot_name','pilot');pilot=root/pilot_name
    val=Path(c['validation']);confirm=Path(c['confirmation'])
    eval_rows=load_rows(val)+load_rows(confirm)
    excluded={fingerprint(r['prompt']) for r in eval_rows}
    long_prompts=[' '.join(r['prompt'].casefold().split()).removeprefix('question: ') for r in eval_rows if len(r['prompt'])>=48]
    def clean(rows):
        valid=[]
        for r in rows:
            if r.get('base_sha256')!=c['model_sha256'] or not valid_pair(r,vocab_size=65536):continue
            if r['prompt_fingerprint'] in excluded:continue
            raw=' '.join(r.get('source_prompt','').casefold().split())
            if any(p in raw for p in long_prompts):continue
            valid.append(r)
        return unique_pairs(valid)
    def gather():
        rows=load_rows(root/'legacy/pairs.jsonl')
        if (root/'late/pairs.jsonl').exists():
            # Reader may see an append tail. Only the sealed cohort is handed
            # to training and strict parsing is used for that cohort.
            from spark_cpt.antidoom_mine import read_complete
            rows+=read_complete(root/'late/pairs.jsonl')
        for i in range(c['workers']):
            data=obj.get(f'worker-{i}/pairs.jsonl',optional=True)
            if data:
                for line in data.decode().splitlines():
                    try:rows.append(json.loads(line))
                    except json.JSONDecodeError:raise ValueError('remote snapshot contains partial JSON')
        return clean(rows)
    try:
        obj.put('CONTROL.json',json.dumps(dict(phase='collect',model_sha256=c['model_sha256'])).encode())
        write(root/'CAMPAIGN.json',dict(phase='pilot-and-baseline-validation',updated_utc=time.time()))
        # A pilot is already being trained from corrected legacy labels.
        while subprocess.run(['systemctl','is-active','--quiet',c['pilot_unit']]).returncode==0:time.sleep(15)
        base=summaries(root,'baseline-val',c['model'],val)
        obj.put('BASELINE.json',json.dumps(base).encode())
        candidates=[]
        if (pilot/'DONE.json').exists():
            result=summaries(root,pilot_name+'-val',pilot/'model',val)
            decision=gate(base,result);write(pilot/'VALIDATION.json',decision)
            obj.put(pilot_name+'/VALIDATION.json',json.dumps(decision).encode())
            if decision['passed']:candidates.append(dict(name=pilot_name,model=pilot/'model',summary=result))
            export(obj,pilot_name,pilot)
        # Reuse the old cap failures to find later loops and verified closures.
        late=start([PY,'-u','-m','spark_cpt.antidoom_mine','mine','--model',c['model'],
            '--model-sha256',c['model_sha256'],'--input',c['legacy_generations'],
            '--output',str(root/'late'),'--worker','0','--workers','1','--target','4000'],root/'late.log')
        while time.time()<c['collection_deadline']:
            rows=gather();counts=Counter(r.get('kind') for r in rows)
            state=dict(phase='collect',pairs=len(rows),target=c['pair_target'],kinds=dict(counts),updated_utc=time.time())
            write(root/'CAMPAIGN.json',state);obj.put('STATUS.json',json.dumps(state).encode())
            if len(rows)>=c['pair_target']:break
            time.sleep(60)
        stop(late);late=None
        rows=gather()
        if len(rows)<c['minimum_main_pairs']:raise RuntimeError('insufficient corrected data before collection deadline')
        # All collectors' rollouts remain useful, including collectors started
        # before the positive-selection correction. Seal and relabel centrally
        # so every optimizer sees the exact same published selection policy.
        raw_path=root/'main-raw.jsonl';sealed_rows(raw_path,rows)
        write(root/'CAMPAIGN.json',dict(phase='relabel-before-main-training',input_pairs=len(rows),updated_utc=time.time()))
        job([PY,'-u','-m','spark_cpt.antidoom_mine','relabel','--model',c['model'],
            '--model-sha256',c['model_sha256'],'--input',str(raw_path),
            '--output',str(root/'relabel-final')],root/'relabel-final.log',2400)
        rows=load_rows(root/'relabel-final/pairs.jsonl')
        if len(rows)<c['minimum_main_pairs']:raise RuntimeError('too few pairs after consistent relabeling')
        path=root/'main-data.jsonl';data_sha=sealed_rows(path,rows);obj.put_file('training/main.jsonl',path)
        variants=c['variants']
        control=dict(phase='fit_variants',model_sha256=c['model_sha256'],data_sha256=data_sha,variants=variants)
        obj.put('CONTROL.json',json.dumps(control).encode());write(root/'MAIN-REQUEST.json',control)
        pending=set(range(c['workers']));deadline=time.time()+7200
        while pending and time.time()<deadline:
            ready=[]
            for i in sorted(pending):
                data=obj.get(f'variant-{i}/DONE.json',optional=True)
                if not data:continue
                receipt=json.loads(data);archive=root/f'variant-{i}.tar.gz'
                obj.get_file(f'variant-{i}/model.tar.gz',archive,receipt['archive_sha256'])
                folder=root/f'variant-{i}';folder.mkdir(exist_ok=True)
                with tarfile.open(archive) as tar:tar.extractall(folder,filter='data')
                if sha(folder/'model/model.safetensors')!=receipt['model_sha256']:raise ValueError('candidate weights mismatch')
                result=summaries(root,f'variant-{i}-val',folder/'model',val)
                decision=gate(base,result);write(folder/'VALIDATION.json',decision)
                if decision['passed']:candidates.append(dict(name=f'variant-{i}',model=folder/'model',summary=result))
                ready.append(i)
            pending-=set(ready)
            if pending:time.sleep(30)
        if not candidates:raise RuntimeError('no repair candidate passed the selection gate')
        chosen=sorted(candidates,key=lambda x:(-x['summary']['correct'],x['summary']['capped'],x['summary']['loops']))[0]
        base_final=summaries(root,'baseline-confirm',c['model'],confirm)
        final=summaries(root,'chosen-confirm',chosen['model'],confirm)
        decision=gate(base_final,final)
        report=dict(passed=decision['passed'],selected=chosen['name'],model=str(chosen['model']),
            model_sha256=sha(chosen['model']/'model.safetensors'),selection=chosen['summary'],confirmation=decision,
            scope='Frozen repair/retention gate; no claim of full production benchmarks or guaranteed cure')
        write(root/'release.json',report);obj.put('release.json',json.dumps(report).encode())
        write(root/'CAMPAIGN-DONE.json',dict(complete=True,release_passed=report['passed']))
    finally:stop(late)


def main():
    p=argparse.ArgumentParser();p.add_argument('role',choices=['worker','controller']);p.add_argument('--config',required=True)
    args=p.parse_args();c=json.loads(Path(args.config).read_text())
    try:globals()[args.role](c)
    except Exception as e:
        write(Path(c['root'])/'CAMPAIGN-ERROR.json',dict(error_type=type(e).__name__,error=str(e)[:400],role=args.role))
        if args.role=='controller':
            try:Objects(c['access']).put('CONTROL.json',json.dumps(dict(phase='stop',reason='controller failed; preserve backups')).encode())
            except Exception:pass
        raise


if __name__=='__main__':main()
