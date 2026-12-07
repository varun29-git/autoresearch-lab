"""Prepared QAD staging and a human-invoked two-GPU campaign controller.

No VM provisioning or scheduled launch. Staging verifies immutable artifacts;
start performs native admission, exact recovery backup, a bounded learning pilot,
continuation, and direct-code export. All artifacts live outside the repository.
"""
import argparse
from datetime import datetime,timedelta,timezone
import fcntl
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import time

from spark_cpt.data import file_sha
from spark_cpt.qad_materialize import download,materialize


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    with temporary.open('w') as handle:
        json.dump(value,handle,indent=2,allow_nan=False);handle.write('\n');handle.flush();os.fsync(handle.fileno())
    os.replace(temporary,path)


def settings(root):
    root=Path(root).resolve();config=json.loads((root/'campaign.json').read_text())
    if config.get('schema')!='spark_qad_prepared_campaign_v1':raise ValueError('unrecognized prepared campaign')
    if root.is_relative_to(Path(__file__).resolve().parents[1]):raise ValueError('campaign artifacts must stay outside Git')
    for relative,expected in config['source_sha256'].items():
        if file_sha(root/'source'/relative)!=expected:raise ValueError('prepared QAD source changed: '+relative)
    return root,config


def stage(root,config):
    from spark_cpt.qad_access import SignedS3
    # A completed materialization plus its teacher binding is immutable. Reuse
    # it on restart instead of re-hashing the full 24 GB pack.
    materialization=root/'data/materialization.json';staged=root/'STAGED.json'
    if materialization.exists() and staged.exists():
        report=json.loads(materialization.read_text());state=json.loads(staged.read_text())
        teacher_sha=config['teacher']['files']['model.safetensors']['sha256']
        if (report.get('plan_sha256')==config['data_plan_sha256']
                and state.get('data_plan_sha256')==config['data_plan_sha256']
                and state.get('teacher_model_sha256')==teacher_sha
                and file_sha(root/'teacher/model.safetensors')==teacher_sha):
            return report
    access=root/'private/read-access.json.gz';reader=SignedS3(access)
    report=materialize(config['dataset'],root/'data',access_capsule=access,workers=8,
                       reserve_gib=float(os.environ.get('QAD_STAGE_RESERVE_GIB',config.get('reserve_gib',440))))
    if report['plan_sha256']!=config['data_plan_sha256']:raise ValueError('dataset release differs from the prepared campaign')
    for category in ('teacher','development_validation','native_template','benchmark'):
        if config[category].get('local_only'):
            for relative,spec in config[category]['files'].items():
                target=root/config[category]['directory']/relative
                if file_sha(target)!=spec['sha256']:raise ValueError('local prepared artifact checksum differs: '+relative)
            continue
        for relative,spec in config[category]['files'].items():
            if spec.get('local_only'):
                if file_sha(root/config[category]['directory']/relative)!=spec['sha256']:
                    raise ValueError('local prepared artifact checksum differs: '+relative)
                continue
            parts=Path(relative).parts
            if Path(relative).is_absolute() or '..' in parts:raise ValueError('unsafe prepared artifact name')
            bucket,key=spec['uri'][5:].split('/',1)
            download(reader,bucket,key,spec,root/config[category]['directory']/relative)
    if report['assets']['tokenizer'] and file_sha(root/'teacher/tokenizer.packed.json')!=report['tokenizer_sha256']:
        raise ValueError('teacher and packed data tokenizers differ')
    write(root/'STAGED.json',dict(staged=True,data_plan_sha256=report['plan_sha256'],
        teacher_model_sha256=config['teacher']['files']['model.safetensors']['sha256'],
        training_launched=False,native_gpu_qualified=False))
    return report


def hardware():
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count()!=2:raise ValueError('exactly two allocated GPUs required')
    devices=[]
    for i in range(2):
        name=torch.cuda.get_device_name(i)
        if not torch.version.hip or 'MI300X' not in name.upper():
            raise ValueError('this campaign requires exactly two ROCm MI300X GPUs; H100 and other GPUs are prohibited')
        free,total=torch.cuda.mem_get_info(i)
        if total<70*(1<<30) or free/total<.85:raise ValueError('GPU capacity is insufficient or the allocation is already busy')
        devices.append(dict(name=name,gib=total/(1<<30)))
    if torch.version.hip:
        from aiter.ops.mha import flash_attn_varlen_func
        return dict(backend='aiter',portable=False,activation_checkpointing=min(d['gib'] for d in devices)<160,
                    devices=devices,torch=torch.__version__,hip=torch.version.hip)
    from flash_attn import flash_attn_varlen_func
    return dict(backend='flash_attn',portable=True,activation_checkpointing=min(d['gib'] for d in devices)<160,
                devices=devices,torch=torch.__version__,hip=None)


def require_repaired_teacher(root,config):
    """Teacher-first handoff: never substitute a proxy-KL pass for natural exits."""
    spec=config.get('teacher_repair_admission')
    if not spec:raise ValueError('teacher-first repair admission is required before allocating QAD models')
    relative=Path(spec['path'])
    if relative.is_absolute() or '..' in relative.parts:raise ValueError('unsafe teacher admission path')
    path=root/relative
    if file_sha(path)!=spec['sha256']:raise ValueError('teacher repair admission checksum differs')
    proof=json.loads(path.read_text())
    if (proof.get('schema')!='spark_teacher_repair_admission_v1' or proof.get('passed') is not True
            or proof.get('ordinary_decoding') is not True or proof.get('forced_close_used') is not False
            or proof.get('teacher_model_sha256')!=config['teacher']['files']['model.safetensors']['sha256']
            or proof.get('tokenizer_sha256')!=config.get('packed_tokenizer_sha256',config['teacher']['files']['tokenizer.json']['sha256'])
            or (proof.get('exported_tokenizer_sha256') is not None
                and proof.get('exported_tokenizer_sha256')!=config['teacher']['files']['tokenizer.json']['sha256'])
            or proof.get('heldout_regression_checks_passed') is not True):
        raise ValueError('selected QAD teacher has not passed natural-termination and retention admission')
    return proof


def run_phase(command,out,backup=None):
    supervisor=[sys.executable,'-u','-m','spark_cpt.opd_launch','--output',str(out),
                '--stall-seconds','1800','--',*command]
    child=subprocess.Popen(supervisor,start_new_session=True)
    requested=[]
    def halt(sig,frame):
        (out/'STOP').touch();requested.append(sig)
        try:child.send_signal(signal.SIGTERM)
        except ProcessLookupError:pass
    prior={sig:signal.signal(sig,halt) for sig in (signal.SIGINT,signal.SIGTERM)}
    try:
        while child.poll() is None:
            if backup is not None and backup.poll() is not None and not requested:
                halt(signal.SIGTERM,None)
            time.sleep(1)
        if requested:raise RuntimeError('campaign stopped at a checkpoint boundary')
        if child.returncode:raise subprocess.CalledProcessError(child.returncode,command)
    finally:
        for sig,handler in prior.items():signal.signal(sig,handler)


def wait_backup(out,step,process,seconds=1800,require_best=False):
    deadline=time.monotonic()+seconds
    while time.monotonic()<deadline:
        path=out/'offsite-recovery.json'
        if path.exists():
            state=json.loads(path.read_text());last=state.get('mirrored',{}).get('latest',{}).get('manifest',{})
            best=state.get('mirrored',{}).get('best',{})
            current=out/'best-balanced-training-state.pt'
            stat=current.stat() if current.exists() else None
            best_ok=(not require_best or (stat is not None and best.get('binding')==
                [stat.st_ino,stat.st_size,stat.st_mtime_ns]))
            if last.get('step',-1)>=step and last.get('independent_readback_verified') and best_ok:return
        if process.poll() is not None:raise RuntimeError('off-host recovery service failed')
        time.sleep(3)
    raise TimeoutError('exact off-host checkpoint verification did not finish within its bounded startup window')


def start(root):
    root,config=settings(root);resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    require_repaired_teacher(root,config)
    lock=(root/'.campaign.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    out=root/'run';out.mkdir(exist_ok=True)
    if (out/'STOP').exists():raise ValueError('human STOP marker present')
    import shutil
    if shutil.disk_usage(root).free < config.get('minimum_start_free_gib',600)*(1<<30):
        raise ValueError('QAD needs its prepared start-space ceiling, including rolling checkpoints and the preserved reserve')
    runtime=hardware();write(root/'runtime.json',runtime);report=stage(root,config)
    active=root/'active-config.json'
    if not active.exists():
        train=dict(config['training'],init=str(root/'teacher'),tokenizer=str(root/'teacher/tokenizer.packed.json'),
            tokenizer_sha256=report['tokenizer_sha256'],train=report['train'],validation=dict(report['validation']),
            output=str(out),deadline=(datetime.now(timezone.utc)+timedelta(hours=config.get('training_hours',88))).isoformat(),
            source_to_bucket=dict(report['source_to_bucket']),bucket_shares=report['bucket_shares'],
            portable=runtime['portable'],activation_checkpointing=runtime['activation_checkpointing'])
        train['source_to_bucket']['en_qat_mbpp_dev_off']='code'
        train['validation']['supplements']=[dict(receipts=str(root/'dev-validation/receipts'),
            root=str(root/'dev-validation/shards'),uri_prefix=config['development_validation']['uri_prefix'])]
        write(active,train)
    preparation=root/'admission'
    if not (preparation/'preparation.json').exists():
        from spark_cpt.qad_data import prepare
        prepare(active,preparation)
    active=preparation/'config.json'
    base=[sys.executable,'-u','-m','torch.distributed.run','--standalone','--nnodes=1',
          '--nproc-per-node=2','--max-restarts=0','-m','spark_cpt.qad_train','--config',str(active)]
    backup_log=(root/'recovery-worker.log').open('ab')
    backup=subprocess.Popen([sys.executable,'-u','-m','spark_cpt.qad_recovery','--output',str(out),
        '--access',str(root/'private/recovery-access.json.gz')],stdout=backup_log,stderr=subprocess.STDOUT,start_new_session=True)
    try:
        qualify=[*base,'--qualify-only']
        if list(out.glob('ckpt-????????.pt')):qualify.append('--resume')
        run_phase(qualify,out,backup)
        proof=json.loads((out/'native-admission.json').read_text())
        if not proof.get('passed'):raise ValueError('native QAD qualification did not pass')
        wait_backup(out,proof['step'],backup)
        pilot=config.get('pilot_targets',100_000_000)
        if not (root/'PILOT.json').exists():
            run_phase([*base,'--resume','--until-targets',str(pilot)],out,backup)
            rows=[json.loads(line) for line in (out/'events.jsonl').read_text().splitlines()]
            values=[r for r in rows if r.get('event')=='validation']
            if (not values or values[-1]['teacher_kl']>=values[0]['teacher_kl']
                    or values[-1]['worst_relative_kl']>1.10):
                raise RuntimeError('bounded QAD pilot did not reduce held-out teacher divergence; long continuation is stopped')
            write(root/'PILOT.json',dict(passed=True,initial_kl=values[0]['teacher_kl'],
                latest_kl=values[-1]['teacher_kl'],native_gpu_qualified=True,end_task_quality_qualified=False))
        run_phase([*base,'--resume'],out,backup)
        rows=[json.loads(line) for line in (out/'events.jsonl').read_text().splitlines()]
        ending=[row for row in rows if row.get('event')=='end'][-1]
        if ending['tokens']<config['training']['total_target_tokens']:
            wait_backup(out,ending['step'],backup,require_best=True)
            write(root/'PAUSED.json',dict(completed=False,step=ending['step'],tokens=ending['tokens'],
                reason='deadline, finite stream, or stop boundary; inspect events before extending'))
            return
        from spark_cpt.qad_export import export
        template=root/'native-template/template.gguf'
        destination=root/'candidate'
        if not destination.exists():
            export(out/'best-balanced-training-state.pt',template,file_sha(template),root/'runtime/llama.cpp',
                   destination,config.get('reserve_gib',440))
        final_step=max(int(p.stem.split('-')[-1]) for p in out.glob('ckpt-????????.pt'))
        wait_backup(out,final_step,backup,require_best=True)
        write(root/'TRAINING_COMPLETE.json',dict(training_complete=True,candidate=str(destination),
            exact_offsite_recovery_verified=True,quality_qualified=False,native_serving_qualified=False))
        # The prepared benchmark runner uses the same parent and actual native codes.
        if config.get('benchmark_command'):
            subprocess.run([str(root/part[1:]) if part.startswith('@') else part
                            for part in config['benchmark_command']],check=True)
    finally:
        backup.terminate()
        try:backup.wait(timeout=10)
        except subprocess.TimeoutExpired:backup.kill();backup.wait()
        backup_log.close();lock.close()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['stage','start','recover']);p.add_argument('--root',required=True)
    a=p.parse_args()
    if a.action=='start':start(a.root)
    elif a.action=='recover':
        from spark_cpt.qad_recovery import restore_campaign
        print(json.dumps(restore_campaign(a.root,Path(a.root)/'private/recovery-access.json.gz')))
    else:
        root,config=settings(a.root);print(json.dumps(stage(root,config),indent=2))
