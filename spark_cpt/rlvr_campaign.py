"""CPU preparation, guarded handoff, launch bootstrap and export for RLVR.

`prepare` creates external artifacts only. It never submits a Kubernetes job,
stops OPD, or arms a timed launch. The prepared Job calls `start` after the
operator hands the existing two GPU allocation to this phase.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import time

from spark_cpt.opd_validation_contract import digest, load_manifest
from spark_cpt.rlvr_data import records
from spark_cpt.rlvr_policy import recipe, validate_recipe, identity, timestamp, MODES, LANGS, parent_counts


def write(path,value):
    path=Path(path);temporary=path.with_suffix(path.suffix+'.tmp')
    with temporary.open('w') as target:
        json.dump(value,target,indent=2,allow_nan=False);target.write('\n');target.flush();os.fsync(target.fileno())
    os.replace(temporary,path)


def check_files(config):
    for path,expected in config['pinned_files'].items():
        if digest(path)!=expected:raise ValueError('pinned preparation file changed: '+path)


def admit_data(path,receipt_path,validation):
    from collections import Counter
    receipt=json.loads(Path(receipt_path).read_text())
    if receipt.get('schema')!='spark_rlvr_data_v1' or not receipt.get('admitted'):
        raise ValueError('RLVR data admission receipt missing')
    if digest(path)!=receipt['files']['train']['sha256'] or digest(validation)!=receipt['validation_sha256']:
        raise ValueError('admitted RLVR data/validation hash changed')
    ids=set();families=set();counts=Counter();agents=set();native=set()
    for row in records(path):
        bucket=row['rlvr_bucket']
        if row['id'] in ids or row['split']!='train' or row['mode'] not in MODES:
            raise ValueError('duplicate or non-training RLVR view')
        ids.add(row['id']);families.add(row['family']);counts[bucket+'/'+row['mode']]+=1
        if bucket=='indic_retention':
            if row.get('native_visible_targets') is not True:raise ValueError('invalid native masks')
            if not row.get('loss_spans') or any(not 1<=lo<hi<=len(row['ids']) for lo,hi in row['loss_spans']):
                raise ValueError('invalid retention targets')
            native.add((row['lang'],row['mode']))
        elif bucket=='agents':
            task=row['episode_task'];agents.add((row['lang'],row['mode']))
            if task['family']!=row['family'] or task['split']!='train' or task['lang']!=row['lang']:
                raise ValueError('agent world identity differs')
        else:
            if not row.get('prompt_ids') or 'gold' not in row:raise ValueError('missing prompt or verifier gold')
            if bucket=='code':
                if (not row.get('reference_passed_all_cases') or not row.get('empty_program_failed')
                        or len(row['gold']['tests'])!=row['full_case_count']):raise ValueError('code is not fully qualified')
            elif row.get('rlvr_gold_qualified') is not True:raise ValueError('unqualified RL label')
    expected={b+'/'+m for b in recipe()['shares'] for m in MODES}
    if expected-set(counts) or min(counts.values())<2:raise ValueError('incomplete rank/mode coverage')
    if native!={(l,m) for l in LANGS[1:] for m in MODES} or agents!={(l,m) for l in LANGS for m in MODES}:
        raise ValueError('missing multilingual cells')
    load_manifest(validation,forbidden_families=families)
    if dict(counts)!=receipt['counts']:raise ValueError('RLVR catalog count mismatch')
    return receipt


def prepare(args):
    root=Path(args.root);root.mkdir(parents=True,exist_ok=True)
    source=Path(args.source);opd=Path(args.opd_preparation)
    cpu_path=root/'cpu-qualification.json'
    cpu=json.loads(cpu_path.read_text())
    if not cpu.get('passed') or cpu.get('world')!=2:
        raise ValueError('completed single-rank and two-rank CPU qualification required')
    for relative,expected in cpu['source_sha256'].items():
        if digest(source/relative)!=expected:raise ValueError('CPU-qualified RLVR source changed: '+relative)
    launch=json.loads((opd/'launch-v19-async.json').read_text())
    def option(name):return launch['command'][launch['command'].index(name)+1]
    data=Path(args.data) if args.data else root/'data-v1'
    receipt=admit_data(data/'train.jsonl.gz',data/'receipt.json',opd/'opd-pack-v9c/validation.json')
    parent_validation=opd/'opd-pack-v9c/validation.json'
    validation=json.loads(parent_validation.read_text())
    validation['rlvr_math_policy']='final_boxed_math_verify_no_fallback_v1'
    validation['parent_opd_protocol_sha256']=digest(parent_validation)
    validation['checker_sources'][str(source/'spark_cpt/rlvr_verifiers.py')]=digest(source/'spark_cpt/rlvr_verifiers.py')
    validation_path=root/'validation-rlvr.json';write(validation_path,validation)
    r=validate_recipe(recipe(**{name:getattr(args,name) for name in ('start','training_end','finish','extension_deadline')}))
    base=Path(option('--init'));output=Path(option('--output'))
    pinned={}
    paths=[data/'receipt.json',data/'train.jsonl.gz',parent_validation,validation_path,cpu_path,
           base/'config.json',base/'tokenizer.json',base/'chat_template.jinja',opd/'v16-runtime-identity.json']
    paths += [p for folder in ('spark_cpt','agent_rl','terminus','specialist_rl')
              for p in sorted((source/folder).rglob('*.py'))]
    for path in paths:pinned[str(path)]=digest(path)
    # Bind the imported model/optimizer/kernel packages even when the native
    # runtime resolves them through the existing read-only Python overlay.
    import importlib.util
    for package in ('terminus','production','specialist_rl'):
        spec=importlib.util.find_spec(package)
        if spec and spec.origin:
            for path in Path(spec.origin).parent.rglob('*.py'):pinned[str(path)]=digest(path)
    config=dict(schema='spark_rlvr_campaign_v1',recipe=r,init=str(base),tokenizer=str(base/'tokenizer.json'),
        template=str(base/'chat_template.jinja'),train=str(data/'train.jsonl.gz'),receipt=str(data/'receipt.json'),
        validation=str(validation_path),parent_validation=str(parent_validation),output=str(output),
        parent_best=str(output/'best-training-state.pt'),
        runtime_identity=str(opd/'v16-runtime-identity.json'),pinned_files=pinned,
        sandbox=dict(endpoint=option('--sandbox-endpoint'),train_token=option('--sandbox-token'),
            monitor_token=option('--sandbox-monitor-token'),ca=option('--sandbox-ca'),task_registry_digest=None),
        handoff=None,native_qualification=dict(passed=False),
        checkpoint_policy='One rolling RL resume plus pinned RL best and original OPD best; same lineage; rotate only after durable publication',
        optimizer_policy='Fresh FP32 AdamW moments; frozen selected OPD reference; unchanged Spark model and FP8 arithmetic',
        final_evaluation_policy='Monitoring is development evidence. Reserved final agent credentials remain on the sandbox; no final-test claim from monitor scores.')
    config['export_output']=str(root/'release-candidate-bf16')
    write(root/'rlvr-config.draft.json',config)
    job=json.loads(Path(args.job_template).read_text());job['metadata']['name']='spark-rlvr-20261204'
    job['spec']['activeDeadlineSeconds']=16*3600;job['spec']['backoffLimit']=1
    container=job['spec']['template']['spec']['containers'][0];container['name']='rlvr'
    container['command']=['python','-u','-m','spark_cpt.rlvr_campaign','start','--config',str(root/'rlvr-config.draft.json')]
    old_source=launch['cwd'];new_pythonpath=launch['pythonpath'].replace(old_source,str(source))
    for item in container['env']:
        if item['name']=='PYTHONPATH':item['value']=new_pythonpath
    container['workingDir']=str(source)
    job['spec']['template']['metadata']['labels']={'purpose':'prepared-rlvr-after-opd'}
    write(root/'job-rlvr.json',job)
    result=dict(schema='spark_rlvr_preparation_v1',prepared=True,launched=False,armed=False,
        cpu_data_admitted=True,native_gpu_qualified=False,training_windows_ist={k:r[k] for k in ('start','training_end','finish','extension_deadline')},
        parents=receipt['parents'],rows=receipt['rows'],job=str(root/'job-rlvr.json'),source=str(source),
        config_sha256=digest(root/'rlvr-config.draft.json'),warnings=[
            'Code bank currently has '+str(receipt['parents']['code'])+' independently qualified parents; question-only code is excluded.',
            'Friday handoff must verify OPD exit, qualify the native RL update, and measure RL throughput.',
            'No automatic extension or future GPU job is armed by preparation.'])
    write(root/'preparation.json',result);print(json.dumps(result))


def runtime_identity():
    import torch,triton
    return dict(python_sha256=digest(sys.executable),torch_version=torch.__version__,torch_git=torch.version.git_version,
        hip_version=torch.version.hip,triton_version=triton.__version__,torch_c_sha256=digest(torch._C.__file__),
        compiler=subprocess.check_output(['cc','--version'],text=True).splitlines()[0])


def start(args):
    """Called inside the prepared GPU Job, after the OPD allocation is released."""
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    draft=Path(args.config);config=json.loads(draft.read_text());r=validate_recipe(config['recipe'])
    check_files(config)
    if not timestamp(r['start'])<=time.time()<timestamp(r['training_end']):
        raise ValueError('outside the prepared RLVR start window; no model allocated')
    root=draft.parent;out=Path(config['output']);active=root/'rlvr-config.active.json'
    if active.exists():
        config=json.loads(active.read_text());check_files(config)
        import torch
        checkpoints=sorted(out.glob('ckpt-????????.pt'))
        latest=torch.load(checkpoints[-1],map_location='cpu',mmap=True,weights_only=False) if checkpoints else {}
        resume=latest.get('contract_sha256')==identity(config)
        if latest.get('run_state',{}).get('phase')=='rlvr' and not resume:
            raise ValueError('existing RLVR checkpoint belongs to another phase contract')
        del latest
    else:
        events=[json.loads(line) for line in (out/'events.jsonl').read_text().splitlines() if line.strip()]
        opd_events=[row for row in events if row.get('phase')!='rlvr']
        if not opd_events or opd_events[-1].get('event')!='end':
            raise ValueError('OPD has not recorded its clean final exit; leave it running')
        if (out/'STOP').exists():
            raise ValueError('an explicit STOP request is still present; do not override it')
        import torch
        if not torch.cuda.is_available() or torch.cuda.device_count()!=2:
            raise ValueError('requires the existing allocation of exactly two GPUs')
        expected=json.loads(Path(config['runtime_identity']).read_text())['identity']
        if runtime_identity()!=expected:raise ValueError('qualified ROCm runtime changed')
        source=Path(config['parent_best']);parent=torch.load(source,map_location='cpu',mmap=True,weights_only=False)
        state=parent.get('run_state',{});report=state.get('best_report') or state.get('baseline')
        if (not report or not report.get('valid') or report['protocol_sha256']!=digest(config['parent_validation'])
                or not parent.get('model')):raise ValueError('selected OPD best lacks compatible valid development evidence')
        latest=max(int(p.stem.split('-')[-1]) for p in out.glob('ckpt-????????.pt'))
        config['handoff']=dict(path=str(source),sha256=digest(source),source_step=state['step'],
            next_checkpoint_step=latest+1,optimizer_reset=True,reference_frozen=True,
            selected_by='OPD domain-protected best; latest weights do not automatically win')
        del parent
        required=(r['reserve_gib']+r['buffer_gib'])*2**30+19*2**30
        if shutil.disk_usage(out).free<required:raise ValueError('insufficient checkpoint handoff reserve')
        from agent_rl.sandbox_client import SandboxClient
        token=json.loads(Path(config['sandbox']['train_token']).read_text())['train']
        client=SandboxClient(config['sandbox']['endpoint'],token,cafile=config['sandbox']['ca'],timeout=30)
        capabilities=client.capabilities()
        if not capabilities.get('code_check'):raise ValueError('sandbox code execution unavailable')
        config['sandbox']['task_registry_digest']=capabilities['task_registry_digest']
        config['pinned_files'][str(source)]=config['handoff']['sha256']
        write(root/'rlvr-config.qualification.json',config)
        command=[sys.executable,'-m','torch.distributed.run','--standalone','--nnodes=1','--nproc-per-node=2',
                 '--max-restarts=0','-m','spark_cpt.rlvr_native','--config',str(root/'rlvr-config.qualification.json')]
        with (root/'native-qualification.log').open('w') as target:
            result=subprocess.run(command,stdout=target,stderr=subprocess.STDOUT,timeout=600)
        evidence=root/'native-qualification.json'
        if result.returncode or not evidence.exists():raise RuntimeError('native RLVR qualification failed; OPD artifacts preserved')
        proof=json.loads(evidence.read_text())
        if (not proof.get('passed') or proof['world']!=2 or proof['handoff_sha256']!=config['handoff']['sha256']
                or proof['pinned_files_sha256']!=identity(config['pinned_files'])):
            raise ValueError('native qualification identity mismatch')
        config['native_qualification']=dict(passed=True,path=str(evidence),sha256=digest(evidence))
        config['pinned_files'][str(evidence)]=digest(evidence)
        write(active,config);resume=False
    command=[sys.executable,'-m','torch.distributed.run','--standalone','--nnodes=1','--nproc-per-node=2',
             '--max-restarts=0','-m','spark_cpt.rlvr_train','--config',str(active)]
    if resume:command.append('--resume')
    # Reuse the existing foreground supervisor and its durable diagnostics.
    # No recursive auto-relaunches; the prepared Job has one bounded retry.
    os.execv(sys.executable,[sys.executable,'-u','-m','spark_cpt.opd_launch','--output',str(out),'--',*command])


def export(args):
    """Portable BF16 Spark artifact from the protected RL best, verified on CPU."""
    import torch
    from safetensors.torch import save_file,load_file
    from spark_cpt.chat_vector import to_spark,HF_FILES
    from terminus.spark import spark_x26_1_7b_config,_map_spark_state_dict
    config=json.loads(Path(args.config).read_text());source=Path(config['output'])/'rlvr-best-training-state.pt'
    checkpoint=torch.load(source,map_location='cpu',mmap=True,weights_only=False);state=checkpoint['model']
    dimensions=spark_x26_1_7b_config(vocab_size=65536)
    tensors=to_spark(state,dimensions);destination=Path(args.output)
    if destination.exists():raise ValueError('export destination must be immutable')
    needed=sum(t.numel()*t.element_size() for t in tensors.values())+64*2**20
    if shutil.disk_usage(destination.parent).free-needed<(config['recipe']['reserve_gib']+config['recipe']['buffer_gib'])*2**30:
        raise ValueError('export would cross the checkpoint storage reserve')
    destination.mkdir(parents=True)
    for name in HF_FILES:
        original=Path(config['init'])/name
        if original.exists():shutil.copyfile(original,destination/name)
    save_file(tensors,str(destination/'model.safetensors'),metadata={'format':'pt'})
    restored=_map_spark_state_dict(load_file(str(destination/'model.safetensors')),dimensions)
    if set(restored)!=set(state) or any(not torch.equal(restored[k],state[k].to(torch.bfloat16)) for k in state):
        raise ValueError('export does not round-trip to the selected BF16 weights')
    write(destination/'rlvr-export.json',dict(schema='spark_rlvr_export_v1',source=str(source),source_sha256=digest(source),
        model_sha256=digest(destination/'model.safetensors'),tokenizer_sha256=digest(destination/'tokenizer.json'),
        bf16_roundtrip_exact=True,development_selected=True,final_benchmark_evaluated=False,
        native_serving_validated=False,published=False))
    print(json.dumps(dict(exported=str(destination),bf16_roundtrip_exact=True,published=False)))


def status(args):
    """Ledger-based progress; never double-count crash-replayed update logs."""
    config=json.loads(Path(args.config).read_text());out=Path(config['output']);root=Path(args.config).parent
    latest={};checkpoint=None;evaluation=None;ended=None;opd=None
    path=out/'events.jsonl'
    if path.exists():
        for line in path.open():
            try:row=json.loads(line)
            except ValueError:continue
            if row.get('phase')!='rlvr':
                if 'trained_target_tokens' in row:opd={k:row.get(k) for k in ('step','time_utc','grad_norm')}
                continue
            if row.get('event')=='rlvr_update':latest[row['step']]=row
            if row.get('event')=='checkpoint':checkpoint=row
            if row.get('event')=='rlvr_eval':evaluation=row
            if row.get('event')=='rlvr_end':ended=row
    updates=[latest[key] for key in sorted(latest)][-20:];last=updates[-1] if updates else None;rate=None
    if len(updates)>=2:
        first=updates[0];elapsed=timestamp(last['time_utc'])-timestamp(first['time_utc'])
        if elapsed>0:rate=(sum(last['allocation'].values())-sum(first['allocation'].values()))/elapsed
    result=dict(training_started=bool(last and last['rlvr_updates']>0),collection_started=bool(last),ended=bool(ended),opd_last_update=opd,
        last_update=({k:last.get(k) for k in ('step','time_utc','rlvr_updates','bucket','mode','update',
            'allocation','unique_training_parents')} if last else None),
        last_durable_checkpoint=checkpoint,observed_wall_targets_per_second=rate,
        planned_finish=config['recipe']['finish'],
        forecast_additional_targets=(int(max(0,timestamp(config['recipe']['training_end'])-time.time())*rate)
                                     if rate is not None else None))
    if evaluation:
        report=evaluation['report'];result['validation']=dict(step=evaluation['step'],verdict=evaluation['verdict'],
            domains={p:report[p]['macro_accuracy'] for p in report['selection_domains']},
            indic_ce=report['indic_retention']['ce'])
    if (root/'preparation.json').exists():result['preparation']=json.loads((root/'preparation.json').read_text())
    intake=root/'public-code-intake-v1/verified.jsonl'
    if intake.exists():
        result['additional_code_parents_verified_before_catalog_freeze']=sum(1 for line in intake.open() if line.endswith('\n'))//3
    print(json.dumps(result,indent=2))


def main(argv=None):
    parser=argparse.ArgumentParser();sub=parser.add_subparsers(dest='action',required=True)
    p=sub.add_parser('prepare')
    for name in ('root','source','opd-preparation','job-template'):p.add_argument('--'+name,required=True)
    p.add_argument('--data')
    for name in ('start','training-end','finish','extension-deadline'):p.add_argument('--'+name,required=True)
    p=sub.add_parser('start');p.add_argument('--config',required=True)
    p=sub.add_parser('export');p.add_argument('--config',required=True);p.add_argument('--output',required=True)
    p=sub.add_parser('status');p.add_argument('--config',required=True)
    args=parser.parse_args(argv);globals()[args.action](args)


if __name__=='__main__':main()
