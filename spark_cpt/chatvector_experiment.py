"""Bounded evaluation on an existing allocation after its current queue exits.

No VM lifecycle calls, no training, and no modification of another controller.
Code execution uses a network-disabled verifier container. Model selection is
development-only; no repaired-teacher/QAT promotion receipt is emitted.
"""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import os
from pathlib import Path
import queue
import signal
import subprocess
import sys
import threading
import time

from spark_cpt.chatvector_candidates import ARMS
from spark_cpt.chatvector_panel import VERIFIER,reference_catalog,tasks
from spark_cpt.data import file_sha

_checker_lock=threading.Lock()


def instruction_checker():
    # The existing harness lazily installs namespace shims; initialize it once,
    # including when multiple candidate scorers finish at the same time.
    with _checker_lock:
        module=sys.modules.get('lm_eval.tasks.ifeval.utils')
        if module is not None:return module.process_results
        from spark_cpt.chat_eval import ifeval_scorer
        return ifeval_scorer()


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix('.tmp')
    with temp.open('w') as handle:
        json.dump(value,handle,ensure_ascii=False,indent=2,allow_nan=False);handle.write('\n');handle.flush();os.fsync(handle.fileno())
    os.replace(temp,path)


def active_queues():
    result=[]
    for path in Path('/proc').glob('[0-9]*/cmdline'):
        try:command=path.read_bytes().replace(b'\0',b' ')
        except (FileNotFoundError,PermissionError,ProcessLookupError):continue
        if b'python' in command and b'/root/opd_queue.py' in command:result.append(int(path.parent.name))
    return result


def wait_allocation(root,seconds):
    deadline=time.monotonic()+seconds;idle=0
    while time.monotonic()<deadline:
        if (root/'STOP').exists():raise RuntimeError('human STOP marker present')
        parents=active_queues()
        output=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu',
            '--format=csv,noheader,nounits'],text=True)
        devices=[list(map(int,row.split(','))) for row in output.strip().splitlines()]
        free=[index for index,memory,util in devices if memory<1024 and util<5]
        write(root/'WAITING.json',dict(existing_queue_pids=parents,free_gpu_indices=free,
            waiting_for_existing_work_to_finish=True,remaining_wait_seconds=round(deadline-time.monotonic())))
        idle=idle+1 if not parents and len(free)==len(devices) else 0
        if idle>=3:return free
        time.sleep(10)
    raise TimeoutError('existing allocation stayed busy; no GPU work was started')


def panel(root,phase):
    path=root/(phase+'-tasks.jsonl')
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def prepare(root):
    root=Path(root).resolve();rows=tasks()
    for row in list(rows):
        if ((row['family']=='longest_unique' and row['mode']=='high') or
                (row['family']=='pens' and row['mode']=='high') or
                (row['family']=='customer-json' and row['mode']=='off')):
            rows.append(dict(row,id=row['id']+'/greedy',profile='greedy'))
    for row in rows:row.setdefault('profile','sample')
    path=root/'screen-tasks.jsonl'
    if path.exists() and path.read_text()!=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows):
        raise ValueError('existing frozen screen differs')
    path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
    write(root/'catalog.json',reference_catalog())
    write(root/'PANEL.json',dict(authored_development_panel=True,rows=len(rows),languages=8,modes=3,
        tasks_sha256=file_sha(path),same_hidden_code_tests_across_languages=True,
        generated_code_executes_only_in_container=True,training_dataset=False,
        limitations='small development regression screen; not a standardized benchmark or proof of general Indic gains'))


def verifier(root,samples,label):
    folder=root/'verifiers'/label;folder.mkdir(parents=True,exist_ok=True)
    (folder/'verify.py').write_text(VERIFIER);write(folder/'catalog.json',reference_catalog())
    (folder/'samples.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in samples))
    os.chmod(folder,0o755)
    for path in folder.iterdir():os.chmod(path,0o644)
    command=['docker','run','--rm','--network=none','--read-only','--cap-drop=ALL',
        '--security-opt=no-new-privileges','--pids-limit=128','--memory=2g','--cpus=2','--user=65534:65534',
        '--tmpfs','/tmp:rw,nosuid,nodev,size=256m','--mount',f'type=bind,src={folder},dst=/work,readonly',
        '-e','HOME=/tmp','-e','OPENBLAS_NUM_THREADS=1','-w','/work','ci1-qat-code-verifier:20261205',
        'python','/work/verify.py']
    result=subprocess.run(command,text=True,capture_output=True,check=True,timeout=max(120,10*len(samples)))
    (folder/'verifier.stderr.log').write_text(result.stderr)
    graded=[json.loads(line) for line in result.stdout.splitlines() if line.startswith('{')]
    if Counter(r['id'] for r in graded)!=Counter(r['id'] for r in samples):raise ValueError('isolated verifier omitted or duplicated samples')
    return {r['id']:r['passed'] for r in graded}


def verifier_admission(root):
    samples=[]
    for name,spec in reference_catalog().items():
        samples.append(dict(id=name+'/gold',entry_point=name,code=spec['reference']))
        samples.append(dict(id=name+'/wrong',entry_point=name,code=f'def {name}(*args):\n    return None\n'))
    results=verifier(root,samples,'admission')
    if not all(results[name+'/gold'] and not results[name+'/wrong'] for name in reference_catalog()):
        raise ValueError('code reference/faulty-control qualification failed')
    write(root/'VERIFIER-PASSED.json',dict(passed=True,results=results,network_disabled=True,read_only_mount=True))


def worker(root,arm,phase):
    import torch
    import vllm
    from vllm import LLM,SamplingParams
    from spark_cpt.sft_render import Renderer
    root=Path(root).resolve();rows=panel(root,phase);folder=root/'results'/phase/arm;folder.mkdir(parents=True,exist_ok=True)
    model=root/'models'/arm;identity=json.loads((model/'MERGE.json').read_text())
    if file_sha(model/'model.safetensors')!=identity['model_sha256']:raise ValueError('candidate bytes changed')
    if any(file_sha(model/name)!=digest for name,digest in identity['assets'].items()):
        raise ValueError('candidate tokenizer/template/inference assets changed')
    renderer=Renderer(model/'chat_template.jinja',model/'tokenizer.json',32768)
    backend=dict(engine='vllm',version=vllm.__version__,torch_version=torch.__version__,
        cuda_version=torch.version.cuda,gpu=torch.cuda.get_device_name(),engine_ready=False)
    write(folder/'BACKEND.json',backend)
    engine=LLM(model=str(model),dtype='bfloat16',trust_remote_code=True,max_model_len=32768,
        gpu_memory_utilization=.85,max_num_seqs=32,max_num_batched_tokens=8192,
        enable_prefix_caching=True,enable_chunked_prefill=True,enforce_eager=False,generation_config='vllm')
    write(folder/'BACKEND.json',dict(backend,engine_ready=True))
    path=folder/'generations.jsonl';previous={}
    binding=dict(model_sha256=identity['model_sha256'],tasks_sha256=file_sha(root/(phase+'-tasks.jsonl')),
        source_sha256=file_sha(root/'SOURCE.json'),backend=backend['engine'],backend_version=backend['version'])
    contract=folder/'IDENTITY.json'
    if contract.exists() and json.loads(contract.read_text())!=binding:raise ValueError('generation resume identity differs')
    write(contract,binding)
    if path.exists():previous={r['id']:r for r in map(json.loads,path.read_text().splitlines())}
    for profile in ('sample','greedy'):
        selected=[row for row in rows if row.get('profile','sample')==profile and row['id'] not in previous]
        # Small microbatches publish progress and preserve resumable exact records.
        for lo in range(0,len(selected),32):
            batch=selected[lo:lo+32];prompts=[];parameters=[]
            for row in batch:
                messages=row.get('messages') or [dict(role='user',content=row['prompt'])]
                text=renderer.text(messages,row.get('tools'),row['mode']!='off',True,
                    effort=row['mode'] if row['mode']!='off' else None)
                ids=renderer.tokenizer.encode(text,add_special_tokens=False).ids;cap=8192 if row['mode']=='off' else 16384
                if len(ids)+cap>32768:raise ValueError('full response budget does not fit; do not truncate prompt')
                prompts.append(dict(prompt_token_ids=ids))
                seed=int(hashlib.sha256(row['id'].encode()).hexdigest()[:7],16)
                parameters.append(SamplingParams(temperature=0. if profile=='greedy' else 1.,
                    top_p=1. if profile=='greedy' else .95,top_k=-1,repetition_penalty=1.,
                    presence_penalty=0.,frequency_penalty=0.,max_tokens=cap,seed=seed,
                    stop_token_ids=[1],skip_special_tokens=False))
            outputs=engine.generate(prompts,parameters,use_tqdm=True)
            if len(outputs)!=len(batch):raise ValueError('engine omitted generation rows')
            with path.open('a') as handle:
                for row,prompt,output in zip(batch,prompts,outputs):
                    piece=output.outputs[0];ids=list(piece.token_ids)
                    eos=bool(piece.finish_reason=='stop' and ids and ids[-1]==1)
                    text=renderer.tokenizer.decode(ids[:-1] if eos else ids,skip_special_tokens=False)
                    result=dict(id=row['id'],text=text,token_ids=ids,prompt_ids=prompt['prompt_token_ids'],
                        eos=eos,closed=row['mode']=='off' or 4 in ids,
                        capped=piece.finish_reason=='length',finish_reason=piece.finish_reason,profile=profile)
                    handle.write(json.dumps(result,ensure_ascii=False)+'\n');previous[row['id']]=result
                handle.flush();os.fsync(handle.fileno())
            write(folder/'PROGRESS.json',dict(completed=len(previous),expected=len(rows),model_sha256=identity['model_sha256']))
    if set(previous)!={r['id'] for r in rows}:raise ValueError('incomplete generation panel')
    write(folder/'GENERATED.json',dict(complete=True,n=len(rows),**binding))


def score(root,arm,phase):
    from spark_cpt.qad_bench import grade,visible,code_evaluate
    from spark_cpt.rl_rewards import looped
    root=Path(root);rows=panel(root,phase);folder=root/'results'/phase/arm
    generated=json.loads((folder/'GENERATED.json').read_text())
    results={r['id']:r for r in map(json.loads,(folder/'generations.jsonl').read_text().splitlines())}
    if set(results)!={r['id'] for r in rows}:raise ValueError('scoring panel differs')
    samples=[]
    for row in rows:
        item=results[row['id']];text=item['text'];answer=visible(text,row['mode'])
        natural=item['eos'] and item['closed'];item['natural']=natural
        thinking=text.split('</think>',1)[0] if row['mode']!='off' else text
        item['looped']=looped(thinking);item['correct']=False
        if row['task']=='code':
            samples.append(dict(id=row['id'],entry_point=row['entry_point'],code=answer if natural else ''))
        elif natural and row['task']=='json':
            try:item['correct']=json.loads(answer)==row['gold']
            except (ValueError,TypeError):pass
        elif natural and row['task']=='number':
            item['correct']=grade(dict(row,task='gsm8k',gold='#### '+str(row['gold'])),text)
        elif natural and row['task']=='ifeval':
            item['correct']=bool(instruction_checker()(row['gold'],[answer])['prompt_level_strict_acc'])
        elif natural and row['task'] not in ('humaneval','mbpp'):
            item['correct']=bool(grade(row,text))
    if samples:
        judged=verifier(root,samples,phase+'-'+arm)
        for identifier,passed in judged.items():results[identifier]['correct']=passed
    if phase=='confirm':
        # EvalPlus raw files were filtered to precisely this predeclared subset.
        for task in ('humaneval','mbpp'):
            for mode in ('off','low','high'):
                selected=[r for r in rows if r['task']==task and r['mode']==mode]
                if not selected:continue
                official={r['id']:dict(results[r['id']],text=results[r['id']]['text'] if results[r['id']]['natural'] else '') for r in selected}
                code_evaluate(root,phase+'-'+arm,mode,selected,official,'ci1-qat-code-verifier:20261205')
                for r in selected:results[r['id']]['correct']=bool(official[r['id']]['correct'])
    groups=defaultdict(list)
    for row in rows:
        item=results[row['id']];lang=row.get('lang',row.get('language','en'))
        groups['all'].append(item);groups['language/'+lang].append(item)
        groups['task/'+row['task']].append(item)
        groups['mode/'+row['mode']].append(item)
        groups['profile/'+row.get('profile','sample')].append(item)
        groups['cell/'+row['task']+'/'+lang+'/'+row['mode']].append(item)
        if row['task'] in ('code','humaneval','mbpp'):groups['code/'+lang].append(item)
    def metrics(items):
        n=len(items)
        return dict(n=n,accuracy=sum(r['correct'] for r in items)/n,natural_completion=sum(r['natural'] for r in items)/n,
            capped=sum(r['capped'] for r in items)/n,looped=sum(r['looped'] for r in items)/n,
            mean_tokens=sum(len(r['token_ids']) for r in items)/n)
    report=dict(arm=arm,phase=phase,complete=True,identity=generated,
        groups={name:metrics(items) for name,items in groups.items()},quality_qualified=False,
        limitations='paired development/subset regression evidence; not full benchmark scores or a teacher-promotion receipt')
    write(folder/'SCORED.json',results);write(folder/'SUMMARY.json',report);return report


def run_children(root,arms,phase,devices,seconds):
    pending=queue.Queue()
    for arm in arms:pending.put(arm)
    scores=[];deadline=time.monotonic()+seconds
    with ThreadPoolExecutor(max_workers=2) as cpu:
        def slot(device):
            while True:
                try:arm=pending.get_nowait()
                except queue.Empty:return
                if (root/'STOP').exists():raise RuntimeError('human STOP marker present')
                folder=root/'results'/phase/arm;folder.mkdir(parents=True,exist_ok=True)
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(device),OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
                command=[sys.executable,'-u','-m','spark_cpt.chatvector_experiment','worker','--root',str(root),'--arm',arm,'--phase',phase]
                if not (folder/'GENERATED.json').exists():
                    with (folder/'gpu.log').open('a') as log:
                        child=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                        try:
                            while child.poll() is None:
                                if time.monotonic()>deadline or (root/'STOP').exists():raise TimeoutError('bounded GPU screen reached its deadline/STOP')
                                time.sleep(5)
                            if child.returncode:raise RuntimeError('candidate GPU worker failed: '+arm+'; inspect gpu.log')
                        finally:
                            if child.poll() is None:
                                os.killpg(child.pid,signal.SIGINT)
                                try:child.wait(timeout=20)
                                except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
                scores.append(cpu.submit(score,root,arm,phase))
        with ThreadPoolExecutor(max_workers=len(devices)) as pool:
            for future in [pool.submit(slot,d) for d in devices]:future.result()
        return [future.result() for future in scores]


def controller(root,wait_seconds=21600):
    root=Path(root).resolve();root.mkdir(parents=True,exist_ok=True)
    os.environ['NLTK_DATA']=str(root/'benchmark/nltk')
    lock=(root/'.experiment.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    prepare(root);verifier_admission(root)
    deadline=time.monotonic()+3600
    while not (root/'CPU-PREPARED.json').exists():
        if time.monotonic()>deadline:raise TimeoutError('CPU merge preparation did not complete')
        time.sleep(10)
    devices=wait_allocation(root,wait_seconds)
    write(root/'GPU-STARTED.json',dict(existing_allocation=True,devices=devices,cloud_vm_started_by_controller=False,
        prior_queues_finished=True,screen_wall_budget_seconds=7200,confirm_wall_budget_seconds=7200))
    reports=run_children(root,ARMS,'screen',devices,7200)
    indexed={r['arm']:r for r in reports};baseline=indexed['baseline']['groups']['all']
    ranked=sorted((r for r in reports if r['arm'] not in ('baseline','donor')),
        key=lambda r:(r['groups']['all']['accuracy'],r['groups']['all']['natural_completion'],-r['groups']['all']['looped']),reverse=True)
    candidates=[r for r in ranked if r['groups']['all']['accuracy']>=baseline['accuracy']
        and r['groups']['all']['natural_completion']>=baseline['natural_completion']]
    selection=candidates[0]['arm'] if candidates else None
    write(root/'SCREEN.json',dict(complete=True,reports=indexed,candidate_to_expand=selection,
        quality_qualified=False,teacher_replaced=False,cloud_vm_started_by_controller=False))
    if selection and (root/'confirm-tasks.jsonl').exists():
        confirm=run_children(root,('baseline',selection),'confirm',devices[:2],7200)
        write(root/'CONFIRM.json',dict(complete=True,reports={r['arm']:r for r in confirm},
            selected_by_development_screen=selection,teacher_replaced=False,quality_qualified=False))
    write(root/'DONE.json',dict(experiment_complete=True,teacher_replaced=False,quality_qualified=False,
        phase2_ran=(root/'CONFIRM.json').exists(),candidate_to_expand=selection))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','worker','score','run']);p.add_argument('--root',required=True)
    p.add_argument('--arm',choices=ARMS);p.add_argument('--phase',choices=['screen','confirm'],default='screen')
    a=p.parse_args()
    if a.action=='prepare':prepare(a.root)
    elif a.action=='worker':worker(a.root,a.arm,a.phase)
    elif a.action=='score':print(json.dumps(score(a.root,a.arm,a.phase)))
    else:
        try:controller(a.root)
        except BaseException as error:
            write(Path(a.root)/'FAILED.json',dict(complete=False,error_type=type(error).__name__,
                error=str(error),teacher_replaced=False))
            raise
