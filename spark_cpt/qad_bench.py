"""Frozen paired native-GGUF evaluation; generated code runs only in Docker.

EvalPlus and lm-evaluation-harness supply the code and instruction checkers.
This is a regression panel, not evidence of uncontaminated pretraining or SOTA.
"""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from spark_cpt.data import file_sha

LANGUAGES=('hi','bn','ta','te','kn','mr','gu')
MODES=('off','low','high')


def save(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')


def prepare(output):
    from datasets import load_dataset
    from huggingface_hub import HfApi,hf_hub_download
    from evalplus.data import get_human_eval_plus,get_mbpp_plus
    from evalplus.data.humaneval import _ready_human_eval_plus_path
    from evalplus.data.mbpp import _ready_mbpp_plus_path
    from spark_cpt.chat_eval import schema
    import gzip,io,requests,zipfile
    root=Path(output);root.mkdir(parents=True,exist_ok=False);records=[];sources={};api=HfApi()
    def rows(repo,config,split):
        revision=sources.setdefault(repo,api.dataset_info(repo).sha)
        return list(load_dataset(repo,config,split=split,revision=revision))
    def add(task,identifier,prompt,gold,*,modes=MODES,language='en',tools=None):
        for mode in modes:
            records.append(dict(id=f'{task}/{language}/{identifier}/{mode}',task=task,language=language,
                mode=mode,messages=[dict(role='user',content=prompt)],gold=gold,tools=tools))
    english=rows('openai/gsm8k','main','test')
    for i in range(0,len(english),max(1,len(english)//128)):
        if i//max(1,len(english)//128)>=128:break
        row=english[i];add('gsm8k',i,row['question'],row['answer'])
    for language in LANGUAGES:
        data=rows('sarvamai/gsm8k-indic',language,'test')
        for i in [j*len(data)//32 for j in range(32)]:
            row=data[i];add('gsm8k_indic',i,row['question'],row['answer'],language=language)
    data=rows('google/IFEval',None,'train')
    for i,row in enumerate(data):
        # Full off panel; bounded low/high probes use identical strict checkers.
        add('ifeval',row['key'],row['prompt'],row,modes=MODES if i<32 else ('off',))
    subjects=('college_biology','college_chemistry','college_physics','college_mathematics',
              'computer_security','high_school_statistics','astronomy','electrical_engineering')
    for subject in subjects:
        data=rows('cais/mmlu',subject,'test')
        for i in [j*len(data)//12 for j in range(12)]:
            row=data[i];prompt=row['question']+'\n'+'\n'.join(f'{chr(65+j)}. {c}' for j,c in enumerate(row['choices']))
            add('science',subject+'/'+str(i),prompt+'\nAnswer with the letter of the correct choice.',chr(65+row['answer']))
    # Freeze upstream raw EvalPlus records, including hidden extended inputs.
    get_human_eval_plus();get_mbpp_plus()
    for task,path in [('humaneval',_ready_human_eval_plus_path()),('mbpp',_ready_mbpp_plus_path())]:
        opener=gzip.open if str(path).endswith('.gz') else open
        with opener(path,'rt') as handle:data=[json.loads(line) for line in handle if line.strip()]
        if task=='mbpp':
            test_ids={r['task_id'] for r in rows('google-research-datasets/mbpp','sanitized','test')}
            data=[r for r in data if int(r['task_id'].split('/')[-1]) in test_ids]
            if not data:raise ValueError('empty independent MBPP+ sanitized-test intersection')
        with (root/f'{task}.jsonl').open('w') as handle:
            for row in data:handle.write(json.dumps(row)+'\n')
        for row in data:
            prompt='Complete the following Python task. Return the complete solution in a Python code block.\n'+row['prompt']
            add(task,row['task_id'],prompt,dict(task_id=row['task_id'],entry_point=row['entry_point']))
    repo='gorilla-llm/Berkeley-Function-Calling-Leaderboard';revision=api.dataset_info(repo).sha;sources[repo]=revision
    def bfcl_file(name):
        path=hf_hub_download(repo,name,repo_type='dataset',revision=revision)
        return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    truth={r['id']:r for r in bfcl_file('possible_answer/BFCL_v3_simple.json')}
    for row in bfcl_file('BFCL_v3_simple.json')[:100]:
        tools=[dict(type='function',function=f|dict(parameters=schema(f['parameters']))) for f in row['function']]
        for mode in MODES:
            records.append(dict(id=f'bfcl/{row["id"]}/{mode}',task='bfcl',language='en',mode=mode,
                messages=row['question'][0],tools=tools,
                gold=dict(truth=truth[row['id']]['ground_truth'][0],functions=row['function'])))
    with (root/'tasks.jsonl').open('w') as handle:
        for row in records:handle.write(json.dumps(row,ensure_ascii=False)+'\n')
    nltk_revision=subprocess.check_output(['git','ls-remote','https://github.com/nltk/nltk_data.git',
        'refs/heads/gh-pages'],text=True,timeout=90).split()[0]
    if not re.fullmatch('[0-9a-f]{40}',nltk_revision):raise ValueError('unresolved NLTK source revision')
    sources['nltk/nltk_data']=nltk_revision
    for package in ('punkt','punkt_tab'):
        response=requests.get(f'https://raw.githubusercontent.com/nltk/nltk_data/{nltk_revision}/packages/tokenizers/{package}.zip',timeout=120)
        response.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            if any(Path(n).is_absolute() or '..' in Path(n).parts for n in archive.namelist()):raise ValueError('unsafe NLTK archive')
            archive.extractall(root/'nltk/tokenizers')
    save(root/'manifest.json',dict(schema='spark_qad_native_panel_v1',sources=sources,n=len(records),
        modes=list(MODES),mbpp='EvalPlus v0.2.0 intersected with sanitized TEST only; subset score',
        humaneval='EvalPlus v0.1.10; full 164',decode='greedy, no repetition penalty, 8K off/16K low/high',
        limitations='published benchmarks may appear in original dense pretraining; no semantic decontamination claim',
        files={str(p.relative_to(root)):dict(bytes=p.stat().st_size,sha256=file_sha(p))
               for p in root.rglob('*') if p.is_file()}))
    return dict(n=len(records),sources=sources)


def visible(text,mode):
    if mode!='off' and '</think>' not in text:return None
    return text.rsplit('</think>',1)[-1].strip()


def repetition(ids):
    return any(len(ids)>=4*n and ids[-n:]*4==ids[-4*n:] for n in (8,16,32,64,128))


def grade(row,text):
    from spark_cpt.chat_eval import last_number,gold_number,extract_choice,bfcl_correct,ifeval_scorer
    answer=visible(text,row['mode'])
    if answer is None:return False
    if row['task'].startswith('gsm8k'):return last_number(answer)==gold_number(row['gold'])
    if row['task']=='science':return extract_choice(answer)==row['gold']
    if row['task']=='ifeval':return bool(ifeval_scorer()(row['gold'],[answer])['prompt_level_strict_acc'])
    if row['task']=='bfcl':return bfcl_correct(answer,row['gold']['truth'],row['gold']['functions'])[0]
    return None


def code_solution(text,entry_point):
    # Use EvalPlus's released syntax-aware extraction, never execute here.
    from evalplus.sanitize import sanitize
    return sanitize(text,entrypoint=entry_point)


def code_evaluate(root,name,mode,rows,results,image):
    folder=root/'bench-results'/name/f'{rows[0]["task"]}-{mode}'
    folder.mkdir(parents=True,exist_ok=True);task=rows[0]['task'];samples=folder/'samples.jsonl'
    with samples.open('w') as handle:
        for row in rows:
            answer=visible(results[row['id']]['text'],mode)
            solution=code_solution(answer,row['gold']['entry_point']) if answer is not None else ''
            handle.write(json.dumps(dict(task_id=row['gold']['task_id'],solution=solution))+'\n')
    selected_ids={row['gold']['task_id'] for row in rows}
    dataset=folder/'dataset.jsonl'
    with (root/'benchmark'/f'{task}.jsonl').open() as source, dataset.open('w') as target:
        for line in source:
            if line.strip() and json.loads(line)['task_id'] in selected_ids:
                target.write(line)
    if not dataset.read_text().strip():raise ValueError('empty bounded code dataset')
    os.chmod(folder,0o777);os.chmod(samples,0o644);os.chmod(dataset,0o644)
    command=['docker','run','--rm','--network=none','--read-only','--cap-drop=ALL',
        '--security-opt=no-new-privileges','--pids-limit=256','--memory=4g','--cpus=4',
        '--user=65534:65534','--tmpfs','/tmp:rw,nosuid,nodev,size=1g',
        '--mount',f'type=bind,src={folder},dst=/work',
        '--mount',f'type=bind,src={root/"benchmark"},dst=/bench,readonly',
        '-e','HOME=/tmp','-e','XDG_CACHE_HOME=/tmp',
        '-e',f'{"HUMANEVAL" if task=="humaneval" else "MBPP"}_OVERRIDE_PATH=/work/dataset.jsonl',
        '-w','/work',image,'python','-m','evalplus.evaluate','--dataset',task,
        '--samples','/work/samples.jsonl','--parallel','4','--i-just-wanna-run']
    (folder/'samples_eval_results.json').unlink(missing_ok=True)
    with (folder/'verifier.log').open('w') as log:subprocess.run(command,check=True,stdout=log,stderr=subprocess.STDOUT,timeout=7200)
    scored=json.loads((folder/'samples_eval_results.json').read_text())['eval']
    if set(scored)!={r['gold']['task_id'] for r in rows}:raise ValueError('incomplete isolated code evaluation')
    for row in rows:
        item=scored[row['gold']['task_id']][0]
        results[row['id']]['correct']=bool(item['base_status']=='pass' and item['plus_status']=='pass')


def native(root,model,name,device,image,caps=None,parallel=8,context=262144):
    from spark_cpt.sft_render import Renderer
    import requests
    root=Path(root).resolve();output=root/'bench-results'/name;output.mkdir(parents=True,exist_ok=True)
    tasks=[json.loads(line) for line in (root/'benchmark/tasks.jsonl').read_text().splitlines()]
    renderer=Renderer(root/'teacher/chat_template.jinja',root/'teacher/tokenizer.json',32768)
    port=18731;server=root/'runtime/llama-build/bin/llama-server'
    log=(output/'server.log').open('a')
    command=[str(server),'-m',str(model),'--host','127.0.0.1','--port',str(port),
        '--device',device,'-ngl','99','--parallel',str(parallel),'--ctx-size',str(context),'--no-context-shift']
    process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    url=f'http://127.0.0.1:{port}';deadline=time.monotonic()+600
    try:
        while True:
            if process.poll() is not None:raise RuntimeError('native server failed; inspect '+str(output/'server.log'))
            try:
                if requests.get(url+'/health',timeout=2).status_code==200:break
            except requests.RequestException:pass
            if time.monotonic()>deadline:raise TimeoutError('native server startup timeout')
            time.sleep(1)
        previous=output/'generations.jsonl'
        results={r['id']:r for r in map(json.loads,previous.read_text().splitlines())} if previous.exists() else {}
        def generate(row):
            prompt=renderer.text(row['messages'],row.get('tools'),row['mode']!='off',True,
                                 effort=row['mode'] if row['mode']!='off' else None)
            ids=renderer.tokenizer.encode(prompt,add_special_tokens=False).ids
            cap=(caps or dict(off=8192,low=16384,high=16384))[row['mode']]
            if len(ids)+cap>context:raise ValueError('benchmark prompt cannot fit its uncropped response budget')
            response=requests.post(url+'/completion',json=dict(prompt=ids,n_predict=cap,temperature=0,
                seed=20261205,repeat_penalty=1.,return_tokens=True,cache_prompt=False),timeout=(30,1800))
            response.raise_for_status();data=response.json()
            if data.get('truncated'):raise ValueError('native server shifted/truncated the benchmark context')
            text=data['content'];tokens=data.get('tokens')
            if not isinstance(tokens,list):raise ValueError('native server omitted generated token IDs')
            return dict(id=row['id'],text=text,tokens=len(tokens),capped=bool(data.get('stopped_limit')),
                closed=row['mode']=='off' or '</think>' in text,repetition=repetition(tokens),
                correct=grade(row,text))
        with previous.open('a') as target,ThreadPoolExecutor(max_workers=parallel) as pool:
            for result in pool.map(generate,[row for row in tasks if row['id'] not in results]):
                target.write(json.dumps(result,ensure_ascii=False)+'\n');target.flush();results[result['id']]=result
    finally:
        process.terminate()
        try:process.wait(timeout=30)
        except subprocess.TimeoutExpired:process.kill();process.wait()
        log.close()
    if len(results)!=len(tasks):raise ValueError('incomplete native generation panel')
    for task in ('humaneval','mbpp'):
        for mode in MODES:
            selected=[row for row in tasks if row['task']==task and row['mode']==mode]
            code_evaluate(root,name,mode,selected,results,image)
    groups=defaultdict(list)
    for row in tasks:
        result=results[row['id']]
        if result['correct'] is None:raise ValueError('ungraded panel item')
        groups['/'.join((row['task'],row['language'],row['mode']))].append(result)
    report=dict(model_sha256=file_sha(model),tasks_sha256=file_sha(root/'benchmark/tasks.jsonl'),
        source='actual native GGUF',scored=True,groups={key:dict(n=len(items),
            accuracy=sum(r['correct'] for r in items)/len(items),
            cap_rate=sum(r['capped'] for r in items)/len(items),
            unclosed_rate=sum(not r['closed'] for r in items)/len(items),
            repetition_rate=sum(r['repetition'] for r in items)/len(items)) for key,items in groups.items()})
    save(output/'scored-items.json',results);save(output/'summary.json',report);return report


def run(root):
    root=Path(root).resolve();os.environ['NLTK_DATA']=str(root/'benchmark/nltk')
    config=json.loads((root/'campaign.json').read_text());image=config['code_verifier_image']
    binary=root/'runtime/llama-build/bin/llama-server'
    devices=subprocess.check_output([str(binary),'--list-devices'],stderr=subprocess.STDOUT,text=True)
    found=re.findall(r'(?:ROCm|CUDA)\d+',devices)
    if not found:raise ValueError('native backend has no GPU device')
    dense=native(root,root/'native-template/template.gguf','dense',found[0],image)
    quant=native(root,root/'candidate/model.gguf','int2',found[0],image)
    if dense['tasks_sha256']!=quant['tasks_sha256']:raise ValueError('paired task identities differ')
    failures=[]
    for key,base in dense['groups'].items():
        value=quant['groups'][key]
        tolerance=.10 if '/en/' not in key else .05
        if value['accuracy']<base['accuracy']-tolerance:failures.append(key+': accuracy regression')
        for field in ('cap_rate','unclosed_rate','repetition_rate'):
            if value[field]>base[field]+.02:failures.append(key+': '+field+' regression')
    result=dict(passed=not failures,failures=failures,paired=True,native_serving_executed=True,
        quality_scope='bounded paired regression panel; not SOTA or deployment certification',
        dense=dense,quantized=quant)
    save(root/'QUALITY.json',result)
    if failures:raise RuntimeError('native paired regression gate failed; dense teacher remains preserved')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run']);p.add_argument('--root',required=True)
    a=p.parse_args();print(json.dumps(prepare(a.root) if a.action=='prepare' else run(a.root),indent=2))
