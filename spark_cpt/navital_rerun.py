"""Resumable paired Navital rerun; frozen external upstream and model artifacts.

Only public observations go to the agent. Original task selection and grading
are reused verbatim. No training, VM creation or cloud shutdown occurs here.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor,as_completed
import copy
import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

from spark_cpt.navital_adapter import CorrectedAgent
from spark_cpt.navital_thinking import reasoning_agent_class,thinking_request,fit_generation_budget


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()


def write(path,value):
    path=Path(path);temp=path.with_suffix('.tmp')
    with temp.open('w') as f:json.dump(value,f,ensure_ascii=False,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
    os.replace(temp,path)


def run(args):
    sys.path.insert(0,str(Path(args.upstream).resolve()))
    import navital_gym.core.agents as upstream
    from navital_gym.cli import stratified
    from navital_gym.core.grader import summarize,Score
    root=Path(args.output);root.mkdir(parents=True,exist_ok=True)
    if args.thinking is not None and args.arm!='baseline':
        raise ValueError('explicit thinking is supported by the native-tool baseline only')
    native_agent=reasoning_agent_class(upstream.OpenAIChatAgent) if args.thinking else upstream.OpenAIChatAgent
    expected='2e8c903c1e318ddd4d0b5897f60a47f6f43005a5'
    commit=subprocess.check_output(['git','-C',args.upstream,'rev-parse','HEAD'],text=True).strip()
    if commit!=expected:raise ValueError('Navital source revision differs from evaluator v1.1.0')
    dirty=subprocess.check_output(['git','-C',args.upstream,'status','--porcelain','--untracked-files=no'],text=True)
    if dirty.strip():raise ValueError('Navital tracked source changed')
    plan=dict(schema='navital_paired_rerun_v1',navital_commit=commit,arm=args.arm,model=args.model,
        model_sha256=args.model_sha256,sample_per_env=args.sample,max_turns=40,
        max_tokens=args.max_tokens,temperature=0,workers=args.workers,
        source={n:sha(Path(__file__).with_name(n)) for n in ('navital_adapter.py','navital_rerun.py','navital_thinking.py')},
        envs=args.envs.split(','),data_admission_to_training=False,grader='unmodified upstream',
        task_selection='upstream cli.stratified',scoring='first attempt k=1, failures retained')
    plan['http_retries']=0
    plan['retain_serving_errors']=args.retain_serving_errors
    if args.thinking:
        plan.update(thinking=args.thinking,controller='upstream native tools; assistant reasoning history retained')
    if args.context_length:
        plan.update(context_length=args.context_length,generation_budget='min(requested cap, context remaining); no history truncation')
    plan['request_timeout_seconds']=args.timeout
    plan['model_budget_and_decode_failures']='retained as failed tasks; reported separately from network/runtime failures'
    if (root/'PLAN.json').exists() and json.loads((root/'PLAN.json').read_text())!=plan:
        raise ValueError('refusing to mix different model/source/config runs')
    write(root/'PLAN.json',plan)
    tls=threading.local();transport=upstream._post
    def audited(*a,**kw):
        if args.thinking:
            thinking_request(a[2] if len(a)>2 else kw['body'],args.thinking)
        request=a[2] if len(a)>2 else kw['body']
        body=copy.deepcopy(request);start=time.monotonic();budget=None
        try:
            if args.context_length:
                token_body={k:body[k] for k in ('model','messages','tools','chat_template_kwargs') if k in body}
                token_body['add_generation_prompt']=True
                token_url=args.base.removesuffix('/v1')+'/tokenize'
                tokenized=transport(token_url,a[1] if len(a)>1 else kw['headers'],token_body,60,retries=0)
                fit_generation_budget(request,tokenized['count'],args.context_length)
                body=copy.deepcopy(request)
                budget=dict(prompt_tokens=tokenized['count'],context_length=args.context_length,
                            max_tokens=body['max_tokens'])
            # Repeating an identical greedy request after a decoder/parser
            # error does not add an independent benchmark attempt.
            result=transport(*a,retries=0,**kw)
            if hasattr(tls,'wire'):tls.wire.append(dict(request=body,response=result,budget=budget,seconds=time.monotonic()-start))
            return result
        except Exception as e:
            if hasattr(tls,'wire'):tls.wire.append(dict(request=body,error=str(e),seconds=time.monotonic()-start))
            raise
    upstream._post=audited
    jobs=[];selection={}
    for name in plan['envs']:
        env=importlib.import_module('navital_gym.envs.'+name).load_env()
        selection[name]=stratified(env,args.sample)
        for tid in selection[name]:jobs.append((name,tid))
    write(root/'TASKS.json',selection)
    lock=threading.Lock();finished={}
    def task(job):
        name,tid=job;path=root/name/(tid+'.json');path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists():return json.loads(path.read_text())
        env=importlib.import_module('navital_gym.envs.'+name).load_env();obs=env.reset(tid)
        begin=time.monotonic();tls.wire=[]
        if args.arm=='baseline':
            agent=native_agent(args.model,base_url=args.base,max_turns=40,
                temperature=0,repair=True,json_mode=True,max_tokens=args.max_tokens,timeout=args.timeout)
            agent.validator=env.format_check
        else:agent=CorrectedAgent(args.base,args.model,name,max_tokens=args.max_tokens)
        submission=None;error=None
        try:submission=agent.solve(obs,lambda n,a:env.world.call(n,a),None)
        except Exception as e:
            error=f'{type(e).__name__}: {e}'
            agent.meta={**getattr(agent,'meta',{}),'error':error}
        metadata=dict(getattr(agent,'meta',{}));message=error or metadata.get('error') or ''
        if any(s in message for s in ('exceeds the available context','exceed_context_size_error',
                                     'maximum context length','longer than the maximum model length',
                                     'max_tokens\' or \'max_completion_tokens\' is too large')):
            metadata.update(context_exhausted=True,context_error=message,error=None);error=None
        elif 'Failed to parse tool call arguments as JSON' in message:
            metadata.update(model_protocol_failure=True,protocol_error=message,error=None);error=None
        score=env.grade(env.task,submission);score.meta=metadata
        item=dict(environment=name,id=tid,score=score.to_dict(),submission=submission,
            transcript=agent.transcript,wire=tls.wire if args.arm=='baseline' else agent.wire,
            world_calls=env.world.calls,seconds=time.monotonic()-begin,error=error)
        write(path,item)
        return item
    def progress():
        groups={};all_scores=[]
        for name,ids in selection.items():
            env=importlib.import_module('navital_gym.envs.'+name).load_env();results={}
            for tid in ids:
                item=finished.get((name,tid))
                if item:
                    s=item['score'];results[tid]=[Score(**s)];all_scores.append(s)
            if results:groups[name]=summarize(results,env.tasks)
        report=dict(arm=args.arm,model=args.model,model_sha256=args.model_sha256,
            completed=len(all_scores),expected=len(jobs),passed=sum(x['solved'] for x in all_scores),
            errors=sum(bool(x.get('meta',{}).get('error')) for x in all_scores),
            context_failures=sum(bool(x.get('meta',{}).get('context_exhausted')) for x in all_scores),
            protocol_failures=sum(bool(x.get('meta',{}).get('model_protocol_failure')) for x in all_scores),
            by_environment=groups,complete=len(all_scores)==len(jobs),updated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
        write(root/'SUMMARY.json',report);return report
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(task,j) for j in jobs]):
            item=future.result();finished[item['environment'],item['id']]=item
            report=progress()
            print(json.dumps(dict(event='navital_task',arm=args.arm,model=args.model,env=item['environment'],
                id=item['id'],solved=item['score']['solved'],seconds=item['seconds'],
                completed=report['completed'],passed=report['passed'],error=item['score']['meta'].get('error'))),flush=True)
    report=progress()
    if report['errors'] and not args.retain_serving_errors:
        raise RuntimeError('infrastructure errors retained; run is not a clean model score')
    print(json.dumps(report),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--upstream',required=True);p.add_argument('--output',required=True)
    p.add_argument('--base',required=True);p.add_argument('--model',required=True);p.add_argument('--model-sha256',required=True)
    p.add_argument('--arm',choices=['baseline','corrected'],required=True);p.add_argument('--sample',type=int,default=20)
    p.add_argument('--workers',type=int,default=8);p.add_argument('--max-tokens',type=int,default=4096)
    p.add_argument('--retain-serving-errors',action='store_true',help='Complete the deployment evaluation; retain serving failures as failed tasks with explicit error counts')
    p.add_argument('--thinking',choices=['high','low','off'],help='Native tools with explicit template thinking and retained assistant reasoning')
    p.add_argument('--context-length',type=int,help='Use server chat tokenization to fit completions without truncating prompt history')
    p.add_argument('--timeout',type=int,default=300,help='Per-completion HTTP timeout, including generation')
    p.add_argument('--envs',default='upi,gst,form,form_multidoc,support,trip');run(p.parse_args())


if __name__=='__main__':main()
