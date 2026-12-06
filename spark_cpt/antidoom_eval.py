"""Frozen repair/retention gate. No training labels enter model prompts.

This small acceptance suite is not a claim of production benchmark quality.
Generation has no repetition penalties, forced closures, or loop aborts.
"""
from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import subprocess
import tempfile
import time
import unicodedata

from spark_cpt.antidoom_repair import fingerprint, sha, write
from spark_cpt.antidoom_mine import engine,close_engine,numeric_answer


def text_answer(text,tok):
    result=text.rsplit('</think>',1)[-1]
    for token in tok.all_special_tokens:result=result.replace(token,'')
    return result.strip()


def code_check(text,cases):
    import uuid
    import resource
    blocks=re.findall(r'```(?:python|py)?\s*\n(.*?)```',text,re.S)
    code=blocks[-1] if blocks else text
    with tempfile.TemporaryDirectory(prefix='antidoom-code-') as tmp:
        p=Path(tmp);p.chmod(0o755)
        (p/'candidate.py').write_text(code);(p/'inputs.json').write_text(json.dumps([x[0] for x in cases]))
        (p/'run.py').write_text("import json,contextlib,io\nns={}\nwith contextlib.redirect_stdout(io.StringIO()):\n exec(compile(open('/work/candidate.py').read(),'/work/candidate.py','exec'),ns)\n values=[ns['solve'](x) for x in json.load(open('/work/inputs.json'))]\nprint(json.dumps(values))\n")
        name='antidoom-eval-'+uuid.uuid4().hex
        cmd=['docker','run','--rm','--name',name,'--network','none','--cpus','1','--memory','384m','--pids-limit','64','--read-only',
             '--cap-drop','ALL','--security-opt','no-new-privileges','--user','65534:65534','--tmpfs','/tmp:rw,size=32m',
             '-v',str(p)+':/work:ro','python:3.12-slim','python','-I','/work/run.py']
        try:
            with (p/'output.log').open('w+') as output:
                r=subprocess.run(cmd,stdout=output,stderr=subprocess.STDOUT,text=True,timeout=20,
                    preexec_fn=lambda:resource.setrlimit(resource.RLIMIT_FSIZE,(8<<20,8<<20)))
                output.seek(0);result=output.read(8<<20)
            if r.returncode==125:raise RuntimeError('Docker execution infrastructure failed')
            if r.returncode:return False
            return json.loads(result.strip())==[x[1] for x in cases]
        except (subprocess.TimeoutExpired,json.JSONDecodeError):return False
        finally:
            subprocess.run(['docker','rm','-f',name],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=10)


def grade(row,final):
    gold=row['gold'];kind=row['kind']
    if kind=='loop_stress':return True  # Separate natural completion/loop checks below.
    if kind=='math':return str(numeric_answer(final))==gold['answer']
    if kind=='code':return code_check(final,gold['cases'])
    if kind=='instruction':
        try:return json.loads(final)==gold['expected']
        except json.JSONDecodeError:return False
    if kind=='facts':return final.strip().strip('*.').upper()==gold['answer']
    if kind=='indic':
        lo,hi=gold['script_range']
        if not any(lo<=ord(c)<=hi for c in final):return False
        if 'answer' in gold:return str(numeric_answer(final))==gold['answer']
        norm=lambda s:''.join(unicodedata.normalize('NFKC',s).split()).strip('।.。')
        return any(norm(x) in norm(final) for x in gold['aliases'])
    raise ValueError('tool grading requires an actual observation')


def parsed_call(text):
    import xml.etree.ElementTree as ET
    match=re.search(r'<tool_call>.*?</tool_call>',text,re.S)
    if not match:return None
    try:
        node=ET.fromstring(match.group());children=list(node);args={}
        for i in range(0,len(children),2):
            if children[i].tag!='arg_key' or children[i+1].tag!='arg_value':return None
            value=children[i+1].text or ''
            try:value=json.loads(value)
            except json.JSONDecodeError:pass
            args[children[i].text]=value
        return (node.text or '').strip(),args
    except (ET.ParseError,IndexError):return None


def run(args):
    from transformers import AutoTokenizer
    from vllm import SamplingParams
    from antidoom.repetition import find_inner_repetition
    rows=[json.loads(x) for x in Path(args.prompts).read_text().splitlines()]
    root=Path(args.output);root.mkdir(parents=True,exist_ok=True)
    tok=AutoTokenizer.from_pretrained(args.model,trust_remote_code=True);llm=engine(args.model)
    start=time.monotonic();results=[];prefixes={}
    try:
        for mode in ['high','low','off']:
            group=[r for r in rows if r['mode']==mode];prompts=[]
            for r in group:
                tools=r['gold'].get('tools')
                text=tok.apply_chat_template([dict(role='user',content=r['prompt'])],tools=tools,tokenize=False,
                    add_generation_prompt=True,enable_thinking=mode!='off',reasoning_effort='high' if mode=='off' else mode)
                ids=tok.encode(text,add_special_tokens=False);prefixes[r['id']]=ids
                prompts.append(dict(prompt_token_ids=ids))
            outputs=llm.generate(prompts,SamplingParams(temperature=0,max_tokens=8192 if mode=='off' else 16384,
                 skip_special_tokens=False),use_tqdm=False)
            for r,out in zip(group,outputs):
                piece=out.outputs[0];text=piece.text;final=text_answer(text,tok)
                complete=piece.finish_reason=='stop' and bool(piece.token_ids) and piece.token_ids[-1]==tok.eos_token_id
                thought_closed=mode=='off' or '</think>' in text
                loop,_=find_inner_repetition(text,min_repeats=4,max_period=4096,min_total_repeated=60)
                correct=False;error=None;follow=None
                try:
                    if r['kind']=='tool':
                        call=parsed_call(final);gold=r['gold']
                        if call==('lookup',{'key':gold['key']}):
                            # The fixture is exposed only after a real generated call.
                            messages=[dict(role='user',content=r['prompt']),dict(role='assistant',content='',
                                reasoning_content=text.split('</think>',1)[0].removeprefix('<think>') if mode!='off' else '',
                                tool_calls=[dict(id='call_0',type='function',function=dict(name='lookup',arguments=call[1]))]),
                                dict(role='tool',tool_call_id='call_0',content=json.dumps({'value':gold['value']}))]
                            rendered=tok.apply_chat_template(messages,tools=gold['tools'],tokenize=False,
                                add_generation_prompt=True,enable_thinking=mode!='off',reasoning_effort='high' if mode=='off' else mode)
                            ii=tok.encode(rendered,add_special_tokens=False);cap=min(8192 if mode=='off' else 16384,32768-len(ii))
                            if cap<1:raise ValueError('tool history exhausted context')
                            y=llm.generate([dict(prompt_token_ids=ii)],SamplingParams(temperature=0,max_tokens=cap,skip_special_tokens=False),use_tqdm=False)[0].outputs[0]
                            follow=dict(text=y.text,token_ids=list(y.token_ids),finish_reason=y.finish_reason)
                            complete=complete and y.finish_reason=='stop' and bool(y.token_ids) and y.token_ids[-1]==tok.eos_token_id
                            thought_closed=thought_closed and (mode=='off' or '</think>' in y.text)
                            other_loop,_=find_inner_repetition(y.text,min_repeats=4,max_period=4096,min_total_repeated=60);loop=loop or other_loop
                            correct=str(numeric_answer(text_answer(y.text,tok)))==str(gold['value'])
                    else:correct=grade(r,final)
                except Exception as e:error=type(e).__name__+': '+str(e)[:120]
                item=dict(id=r['id'],kind=r['kind'],mode=mode,correct=bool(correct and complete and thought_closed and (not loop or r['kind']!='loop_stress')),
                    natural_eos=complete,thought_closed=thought_closed,loop=loop,capped=not complete,
                    text=text,token_ids=list(piece.token_ids),finish_reason=piece.finish_reason,
                    followup=follow,error=error,prompt_ids=prefixes[r['id']])
                write(root/(r['id']+'.json'),item);results.append(item)
                write(root/'PROGRESS.json',dict(completed=len(results),correct=sum(x['correct'] for x in results),
                    capped=sum(x['capped'] for x in results),loops=sum(x['loop'] for x in results)))
        summary=dict(complete=len(results)==len(rows),tasks=len(results),correct=sum(x['correct'] for x in results),
            capped=sum(x['capped'] for x in results),loops=sum(x['loop'] for x in results),
            errors=sum(bool(x['error']) for x in results),seconds=time.monotonic()-start,
            by_kind={kind:dict(tasks=sum(x['kind']==kind for x in results),correct=sum(x['correct'] and x['kind']==kind for x in results)) for kind in sorted({x['kind'] for x in results})},
            by_mode={mode:dict(tasks=sum(x['mode']==mode for x in results),correct=sum(x['correct'] and x['mode']==mode for x in results)) for mode in ['high','low','off']},
            prompts_sha256=sha(args.prompts),model_sha256=sha(Path(args.model)/'model.safetensors'),
            scope='Frozen repair/retention acceptance including termination-only stress cases; not a production benchmark claim',
            no_forced_closure=True,repetition_penalty=None,temperature=0)
        write(root/'SUMMARY.json',summary);print(json.dumps(summary),flush=True)
    finally:close_engine(llm)


def gate(base,candidate):
    reasons=[]
    if not base['complete'] or not candidate['complete'] or base['tasks']!=candidate['tasks']:reasons.append('incomplete or unmatched suite')
    if base.get('prompts_sha256')!=candidate.get('prompts_sha256'):reasons.append('suite contents changed')
    if base['errors'] or candidate['errors']:reasons.append('infrastructure or grading errors')
    if candidate['correct']<base['correct']:reasons.append('overall correct completions regressed')
    for kind,x in base['by_kind'].items():
        if candidate['by_kind'].get(kind,{}).get('correct',-99)<x['correct']:reasons.append(kind+' retention regressed')
    for mode,x in base.get('by_mode',{}).items():
        if candidate.get('by_mode',{}).get(mode,{}).get('correct',-99)<x['correct']:reasons.append(mode+' mode regressed')
    n=candidate['tasks']
    if candidate['loops']>max(1,int(.02*n)):reasons.append('remaining repetition above gate')
    if candidate['capped']>max(1,int(.05*n)):reasons.append('remaining cap failures above gate')
    if base['loops']>=4 and candidate['loops']>base['loops']//2:reasons.append('loop reduction below 50%')
    if base['capped']>=4 and candidate['capped']>base['capped']//2:reasons.append('cap reduction below 50%')
    return dict(passed=not reasons,reasons=reasons,baseline=base,candidate=candidate,
        scope='Limited frozen acceptance suite; broader release evaluation remains a separate quality claim')


def main():
    p=argparse.ArgumentParser();s=p.add_subparsers(dest='command',required=True)
    r=s.add_parser('run');r.add_argument('--model',required=True);r.add_argument('--prompts',required=True);r.add_argument('--output',required=True)
    a=p.parse_args()
    run(a)


if __name__=='__main__':main()
