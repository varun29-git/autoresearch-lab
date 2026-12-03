"""Verified native tool-action supervision from already approved training worlds.

No teacher or model inference is used. Every action plan is executed against the
same deterministic World implementation; monitor and final worlds are excluded.
"""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

from agent_rl.environment import LANGS, advanced_task, oracle_messages, scenario
from agent_rl.protocol import Template, action_messages, strict_calls
from spark_cpt.opd_validation_contract import digest


def task_digest(task):
    return hashlib.sha256(json.dumps(task,sort_keys=True,ensure_ascii=False,
                                    separators=(',',':')).encode()).hexdigest()


def build(args):
    output=Path(args.output);output.mkdir(exist_ok=False)
    render=Template(args.template,args.tokenizer)
    approved={r['id']:r['sha256'] for r in (json.loads(l) for l in open(args.registry))}
    counts=Counter();worlds=set();maximum=0
    path=output/'train.jsonl.gz'
    with gzip.open(path,'wt',compresslevel=1) as target:
        for level in (1,2,3):
            for index in range(args.worlds_per_level):
                seed=12000+(level-1)*360+index
                for lang in LANGS:
                    if lang=='en':continue
                    task=advanced_task(scenario(seed,lang,'train'),level)
                    if approved.get(task['id'])!=task_digest(task):
                        raise ValueError('native action task differs from approved sandbox registry: '+task['id'])
                    messages,tools,result=oracle_messages(task)
                    if not result['success'] or result.get('violations'):
                        raise ValueError('native reference plan did not complete safely')
                    # The customer-facing final message is rendered by a tool,
                    # not a further assistant action in this deployment policy.
                    messages=action_messages(messages[:-1],True)
                    worlds.add(task['family'])
                    for at,message in enumerate(messages):
                        if message['role']!='assistant':continue
                        before=render.text(messages[:at],tools,True,mode='off')
                        upto=render.text(messages[:at+1],tools,mode='off')
                        if not upto.startswith(before):raise ValueError('native reference prefix changed')
                        suffix=upto[len(before):]
                        strict_calls(suffix.removesuffix('<｜end▁of▁sentence｜>'),
                                     {t['function']['name']:t['function']['parameters'] for t in tools})
                        for mode in ('off','low','high'):
                            prefix=render.prompt(messages[:at],tools,mode=mode)
                            # No invented chain of thought: routine verified
                            # actions may close thinking immediately.
                            completion=('</think>' if mode!='off' else '')+suffix
                            ids=prefix+render.tok.encode(completion,add_special_tokens=False).ids
                            if len(ids)>32769:raise ValueError('native action exceeds admitted context')
                            maximum=max(maximum,len(ids))
                            row=dict(id=f'native-agent/{task["id"]}/{mode}/{at}',family=task['family'],
                                split='train',lang=lang,mode=mode,budget_bucket='agentic_customer_service',
                                objective='native_agent_replay',ids=ids,loss_spans=[[len(prefix),len(ids)]],
                                oracle_success=True,teacher_bypassed=True,source='approved_agent_world_verified_actions',
                                task_id=task['id'],workflow=task['kind'],difficulty=level)
                            target.write(json.dumps(row,separators=(',',':'))+'\n')
                            counts[lang+'/'+mode]+=1
    receipt=dict(schema='verified_native_agent_actions_v1',admitted=bool(counts),counts=dict(counts),
        independent_train_worlds=len(worlds),max_context=maximum,monitor_or_final_worlds_used=False,
        oracle_policy='verified tool actions only; no invented thinking or backend response targets',
        source_hashes={str(p):digest(p) for p in (args.registry,args.template,args.tokenizer,
            Path(__file__).parent.parent/'agent_rl/environment.py',Path(__file__).parent.parent/'agent_rl/protocol.py')},
        files={'train':dict(path=str(path),sha256=digest(path))})
    (output/'receipt.json').write_text(json.dumps(receipt,indent=2))
    print(json.dumps(receipt),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('template','tokenizer','registry','output'):p.add_argument('--'+key,required=True)
    p.add_argument('--worlds-per-level',type=int,default=120)
    a=p.parse_args()
    if not 1<=a.worlds_per_level<=360:raise ValueError('only already approved training worlds allowed')
    build(a)
