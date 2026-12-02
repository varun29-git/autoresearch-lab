"""Batched complete episodes; external observations never become sampled targets."""
from __future__ import annotations
import hashlib
import json
import time

from agent_rl.environment import World
from agent_rl.protocol import assistant_call, strict_calls


def episodes(scenarios, sampler, template, *, seed=0, temperature=.8, context=8192,
             action_cap=256, horizon=10, deadline=None, heartbeat=None):
    from spark_cpt.rollout import rollout_attention
    states=[dict(world=World(s),messages=World(s).messages(),decisions=[],tokens=0,truncated=False) for s in scenarios]
    for turn in range(horizon):
        if deadline is not None and time.time()>=deadline:break
        active=[];prompts=[];caps=[]
        for i,state in enumerate(states):
            w=state['world']
            if w.done or state['truncated']:continue
            prompt=template.prompt(state['messages'],w.tools)
            cap=min(action_cap,context+1-len(prompt))
            if cap<8:state['truncated']=True;continue
            active.append(i);prompts.append(prompt);caps.append(cap)
        if not active:break
        with rollout_attention():
            results=sampler.generate(prompts,caps,group=1,temperature=temperature,
                                     seed=int(hashlib.sha256(f'{seed}/{turn}'.encode()).hexdigest()[:12],16))
        for i,prompt,result in zip(active,prompts,results):
            state=states[i];w=state['world'];ids=result['ids'];logp=result['logp']
            if len(ids)!=len(logp):raise ValueError('sampler alignment changed')
            if ids:
                state['decisions'].append({'ids':prompt+ids,'loss_spans':[[len(prompt),len(prompt)+len(ids)]],
                                           'logp':list(logp)})
            state['tokens']+=len(ids)
            if not result['finished']:
                state['truncated']=True;continue
            text=template.tok.decode(ids[:-1],skip_special_tokens=False)
            try:
                calls=strict_calls(text,w.schemas)
                if len(calls)>3:raise ValueError('too_many_calls_in_turn')
            except ValueError:
                w.trace.append({'name':'invalid_action','arguments':{},'result':{'ok':False,'error':'invalid_action'}})
                state['truncated']=True;continue
            # The subsequent context is rendered canonically; each stored
            # decision retains the exact prefix used by its own generation.
            message={'role':'assistant','content':'','tool_calls':[]}
            for c in calls:message['tool_calls']+=assistant_call(c['name'],c['arguments'])['tool_calls']
            state['messages'].append(message)
            replies=[]
            for call in calls:
                response=w.execute(call['name'],call['arguments'])
                state['messages'].append({'role':'tool','content':json.dumps(response,ensure_ascii=False,separators=(',',':'))})
                if 'user_reply' in response:replies.append(response['user_reply'])
            state['messages'].extend({'role':'user','content':text} for text in replies)
        if heartbeat:heartbeat(turn+1,sum(s['tokens'] for s in states))
    out=[]
    for state in states:
        w=state['world'];result=w.result(state['tokens'],state['truncated'] or not w.done)
        out.append(dict(result,decisions=state['decisions'],tokens=state['tokens'],trace=w.trace,id=w.s['id'],kind=w.s['kind']))
    return out
