"""Public-observation-only Navital agent adapter; unchanged upstream grading.

This opt-in agent is distinct from the stock benchmark harness. It uses a
schema-constrained JSON action channel, an initial required tool action, and an
unchanged-result loop guard. It never reads task parameters, oracle answers,
grader feedback, or hidden task metadata when making decisions.
"""
from __future__ import annotations

from collections import Counter
import copy
import json
import math
import urllib.error
import urllib.request

FINAL_TOOL='submit_final'
POLICY=('Operate using the supplied tools in this synthetic environment. '
    'Respond with exactly one JSON action object with keys "name" and "arguments". '
    'The controller executes the selected tool and returns its observation. Do not emit native tool-call tags. '
    'Gather the facts and policy needed for the request, then select submit_final with the complete requested submission. '
    'A promise to call a tool is not an action. Read results before choosing another action. '
    'Do not repeat unchanged lookups without a reason. Do not invent document contents or claim actions you have not performed. '
    'Use the field names and language requested in the task. Tools and policy remain authoritative.')


def object_schema(properties, required):
    return dict(type='object',properties=properties,required=required,additionalProperties=False)


def submission_schema(env):
    """Contracts from published environment instructions; no task-specific gold."""
    string={'type':'string'};number={'type':'number'};boolean={'type':'boolean'}
    plan={'type':'string','enum':['plan']}
    if env=='support':
        action=object_schema({'tool':dict(type='string',enum=['issue_refund','cancel_order',
            'schedule_pickup','request_photo','request_address_change','escalate_to_human']),
            'args':{'type':'object'}},['tool','args'])
        return object_schema(dict(status=plan,actions=dict(type='array',items=action),
            decision=dict(type='string',enum=['refund','decline_return','cancel','decline_cancel',
                'request_photo','ask_ifsc','refuse_privacy','answer_own_order','escalate',
                'address_change','decline_address_change']),
            reason=dict(type='string',enum=['eligible','outside_return_window','non_returnable_category',
                'outside_report_window','not_delivered','not_shipped','already_shipped','already_delivered',
                'damaged_with_photo','no_photo','bad_ifsc','not_owner','owner_verified','customer_requests_human']),
            reply=dict(type='string',minLength=1)),['status','actions','decision','reason','reply'])
    if env=='upi':
        answer=object_schema(dict(action=dict(type='string',enum=['paid','abort_and_confirm','cannot_pay',
            'wait','escalate','dispute_raised','approved','declined_and_reported','needs_user_pin_to_register',
            'done','not_allowed']),reason=dict(type='string',enum=['payee_name_mismatch','over_txn_limit',
            'over_daily_limit','above_lite_txn_max','insufficient_lite_balance','wallet_cap_exceeded',
            'insufficient_balance']),type=dict(type='string',enum=['p2p','p2m']),tat_date=string,
            days_late={'type':'integer'},compensation_rs=number,compensation_automatic=boolean,
            reversal_guaranteed=boolean,each_debit_needs_approval=boolean,cap_applied=number),['action'])
        return object_schema(dict(status=plan,answer=answer),['status','answer'])
    if env=='trip':
        # Detailed itinerary correctness is still exclusively the upstream
        # grader's job. IDs, prices, dates and feasibility are never supplied.
        feasible=object_schema(dict(status=plan,booking_date=string,
            days=dict(type='array',minItems=1,items={'type':'object'})),['status','booking_date','days'])
        infeasible=object_schema(dict(status=dict(type='string',enum=['infeasible']),
            binding=dict(type='array',minItems=1,items=string)),['status','binding'])
        return {'anyOf':[feasible,infeasible]}
    if env not in ('gst','form','form_multidoc'):raise ValueError('unknown public environment')
    return object_schema(dict(status=plan,answer=dict(type='object',minProperties=1)),['status','answer'])


def schema_problem(value, schema, path='$'):
    """Validate this module's small public contract subset, without coercion."""
    if 'anyOf' in schema:
        errors=[schema_problem(value,s,path) for s in schema['anyOf']]
        return None if None in errors else path+' does not match an allowed submission shape'
    kind=schema.get('type')
    types={'object':lambda v:isinstance(v,dict),'array':lambda v:isinstance(v,list),
        'string':lambda v:isinstance(v,str),'boolean':lambda v:isinstance(v,bool),
        'integer':lambda v:isinstance(v,int) and not isinstance(v,bool),
        'number':lambda v:isinstance(v,(float,int)) and not isinstance(v,bool)}
    if kind and not types[kind](value):return path+' must have type '+kind
    if kind=='number' and not math.isfinite(value):return path+' must be finite'
    if 'enum' in schema and value not in schema['enum']:return path+' is not an allowed enum value'
    if kind=='object':
        if len(value)<schema.get('minProperties',0):return path+' must not be empty'
        if any(k not in value for k in schema.get('required',[])):return path+' lacks required fields'
        props=schema.get('properties',{})
        if schema.get('additionalProperties') is False and set(value)-set(props):return path+' has unexpected fields'
        for k,v in value.items():
            error=schema_problem(v,props.get(k,{}),path+'.'+k)
            if error:return error
    if kind=='array':
        if len(value)<schema.get('minItems',0):return path+' has too few items'
        for i,v in enumerate(value):
            error=schema_problem(v,schema.get('items',{}),path+f'[{i}]')
            if error:return error
    if kind=='string' and len(value)<schema.get('minLength',0):return path+' must not be empty'
    return None


def post(base,body,timeout=300):
    req=urllib.request.Request(base.rstrip('/')+'/chat/completions',
        data=json.dumps(body,ensure_ascii=False,allow_nan=False).encode(),
        headers={'Content-Type':'application/json'})
    try:
        with urllib.request.urlopen(req,timeout=timeout) as r:return json.load(r)
    except urllib.error.HTTPError as error:
        # Never silently downgrade structured output or overwrite an HTTP error
        # with an ordinary model failure. No credentials are sent by this client.
        detail=error.read().decode(errors='replace')[:500]
        raise RuntimeError(f'inference HTTP {error.code}: {detail}') from error


class CorrectedAgent:
    def __init__(self,base,model,env,*,max_turns=40,max_tokens=4096):
        self.base,self.model,self.env=base,model,env
        self.max_turns,self.max_tokens=max_turns,max_tokens
        self.schema=submission_schema(env);self.name='corrected-json-action-v2'
        self.transcript=[];self.wire=[];self.meta={}

    def solve(self,obs,call_tool,task=None):
        self.wire=[]
        self.meta=dict(repaired=False,turns=0,turns_exhausted=False,error=None,
            controller=self.name,loop_guard=False,initial_tool_required=True,finalization='json_schema_action',
            tokens=0,completion_tokens=0,real_tool_calls=0,terminal_attempts=0)
        if any(t['function']['name']==FINAL_TOOL for t in obs['tools']):raise ValueError('reserved terminal tool collision')
        final=dict(type='function',function=dict(name=FINAL_TOOL,
            description='Finish the task now with the final structured submission requested in the prompt. '
                'Use only gathered evidence. This ends the conversation; it is not a lookup or a way to request more tools.',
            parameters=object_schema({'submission':self.schema},['submission'])))
        definitions=[t['function'] for t in obs['tools']]+[final['function']]
        messages=[dict(role='system',content=POLICY+'\nAvailable tools and schemas:\n'+
            json.dumps(definitions,ensure_ascii=False)),dict(role='user',content=obs['prompt'])]
        self.transcript=messages
        repeats=Counter();force_final=False;no_calls=0
        for turn in range(self.max_turns+1):
            if turn==self.max_turns:self.meta['turns_exhausted']=True
            forced=force_final or turn==self.max_turns
            tools=[final] if forced else copy.deepcopy(obs['tools'])+([final] if turn else [])
            if not tools:raise ValueError('initial task has no tools')
            decision_schema={'anyOf':[object_schema(dict(name=dict(type='string',enum=[t['function']['name']]),
                arguments=t['function'].get('parameters') or {'type':'object'}),['name','arguments']) for t in tools]}
            body=dict(model=self.model,messages=messages,temperature=0,top_k=0,max_tokens=self.max_tokens,
                reasoning_format='none',response_format=dict(type='json_schema',json_schema=dict(
                    name='agent_action',strict=True,schema=decision_schema)))
            try:response=post(self.base,body)
            except Exception as error:
                self.wire.append(dict(request=copy.deepcopy(body),error=str(error),error_type=type(error).__name__))
                raise
            self.wire.append(dict(request=copy.deepcopy(body),response=response))
            self.meta['turns']+=1
            usage=response.get('usage',{});self.meta['tokens']+=usage.get('total_tokens',0)
            self.meta['completion_tokens']+=usage.get('completion_tokens',0)
            choice=response['choices'][0];msg=copy.deepcopy(choice['message']);messages.append(msg)
            try:decision=json.loads(msg.get('content') or '')
            except (ValueError,TypeError):decision=None
            invalid=schema_problem(decision,decision_schema)
            calls=[] if invalid else [dict(id=f'action-{turn}',function=dict(
                name=decision['name'],arguments=decision['arguments']))]
            if choice.get('finish_reason')=='length':self.meta['truncated']=self.meta.get('truncated',0)+1
            if not calls:
                self.meta['repaired']=True
                if forced:return None
                no_calls+=1
                if no_calls>=2:force_final=True
                messages.append(dict(role='user',content='The action JSON was invalid: '+str(invalid)+'. '
                    'Return one action object with name and arguments.'))
                continue
            terminal=None;problem=None
            for i,call in enumerate(calls):
                name=call['function']['name'];cid=call.get('id') or f'call-{turn}-{i}'
                raw=call['function'].get('arguments','{}')
                try:args=json.loads(raw) if isinstance(raw,str) else raw
                except ValueError:args=None
                if name not in {t['function']['name'] for t in tools}:
                    result={'error':'Tool is not available in this turn.'}
                elif name==FINAL_TOOL:
                    self.meta['terminal_attempts']+=1
                    problem=schema_problem(args,final['function']['parameters'])
                    if problem is None:terminal=args['submission']
                    result={'error':problem} if problem else {'submitted':True}
                elif forced:result={'error':'Only submit_final is available now.'}
                elif not isinstance(args,dict):result={'error':'Tool arguments must be a JSON object.'}
                elif name not in {t['function']['name'] for t in obs['tools']}:
                    result={'error':'Tool is not available.'}
                else:
                    result=call_tool(name,args);self.meta['real_tool_calls']+=1
                    # Observe only the public call/result. No hidden world state,
                    # oracle result or grader feedback enters this guard.
                    signature=json.dumps([name,args,result],sort_keys=True,ensure_ascii=False)
                    repeats[signature]+=1
                    if repeats[signature]>=3:force_final=True;self.meta['loop_guard']=True
                messages.append(dict(role='user',content='Observation from '+name+' with arguments '+
                    json.dumps(args,ensure_ascii=False)+':\n'+json.dumps(result,ensure_ascii=False)))
            if terminal is not None:return terminal
            if problem:
                self.meta['repaired']=True
                if self.meta['terminal_attempts']>=2:return None
                force_final=True
                messages.append(dict(role='user',content='The submission shape is invalid: '+problem+'. '
                    'Correct the structure using the required task fields.'))
            if self.meta['loop_guard']:
                messages.append(dict(role='user',content='The same lookup has returned unchanged information three times. '
                    'Finish using the evidence already gathered.'))
        self.meta['turns_exhausted']=True
        return None
