"""CPU preparation with grouped splits, exact call validation and state-verified references."""
from __future__ import annotations

import argparse
from collections import Counter,defaultdict
import copy
import hashlib
import json
from pathlib import Path
from functools import lru_cache

from agent_rl.environment import LANGS, NAMES, oracle_messages, scenario, digest, VERSION
from agent_rl.protocol import Template, decode_conversation


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8<<20),b''):h.update(block)
    return h.hexdigest()


def canonical(value):
    return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)


def normalized_tools(tools):
    out=[]
    for tool in tools or []:
        f=copy.deepcopy(tool.get('function',tool))
        if 'parameters_json' in f: f['parameters']=json.loads(f.pop('parameters_json'))
        out.append({'type':'function','function':f})
    return out


@lru_cache(maxsize=4096)
def validator(serialized):
    from jsonschema import Draft202012Validator
    schema=json.loads(serialized)
    def check_refs(value):
        if isinstance(value,dict):
            if '$ref' in value and not value['$ref'].startswith('#'):raise ValueError('external_schema_reference')
            for child in value.values():check_refs(child)
        elif isinstance(value,list):
            for child in value:check_refs(child)
    check_refs(schema)
    try:Draft202012Validator.check_schema(schema)
    except Exception as e:raise ValueError('unsupported_or_invalid_schema') from e
    return Draft202012Validator(schema)


def validate_conversation(messages, tools):
    from jsonschema import Draft202012Validator
    offered={}
    for t in tools:
        f=t['function'];name=f['name'];schema=f.get('parameters',{'type':'object','properties':{}})
        if name in offered:raise ValueError('duplicate_tool')
        if any(x in name.lower() for x in ('sequentialthink','think','thought')):
            raise ValueError('unverified_thinking_tool')
        offered[name]=validator(canonical(schema))
    pending=0;calls=0;assistant_turns=0;seen_user=False
    for m in messages:
        role=m['role']
        if role=='assistant':
            if pending:raise ValueError('missing_tool_result')
            assistant_turns+=1
            for call in m.get('tool_calls') or []:
                f=call['function'];name=f['name'];args=f.get('arguments',{})
                if isinstance(args,str):args=json.loads(args);f['arguments']=args
                if not isinstance(args,dict) or name not in offered:raise ValueError('unknown_or_invalid_call')
                if list(offered[name].iter_errors(args)):raise ValueError('gold_schema_violation')
                pending+=1;calls+=1
            if not m.get('content','').strip() and not m.get('tool_calls'):raise ValueError('empty_assistant')
        elif role=='tool':
            if pending<1:raise ValueError('orphan_tool_result')
            if not str(m.get('content','')).strip():raise ValueError('empty_tool_result')
            pending-=1
        elif role=='user':
            if pending:raise ValueError('user_before_tool_result')
            seen_user=True
        elif role!='system':raise ValueError('unknown_role')
    if pending or not seen_user or assistant_turns<2 or not calls:raise ValueError('incomplete_interaction')
    if messages[-1]['role']!='assistant' or not messages[-1].get('content','').strip() or messages[-1].get('tool_calls'):
        raise ValueError('missing_terminal_answer')
    # Conservative grouping: related translations/tool-schema families cannot
    # move across train/heldout, even when source record IDs were lost.
    family=digest(canonical(sorted([(n,v.schema) for n,v in offered.items()],key=lambda x:x[0])))
    return family,calls


def stripped_messages(turns):
    out=[]
    for t in turns:
        m={k:copy.deepcopy(v) for k,v in t.items() if k in ('role','content','tool_calls')}
        if m['role']=='developer':m['role']='system'
        m.setdefault('content','')
        out.append(m)
    return out


def packed_rows(root,limit):
    """Recover whole cached conversations; never reduce them to a next-call row."""
    import numpy as np
    counts=Counter()
    for cap in (4096,8192):
        for meta in sorted((Path(root)/f'stage-{cap}'/'shards').glob('part-*.segments.jsonl')):
            payload_path=meta.with_name(meta.name.replace('.segments.jsonl','.uint16'))
            payload=np.memmap(payload_path,dtype='<u2',mode='r').reshape(-1,cap)
            with meta.open() as f:
                for index,line in enumerate(f):
                    descriptor=json.loads(line)
                    for segment in descriptor['segments']:
                        doc=segment['document'];key=(doc['lang'],doc['source'])
                        if doc['lang']=='en' or doc['mode']!='off' or doc['source'] not in ('agentcs','agentv4','agentsearch'):continue
                        if counts[key]>=limit:continue
                        counts[key]+=1
                        ids=payload[index,segment['start']:segment['end']].tolist()
                        spans=segment['loss_spans']
                        yield dict(doc,ids=ids,loss_spans=spans,think_tokens=0,
                                   answer_tokens=sum(hi-lo for lo,hi in spans))
            del payload


def build(a):
    from tokenizers import Tokenizer
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    (out/'preparation.json').unlink(missing_ok=True)
    template=Template(a.template,a.tokenizer);tok=template.tok
    counts=Counter();rejects=Counter();seen=set();families=defaultdict(set);source_hashes={}
    handles={name:(out/(name+'.jsonl')).open('w') for name in ('sft-train','sft-monitor','rl-train','rl-monitor','rl-final')}
    def write(name,row):
        handles[name].write(canonical(row)+'\n');counts[f'{name}/{row["lang"]}/{row.get("category",row.get("domain",""))}']+=1
    # Reproducible worlds are grouped before making their language variants.
    for split,worlds in (('train',a.train_worlds),('monitor',24),('final',120)):
        for world in range(worlds):
            for lang in LANGS:
                s=scenario(world,lang,split)
                messages,tools,result=oracle_messages(s)
                rendered=template.render(messages,tools)
                if len(rendered['ids'])>a.length+1:raise ValueError('reference_exceeds_context')
                row=dict(rendered,id=s['id'],lang=lang,source=VERSION,category='verified',family=s['family'],verified=True)
                if split!='final':write('sft-train' if split=='train' else 'sft-monitor',row)
                write('rl-'+split,s)
    paths=[]
    if a.english:
        for source in ('en_agent2cs','en_agent4tc','en_agent4ka'):
            paths.extend(sorted(Path(a.english).glob(source+'-*.jsonl')))
    paths+= [Path(p) for p in a.native]
    accepted=Counter(); held=Counter()
    def parent_family(r):
        parts=r['parent_id'].split('/')
        return '/'.join(p for p in parts if p not in LANGS)
    if a.grounded_train:
        anchor_monitor=[]
        with Path(a.grounded_monitor).open() as f:
            anchor_monitor=[json.loads(line) for line in f if line.strip()]
        reserved={parent_family(r) for r in anchor_monitor if r.get('source')=='grounded_if_v1'}
        for split,path in (('train',a.grounded_train),('monitor',a.grounded_monitor)):
            source_hashes[path]=sha(path)
            with Path(path).open() as f:
                for line in f:
                    r=json.loads(line)
                    if r.get('source')!='grounded_if_v1' or r.get('mode')!='off':continue
                    family=parent_family(r)
                    if split=='train' and family in reserved:continue
                    key=(r['lang'],'grounded');bucket=accepted if split=='train' else held
                    if bucket[key]>=a.per_cell:continue
                    answer=r['verified_answers'][0]
                    if not r['unanswerable'] and answer not in r['user']:raise ValueError('unaligned_reading_anchor')
                    if r['unanswerable'] and '[No passage provided.]' not in r['user']:raise ValueError('invalid_abstention_anchor')
                    fmt=r['answer_format']
                    response={'plain':answer,'json':json.dumps({'answer':answer},ensure_ascii=False),
                              'bullet':'- '+answer,'tag':'<answer>'+answer+'</answer>'}[fmt]
                    rendered=template.render([{'role':'system','content':'Answer using only the supplied evidence in '+NAMES[r['lang']]+'.'},
                                              {'role':'user','content':r['user']},{'role':'assistant','content':response}],[])
                    if len(rendered['ids'])>a.length+1:continue
                    bucket[key]+=1;families[split].add('reading/'+family)
                    write('sft-'+split,dict(rendered,id=r['id'],lang=r['lang'],source=r['source'],category='grounded',
                                           family='reading/'+family,verified=False,aligned_reading=True))
    def sources():
        for path in paths:
            source_hashes[str(path)]=sha(path)
            yield str(path),(json.loads(line) for line in path.open())
        if a.packed:yield 'cached-packed-conversations',packed_rows(a.packed,a.per_cell*5)
    for source_path,input_rows in sources():
        for r in input_rows:
                try:
                    lang=r['lang']
                    source=r['source'];category='customer' if 'agent2cs' in source or source=='agentcs' else ('grounded' if 'agent4ka' in source or source=='agentsearch' else 'tools')
                    if accepted[lang,category]>=a.per_cell and held[lang,category]>=max(30,a.per_cell//10):continue
                    if lang not in LANGS:raise ValueError('unknown_language')
                    if 'ids' in r:
                        if r.get('mode')!='off':raise ValueError('non_off_archive_row')
                        messages,tools=decode_conversation(r,tok)
                    else:
                        messages=stripped_messages(r['turns']);tools=normalized_tools(r.get('tools',[]))
                    family,ncalls=validate_conversation(messages,tools)
                    from spark_cpt.identity_filter import identity_hit
                    from spark_cpt.target_language import answer_consistent
                    if identity_hit(messages,lang):raise ValueError('foreign_identity_claim')
                    if any(m['role']=='assistant' and m.get('content') and not answer_consistent(m['content'],lang) for m in messages):
                        raise ValueError('answer_script_mismatch')
                    # No world/task-family leaks, including all language variants.
                    split='monitor' if int(family[:8],16)%10==0 else 'train'
                    cap=a.per_cell if split=='train' else max(30,a.per_cell//10)
                    key=(lang,category)
                    bucket=accepted if split=='train' else held
                    if bucket[key]>=cap:continue
                    if 'ids' in r:
                        rendered={k:r[k] for k in ('ids','loss_spans','mode','think_tokens','answer_tokens')}
                        if rendered['ids'][0]!=0 or rendered['ids'][-1]!=1:raise ValueError('invalid_boundaries')
                        # Independently reconstructed spans must target exactly
                        # the assistant content and end marker in original rows.
                        # Re-render removes the default system duplication; use
                        # exact original token role boundaries to validate masks.
                        validate_original_spans(r,tok)
                    else:
                        if template.tok is None:raise ValueError('missing_tokenizer')
                        rendered=template.render(messages,tools)
                    if len(rendered['ids'])>a.length+1:raise ValueError('over_context')
                    if any(not 0<=x<65536 for x in rendered['ids']):raise ValueError('invalid_token')
                    identity=digest(canonical([r['id'],lang]))
                    if identity in seen:raise ValueError('duplicate_record')
                    seen.add(identity);bucket[key]+=1;families[split].add(family)
                    write('sft-'+split,dict(rendered,id=r['id'],lang=lang,source=source,category=category,
                                           family=family,verified=False,call_count=ncalls))
                except (ValueError,KeyError,TypeError,IndexError) as e:
                    rejects[str(e)[:100]]+=1
    for h in handles.values():h.close()
    (out/'preparation-audit.json').write_text(json.dumps({'counts':dict(counts),'rejects':dict(rejects)},indent=2))
    if families['train'] & families['monitor']:raise ValueError('family_leak')
    for lang in LANGS:
        for category in ('customer','tools','grounded'):
            if accepted[lang,category]<20:raise ValueError(f'insufficient qualified training cell: {lang}/{category}: {accepted[lang,category]}')
        if sum(v for (l,c),v in held.items() if l==lang)<2:raise ValueError(f'missing independent legacy monitor: {lang}')
    receipt=dict(schema='agent_preparation_v1',environment_version=VERSION,counts=dict(counts),rejects=dict(rejects),
                 sources=source_hashes,tokenizer_sha256=sha(a.tokenizer),template_sha256=sha(a.template),
                 context=a.length,train_families=len(families['train']),monitor_families=len(families['monitor']),
                 legacy_semantics='schema-and-boundary checked; backend policy semantics not independently verified',
                 template_language_quality='program-authored; independent human fluency qualification pending',
                 benchmark_contamination='upstream pretraining/SFT exposure unknown; internal new worlds are independent',
                 files={p.name:sha(p) for p in out.glob('*.jsonl')})
    (out/'preparation.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2))
    print(json.dumps(receipt,ensure_ascii=False),flush=True)
    return receipt


def validate_original_spans(row,tok):
    ids=row['ids'];spans=row['loss_spans'];mask=set()
    for lo,hi in spans:
        if not 0<lo<hi<=len(ids):raise ValueError('invalid_loss_span')
        if mask.intersection(range(lo,hi)):raise ValueError('overlapping_loss_spans')
        mask.update(range(lo,hi))
    expected=set();active=False
    bot=tok.token_to_id('<|Bot|>');roles={tok.token_to_id(x) for x in ('<|System|>','<|User|>','<|Tool|>','<|Developer|>')}
    close=tok.token_to_id('</think>');start=tok.token_to_id(BOS_TOKEN)
    for i,token in enumerate(ids):
        if token==bot:
            if i+1>=len(ids) or ids[i+1]!=close:raise ValueError('off_role_boundary')
            active=True
        elif token in roles or token==start:active=False
        elif active and token!=close:
            expected.add(i)
            if token==1:active=False
    if mask!=expected:raise ValueError('assistant_mask_mismatch')


BOS_TOKEN='<｜start▁of▁sentence｜>'


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--tokenizer',required=True)
    p.add_argument('--template',required=True);p.add_argument('--english');p.add_argument('--packed');p.add_argument('--native',nargs='*',default=[])
    p.add_argument('--grounded-train');p.add_argument('--grounded-monitor')
    p.add_argument('--length',type=int,default=8192);p.add_argument('--train-worlds',type=int,default=360)
    p.add_argument('--per-cell',type=int,default=700)
    return build(p.parse_args())


if __name__=='__main__':main()
