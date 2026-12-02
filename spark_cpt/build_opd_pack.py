"""Freeze question prompts, agent episodes and native replay into one OPD pack."""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import re


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8<<20), b''):h.update(block)
    return h.hexdigest()


def grams(text):
    words=re.findall(r'\w+',text.lower())
    return {hashlib.sha256(' '.join(words[i:i+13]).encode()).digest() for i in range(len(words)-12)}


def build(a):
    import numpy as np
    import pyarrow.parquet as pq
    from agent_rl.protocol import Template
    from spark_cpt.opd_objective import SharedSupport
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    if (out/'train.jsonl').exists():raise ValueError('immutable output already exists')
    render=Template(a.template,a.tokenizer);doc=json.loads(Path(a.support).read_text())
    support=SharedSupport(tuple(doc['input_ids']),tuple(doc['generation_ids']),doc['tokenizer_sha256'],doc['id_map_sha256'])
    if sha(a.tokenizer) != support.tokenizer_sha256:
        raise ValueError('tokenizer/support mismatch')
    qualified_inputs=[]
    parent_receipt=Path(a.parents).with_suffix('.receipt.json')
    if json.loads(parent_receipt.read_text())['output_sha256'] != sha(a.parents):
        raise ValueError('parent intake hash differs')
    qualified_inputs.append(parent_receipt)
    for directory in [a.code, *getattr(a,'extra_code',())]:
        receipt_path=Path(directory,'receipt.json')
        receipt=json.loads(receipt_path.read_text())
        for split in ('train','monitor','final'):
            path=Path(directory,split+'.jsonl')
            if sha(path) != receipt['output_sha256'][split]:
                raise ValueError('code intake content differs from its qualification receipt')
            qualified_inputs.append(path)
        qualified_inputs.append(receipt_path)
    retention_receipt=Path(a.retention,'receipt.json')
    retention=json.loads(retention_receipt.read_text())
    if not retention['admitted']:raise ValueError('native retention not admitted')
    for split in ('train','monitor'):
        path=Path(a.retention,'indic-retention-'+split+'.jsonl')
        if sha(path) != retention['files'][split]['sha256']:raise ValueError('native retention changed')
        qualified_inputs.append(path)
    qualified_inputs.append(retention_receipt)
    banned=set();benchmark_sources=[]
    for root in a.bench_roots:
        for p in sorted(Path(root).rglob('*.parquet')):
            name=str(p).lower()
            if not ('bench_' in name or 'test' in p.name or '/test/' in name or 'aime' in name or 'math-lighteval' in name):continue
            try:
                columns=[c for c in ('question','problem','prompt','original_question') if c in pq.read_schema(p).names]
                if not columns:continue
                for batch in pq.ParquetFile(p).iter_batches(batch_size=128,columns=columns):
                    for row in batch.to_pylist():
                        for value in row.values():
                            if isinstance(value,str):banned.update(grams(value))
                benchmark_sources.append(dict(path=str(p),sha256=sha(p)))
            except (OSError,ValueError):raise
    if len(banned)<1000:raise ValueError('benchmark exclusion registry incomplete')
    counts=Counter();rejected=Counter();families={s:set() for s in ('train','monitor','final')};ids=set()
    handles={s:(out/(s+'.jsonl')).open('w') for s in families}

    def emit(row):
        if row['id'] in ids:rejected['duplicate_id']+=1;return
        ids.add(row['id']);split=row['split'];families[split].add(row['family'])
        handles[split].write(json.dumps(row,separators=(',',':'))+'\n')
        counts[split+'/'+row['budget_bucket']+'/'+row['mode']]+=1

    def fold(family):
        n=int(family[:8],16)%20
        return 'monitor' if n==0 else ('final' if n==1 else 'train')

    try:
        with gzip.open(a.parents,'rt') as source:
            for line in source:
                r=json.loads(line);question=r['question']
                if grams(question)&banned:rejected['benchmark_overlap']+=1;continue
                if render.forged(question):rejected['special_token_in_question']+=1;continue
                for mode in ('off','low','high'):
                    user=question+('\n\nGive the final answer in \\boxed{...}.' if r['budget_bucket']=='math' else '')
                    prompt=render.prompt([{'role':'user','content':user}],[],mode=mode)
                    try:support.check_prefix(prompt)
                    except ValueError:rejected['teacher_incompatible']+=1;continue
                    if len(prompt)>4096:rejected['long_prompt']+=1;continue
                    emit(dict(r,id=r['id']+'/'+mode,split=fold(r['family']),lang='en',target='en',mode=mode,
                              pool=r['budget_bucket'],objective='opd',prompt_ids=prompt,
                              cap={'off':1024,'low':4096,'high':8192}[mode]))
        for split in families:
            path=Path(a.code)/(split+'.jsonl')
            with path.open() as source:
                for line in source:emit(json.loads(line))
        # A completed bounded intake can be merged with an earlier complete
        # qualification. Parent IDs make the union deterministic and disjoint.
        for directory in getattr(a, 'extra_code', ()):
            for split in families:
                with Path(directory, split+'.jsonl').open() as source:
                    for line in source:
                        emit(json.loads(line))
        for split in ('train','monitor'):
            with Path(a.retention, 'indic-retention-'+split+'.jsonl').open() as source:
                for line in source:emit(json.loads(line))
        if getattr(a,'instructions',None):
            directory=Path(a.instructions);instruction_receipt=directory/'receipt.json'
            qualified=json.loads(instruction_receipt.read_text())
            path=directory/'train.jsonl'
            if sha(path)!=qualified['files']['train']['sha256']:raise ValueError('instruction intake changed')
            for source_path,expected in qualified['source_hashes'].items():
                if sha(source_path)!=expected:raise ValueError('instruction source changed')
            qualified_inputs.extend([path,instruction_receipt])
            with path.open() as source:
                for line in source:emit(json.loads(line))
        for split in families:
            with Path(a.agent,'rl-'+split+'.jsonl').open() as source:
                for line in source:
                    task=json.loads(line)
                    if task['lang']!='en':continue
                    for mode in ('off','low','high'):
                        emit(dict(id='episode/'+task['id']+'/'+mode,family=task['family'],split=split,
                            lang='en',mode=mode,budget_bucket='agentic_customer_service',objective='agent_episode',
                            episode_task={k:task[k] for k in ('id','lang','kind')},
                            generalization_scope='parameter_world_holdout_not_new_workflow_families'))
        # Existing audited English tool/customer conversations broaden the
        # catalog beyond the bounded backend's twelve executable workflows.
        payloads={}
        with Path(a.hard_index).open() as source:
            for line in source:
                r=json.loads(line)
                if r['lang']!='en':continue
                key=r['file']
                if key not in payloads:
                    payloads[key]=np.memmap(key,dtype='<u2',mode='r').reshape(-1,r['cap'])
                tokens=payloads[key][r['row'],r['start']:r['end']].tolist()
                text=render.tok.decode(tokens,skip_special_tokens=False)
                block=re.search(r'<tools>(.*?)</tools>',text,re.S)
                tools=[json.loads(l) for l in block.group(1).splitlines() if l.strip()] if block else []
                schemas=sorted((t.get('function',t)['name'],t.get('function',t).get('parameters',{})) for t in tools)
                family=hashlib.sha256(json.dumps(schemas,sort_keys=True).encode()).hexdigest()
                split='monitor' if int(family[:8],16)%20==0 else 'train'
                spans=r['loss_spans'];selected=sorted({0,len(spans)//2,len(spans)-1})
                for i in selected:
                    lo,hi=spans[i];prompt=tokens[:lo]
                    if len(prompt)>8192:continue
                    try:support.check_prefix(prompt)
                    except ValueError:continue
                    emit(dict(id='agent-reference-prefix/'+r['id']+'/'+r['mode']+'/'+str(i),family=family,
                        split=split,lang='en',mode=r['mode'],budget_bucket='agentic_customer_service',
                        objective='opd',prompt_ids=prompt,cap={'off':1024,'low':4096,'high':8192}[r['mode']],
                        source='previously_audited_full_agent_conversation',
                        outcome_verification='teacher_OPD_only_not_executable_RL_gold'))
    finally:
        for handle in handles.values():handle.close()
    overlap=any(families[x]&families[y] for x in families for y in families if x!=y)
    required={s+'/'+b+'/'+m for s in ('train','monitor') for b in ('agentic_customer_service','math','code','science','indic_retention') for m in ('off','low','high')}
    missing=sorted(required-set(counts));admitted=not overlap and not missing
    result=dict(schema='prepared_five_bucket_opd_pack_v1',counts=dict(counts),rejected=dict(rejected),
        missing_cells=missing,parent_split_overlap=overlap,admitted=admitted,
        files={s:dict(path=str(out/(s+'.jsonl')),sha256=sha(out/(s+'.jsonl'))) for s in families},
        benchmark_registry_sources=benchmark_sources,benchmark_exclusion_fingerprints=len(banned),
        source_hashes={str(p):sha(p) for p in (a.parents,a.support,a.tokenizer,a.template,a.hard_index,*qualified_inputs)},
        science_gold_admitted_for_rlvr=False,model_inference_performed=False)
    (out/'receipt.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
    return admitted


def main():
    p=argparse.ArgumentParser()
    for n in ('parents','code','retention','agent','hard-index','support','template','tokenizer','output'):p.add_argument('--'+n,required=True)
    p.add_argument('--extra-code', nargs='*', default=[])
    p.add_argument('--instructions')
    p.add_argument('--bench-roots',nargs='+',required=True);a=p.parse_args();return 0 if build(a) else 2


if __name__=='__main__':raise SystemExit(main())
