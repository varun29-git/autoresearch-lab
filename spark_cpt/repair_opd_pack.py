"""Repair the active pack without modifying its immutable parent or test sets."""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import re

from spark_cpt.opd_validation_contract import LANGS, balanced, digest, fingerprint, load_manifest
from spark_cpt.opd_validation_scoring import instruction_contract


def rows(path):
    with (gzip.open(path,'rt') if str(path).endswith('.gz') else open(path)) as source:
        for line in source:
            if line.strip():yield json.loads(line)


def language_of(text):
    import langdetect
    langdetect.DetectorFactory.seed=0
    if sum(c.isalpha() for c in text)<25:return 'uncertain',0.
    try:
        guess=langdetect.detect_langs(text)[0]
        return guess.lang,float(guess.prob)
    except langdetect.LangDetectException:return 'uncertain',0.


def build(args):
    import pyarrow.parquet as pq
    from agent_rl.protocol import Template
    from spark_cpt.rl_if import constraints, task_text
    previous=Path(args.previous);parent=json.loads((previous/'receipt.json').read_text())
    if digest(parent['files']['train']['path'])!=parent['files']['train']['sha256']:
        raise ValueError('parent training bytes changed')
    old_manifest=json.loads(Path(args.validation).read_text());load_manifest(args.validation)
    output=Path(args.output);output.mkdir(exist_ok=False)
    render=Template(args.template,args.tokenizer)
    raw={};ambiguous=set()
    for item in pq.read_table(args.instruction_raw).to_pylist():
        if item['key'] in raw and raw[item['key']]!=item:ambiguous.add(item['key'])
        else:raw[item['key']]=item
    contracts={};rejected=Counter();languages=Counter();counts=Counter();families=set();historical=set()
    historical_tasks=set();visited=set();cached_languages={}
    if getattr(args,'language_cache',None):
        cache=Path(args.language_cache);metadata=json.loads((cache/'receipt.json').read_text())
        if (digest(metadata['files']['train']['path'])!=metadata['files']['train']['sha256'] or
                metadata['source_hashes'].get(args.instruction_raw)!=digest(args.instruction_raw)):
            raise ValueError('language cache provenance changed')
        for row in rows(metadata['files']['train']['path']):
            if row.get('instruction_prefix'):
                key=row['id'].removeprefix('instruction-opd/').rsplit('/',1)[0]
                cached_languages[key]=(row['input_language'],row['input_language_confidence'])
    def qualify(key):
        if key not in contracts:
            item=raw[key];user=item['messages'][0]['content'];ids,kwargs=constraints(item['ground_truth'])
            row=dict(user=user,check='ifeval_g',gold=dict(instruction_id_list=ids,kwargs=kwargs))
            issue='ambiguous_upstream_key' if key in ambiguous else instruction_contract(row)
            lang,confidence=(cached_languages[key] if key in cached_languages else
                language_of(task_text(user,item['constraint']))) if not issue else ('not_checked',0.)
            if not issue and lang not in ('en','uncertain') and confidence>=.98:
                issue='source_task_not_english/'+lang
            contracts[key]=(issue,lang,confidence,row)
        return contracts[key]
    train=output/'train.jsonl.gz'
    with gzip.open(train,'wt',compresslevel=1) as target:
        for row in rows(parent['files']['train']['path']):
            historical.add(row['family'])
            if row['family'] not in visited:
                visited.add(row['family'])
                if row.get('instruction_prefix'):
                    historical_tasks.add(row['family'].removeprefix('if/'))
                elif row['objective']=='opd':
                    text=row.get('user') or render.tok.decode(row['prompt_ids'],skip_special_tokens=False).split('<|User|>',1)[-1].split('<｜end▁of▁sentence｜>',1)[0]
                    historical_tasks.add(fingerprint(re.split(r'\n\nGive the final answer',text)[0]))
            if row.get('instruction_prefix'):
                key=row['id'].removeprefix('instruction-opd/').rsplit('/',1)[0]
                issue,lang,confidence,_=qualify(key)
                if issue:rejected[issue]+=1;continue
                row=dict(row,input_language=lang,input_language_confidence=confidence)
                languages[lang]+=1
            target.write(json.dumps(row,separators=(',',':'))+'\n')
            families.add(row['family']);counts[row['budget_bucket']+'/'+row['mode']]+=1
        native=json.loads((Path(args.native_agents)/'receipt.json').read_text())
        native_path=native['files']['train']['path']
        if not native['admitted'] or digest(native_path)!=native['files']['train']['sha256']:
            raise ValueError('native actions are not admitted')
        for row in rows(native_path):
            target.write(json.dumps(row,separators=(',',':'))+'\n')
            families.add(row['family']);counts[row['budget_bucket']+'/'+row['mode']]+=1
    pools=dict(old_manifest['pools']);candidates=[]
    for row in rows(args.english_heldout):
        if row['lang']!='en' or row.get('target')!='en':continue
        key=row['id'].removeprefix('if_multi_upto5/')
        if key not in raw:continue
        issue,lang,confidence,contract=qualify(key)
        if issue or lang!='en' or confidence<.90:
            rejected['validation_english_contract_or_language']+=1;continue
        if row['user']!=contract['user'] or row['gold']!=contract['gold']:
            raise ValueError('held-out instruction differs from pinned source')
        task_hash=fingerprint(task_text(raw[key]['messages'][0]['content'],raw[key]['constraint']))
        family='if/'+task_hash
        if family in historical or family in families:raise ValueError('instruction held-out task was trained')
        if task_hash in historical_tasks:
            rejected['validation_task_seen_in_other_bucket']+=1;continue
        candidates.append(dict(row,family=family,split='monitor',pool='instructions',check='ifeval_g',
            gold=contract['gold'],prompt_ids=render.prompt([dict(role='user',content=row['user'])],[],mode=row['mode']),
            cap=8192 if row['mode']=='off' else 16384,validation_qualified=True,
            input_language=lang,input_language_confidence=confidence))
    count=min(96,len(candidates));count-=count%3
    if count<48:raise ValueError('insufficient clean English held-out instructions')
    instructions=balanced(candidates,count,lambda r:(r['mode'],len(r['gold']['instruction_id_list'])))
    for row in rows(pools['instructions']['path']):
        if row['lang']=='en':continue
        issue=instruction_contract(row)
        if issue:rejected['validation_native/'+issue]+=1;continue
        instructions.append(row)
    for lang in LANGS[1:]:
        selected=[r for r in instructions if r['lang']==lang]
        if len(selected)<12 or {r['mode'] for r in selected}!={'off','low','high'}:
            raise ValueError('native instruction coverage was lost')
    # Joint semantic + formatting checks use existing held-out authoritative
    # answers. Reused parents are labelled, never counted as new independent data.
    for pool in ('math','science'):
        original=[r for r in rows(pools[pool]['path']) if r['lang']=='en']
        for row in balanced(original,12,lambda r:r['mode']):
            user=row.get('user')
            if user is None:
                user=render.tok.decode(row['prompt_ids'],skip_special_tokens=False).split('<|User|>',1)[-1].split('<｜end▁of▁sentence｜>',1)[0]
            user=re.split(r'\n\nGive the final answer',user)[0]
            user+='\n\nReturn only a JSON object with the single key "answer". Put your final answer as a string in that field. Use the option letter for a multiple-choice question.'
            instructions.append(dict(row,id='semantic-instruction/'+row['id'],user=user,pool='instructions',
                check='ifeval_g',gold=dict(instruction_id_list=['detectable_format:json_format'],kwargs=[{}]),
                semantic_gold=dict(check='math' if pool=='math' else 'letter',gold=row['gold']),
                prompt_ids=render.prompt([dict(role='user',content=user)],[],mode=row['mode']),
                source='existing_heldout_'+pool+'_with_json_contract',validation_qualified=True))
    path=output/'instructions.jsonl'
    path.write_text(''.join(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n' for r in instructions))
    pools['instructions']=dict(path=str(path),sha256=digest(path),rows=len(instructions),
        families=len({r['family'] for r in instructions}),selection_eligible=True)
    manifest=dict(old_manifest,pools=pools,agent_protocol=dict(allow_commentary=True,distinct_stop_reasons=True),
        english_instruction_input_language_audited=True,semantic_instruction_cases=24,
        parent_validation_sha256=digest(args.validation),qualification_sha256=digest(__file__))
    (output/'validation.json').write_text(json.dumps(manifest,indent=2))
    sources=dict(parent.get('source_hashes',{}))
    for p in (previous/'receipt.json',args.validation,args.instruction_raw,args.english_heldout,
              Path(args.native_agents)/'receipt.json',native_path,__file__,
              Path(__file__).with_name('opd_validation_scoring.py')):sources[str(p)]=digest(p)
    receipt=dict(parent,counts=dict(counts),files=dict(train=dict(path=str(train),sha256=digest(train)),
        monitor=parent['files']['monitor']),source_hashes=sources,
        validation_manifest_sha256=digest(output/'validation.json'),parent_pack=str(previous),
        quality_rejections=dict(rejected),instruction_input_languages=dict(languages),
        historical_base_task_fingerprints=len(historical_tasks),
        native_agent_training='full-vocabulary supervised verified actions; never sent to stock teacher')
    (output/'receipt.json').write_text(json.dumps(receipt,indent=2))
    load_manifest(output/'validation.json',forbidden_families=families)
    print(json.dumps(dict(admitted=True,counts=dict(counts),rejected=dict(rejected),
                         instruction_languages=dict(languages),english_validation=count,
                         semantic_validation=24,instruction_validation=len(instructions))),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('previous','validation','instruction-raw','english-heldout','native-agents','template','tokenizer','output'):
        p.add_argument('--'+key,required=True)
    p.add_argument('--language-cache')
    build(p.parse_args())
