"""Prepare an immutable corrected training pack and a broad validation protocol.

Published development sources are labelled as development sources. Official
test splits and IndicIFEval-Trans are not consumed by this builder.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import gzip
import json
from pathlib import Path

from spark_cpt.opd_validation_contract import (SCHEMA, LANGS, MODES, IMAGE,
    balanced, canonical_choices, code_issues, digest, fingerprint, load_manifest)
from spark_cpt.opd_validation_scoring import instruction_contract


def rows(path):
    with Path(path).open() as source:
        for line in source:
            if line.strip():yield json.loads(line)


def user_text(row, tokenizer):
    if row.get('user') or row.get('question'):
        return row.get('user') or row['question']
    value = tokenizer.decode(row['prompt_ids'],skip_special_tokens=False)
    return value.split('<|User|>',1)[-1].split('<｜end▁of▁sentence｜>',1)[0]


def stable_mode(key):
    return MODES[int(hashlib.sha256(key.encode()).hexdigest()[:8],16)%3]


def build(args):
    import pyarrow.parquet as pq
    from agent_rl.protocol import Template
    from spark_cpt.rl_extract import last_boxed
    from spark_cpt.rl_if import task_text
    old = Path(args.previous)
    receipt = json.loads((old/'receipt.json').read_text())
    for split in ('train','monitor'):
        if digest(old/(split+'.jsonl')) != receipt['files'][split]['sha256']:
            raise ValueError('previous admitted pack changed')
    output = Path(args.output);output.mkdir(exist_ok=False)
    render = Template(args.template,args.tokenizer)
    counts,rejected = Counter(),Counter()
    train_families,train_questions = set(),set()
    sources = {str(old/'receipt.json'):digest(old/'receipt.json')}
    audit=json.loads(Path(args.code_clusters).read_text())
    for path,sha in audit['source_hashes'].items():
        if digest(path)!=sha:raise ValueError('cluster source changed')
    keep=set(audit['train_keep_families']);allowed=set(audit['monitor_allowed_families'])
    clusters=audit['family_to_cluster']
    review=json.loads(Path(args.code_review).read_text())
    quarantine=set(review['quarantine']);casefold=set(review['casefold'])
    sources[str(args.code_clusters)]=digest(args.code_clusters)
    sources[str(args.code_review)]=digest(args.code_review)
    train_path=output/('train.jsonl.gz' if args.compress_train else 'train.jsonl')
    def code_row(row):
        original=row['family']
        if original not in allowed or original in quarantine:return None
        gold=dict(row['gold'],checker='tokens_casefold' if original in casefold else 'tokens')
        return dict(row,family=clusters[original],gold=gold,validation_qualified=True)
    def remember(path):
        sources[str(path)] = digest(path)
    def emit_train(target,row):
        train_families.add(row['family'])
        if row['objective']=='opd':train_questions.add(fingerprint(user_text(row,render.tok)))
        target.write(json.dumps(row,separators=(',',':'))+'\n')
        counts[row['budget_bucket']+'/'+row['mode']] += 1
    new_if = Path(args.instructions)
    if_receipt = json.loads((new_if/'receipt.json').read_text())
    if digest(new_if/'train.jsonl') != if_receipt['files']['train']['sha256']:
        raise ValueError('expanded instruction source changed')
    remember(new_if/'receipt.json');remember(new_if/'train.jsonl')
    with (gzip.open(train_path,'wt',compresslevel=1) if args.compress_train else train_path.open('w')) as target:
        for row in rows(old/'train.jsonl'):
            if row['budget_bucket']=='code':
                if row['family'] not in keep or row['family'] in quarantine:
                    rejected['train_code_cluster_or_contract']+=1;continue
                row=dict(row,family=clusters[row['family']])
            if row.get('instruction_prefix'):
                continue
            if row['objective']=='opd':
                text = user_text(row,render.tok)
                if IMAGE.search(text):
                    rejected['train_missing_image/'+row['budget_bucket']] += 1;continue
                if row['budget_bucket']=='code' and row.get('gold') and code_issues(text,row['gold']):
                    # A well-formed nonunique problem remains useful as an OPD
                    # prompt; its invalid exact-output gold must not claim qualification.
                    row = {k:v for k,v in row.items() if k not in ('gold','check','reference_passed_all_cases','empty_program_failed','full_case_count')}
                    row.update(rlvr_gold_qualified=False,qualification='prompt_only_special_checker_required')
                    rejected['train_code_gold_quarantined'] += 1
            emit_train(target,row)
        for row in rows(new_if/'train.jsonl'):
            emit_train(target,row)
    required={b+'/'+m for b in ('math','science','code','agentic_customer_service','indic_retention') for m in MODES}
    if required-set(counts) or any(counts[k]<2 for k in required):
        raise ValueError('corrected training pack lacks required bucket/mode coverage')
    candidates = defaultdict(list)
    for row in rows(old/'monitor.jsonl'):
        bucket = row['budget_bucket']
        if row['family'] in train_families:
            raise ValueError('existing monitor family overlaps corrected training')
        if row['objective']=='replay':
            candidates['native_replay'].append(row)
        elif row['objective']=='agent_episode':
            continue  # Rebuilt below from all eight languages in the registry.
        elif bucket=='code' and row.get('reference_passed_all_cases'):
            text = user_text(row,render.tok)
            if code_issues(text,row['gold']):
                rejected['monitor_code_contract'] += 1;continue
            row=code_row(row)
            if row:candidates['code'].append(row)
        elif bucket=='math' and row.get('rlvr_gold_qualified') is True:
            candidates['math_foundation'].append(dict(row,validation_qualified=True))
    for expansion_path in args.code_expansion:
        expansion=Path(expansion_path)
        expanded=json.loads((expansion/'receipt.json').read_text())
        if not expanded['admitted'] or digest(expansion/'parents.jsonl')!=expanded['files']['parents']['sha256']:
            raise ValueError('expanded code monitor not qualified')
        remember(expansion/'parents.jsonl');remember(expansion/'receipt.json')
        for parent in rows(expansion/'parents.jsonl'):
            if code_issues(parent['user'],parent['gold']):
                rejected['expanded_code_contract']+=1;continue
            for mode in MODES:
                row=code_row(dict(id='deepcoder/'+parent['family']+'/'+mode,
                    family=parent['family'],source=parent['source'],split='monitor',lang='en',target='en',
                    mode=mode,objective='opd',budget_bucket='code',pool='code',check='code',
                    prompt_ids=parent['prompts'][mode],gold=parent['gold'],
                    reference_passed_all_cases=True,full_case_count=parent['full_case_count']))
                if row:candidates['code'].append(row)
    def prompt_row(key,family,user,mode,*,pool,lang='en',target=None,**extra):
        return dict(id=key,family=family,user=user,split='monitor',lang=lang,target=target or lang,
            mode=mode,pool=pool,objective='opd',budget_bucket=pool,
            prompt_ids=render.prompt([dict(role='user',content=user)],[],mode=mode),
            cap=8192 if mode=='off' else 16384,validation_qualified=True,**extra)
    remember(args.math_development)
    for item in pq.read_table(args.math_development).to_pylist():
        answer = last_boxed(item['solution'])
        if not answer or IMAGE.search(item['problem']):continue
        family = 'math-development/'+fingerprint(item['problem'])
        mode = stable_mode(family)
        candidates['math_advanced'].append(prompt_row(family+'/'+mode,family,
            item['problem']+'\n\nGive the final answer in \\boxed{...}.',mode,pool='math',
            source='DigitalLearningGmbH/MATH-lighteval:train-development',check='math',gold=answer,
            difficulty=item.get('level'),topic=item.get('type')))
    science_rows=pq.read_table(args.science_development).to_pylist()
    english_labels={r['id']:canonical_choices(r['choices'],r['answerKey'])[2] for r in science_rows}
    science_root=Path(args.science_development).parents[2]
    for lang in LANGS:
        path=Path(args.science_development) if lang=='en' else science_root/lang/'validation/0.parquet'
        remember(path)
        for item in pq.read_table(path).to_pylist():
            labels,texts,gold = canonical_choices(item['choices'],item['answerKey'])
            if english_labels.get(item['id'])!=gold:
                rejected['science_translation_label_mismatch/'+lang]+=1;continue
            family = 'arc-development/'+item['id'];mode=stable_mode(family+'/'+lang)
            question = item['question']+'\n\n'+'\n'.join(k+': '+v for k,v in zip(labels,texts))
            question += '\n\nGive the final answer as Answer: followed by its option letter.'
            candidates['science_'+lang].append(prompt_row(family+'/'+lang+'/'+mode,family,question,mode,
                pool='science',lang=lang,source='arc-challenge-indic:validation-development',check='letter',
                gold=gold,allowed_choices=labels,source_answer_key=item['answerKey']))
    # Recover the same underlying-task family IDs used by instruction admission.
    held = list(rows(args.english_instructions))
    keys = {r['id'].removeprefix('if_multi_upto5/'):r for r in held}
    remember(args.english_instructions);remember(args.instruction_raw)
    for batch in pq.ParquetFile(args.instruction_raw).iter_batches(batch_size=128):
        for raw in batch.to_pylist():
            if raw['key'] not in keys:continue
            row = keys[raw['key']]
            if row['lang']!='en' or row.get('target')!='en' or instruction_contract(row):
                rejected['english_instruction_contract'] += 1;continue
            family = 'if/'+fingerprint(task_text(raw['messages'][0]['content'],raw['constraint']))
            if family in train_families:
                raise ValueError('instruction development parent leaked into training')
            candidates['instructions_en'].append(prompt_row(row['id'],family,row['user'],row['mode'],
                pool='instructions',check='ifeval_g',gold=row['gold'],source=row['source']))
    upstream = Path(args.indic_upstream)
    upstream_receipt = json.loads((upstream/'receipt.json').read_text())
    checker_sources = {}
    import open_instruct.IFEvalG.instructions_registry as if_registry
    import indicnlp.tokenize.sentence_tokenize as indic_tokenizer
    for directory in (Path(if_registry.__file__).parent,Path(indic_tokenizer.__file__).parent):
        for source in directory.rglob('*.py'):
            checker_sources[str(source)]=digest(source)
    for item in upstream_receipt['files']:
        if digest(item['path']) != item['sha256']:
            raise ValueError('pinned IndicIFEval content changed')
        sources[item['path']] = item['sha256']
        if item['path'].endswith('.py'):checker_sources[item['path']]=item['sha256']
    for lang in LANGS[1:]:
        path = upstream/'data/indicifeval-ground'/f'{lang}-00000-of-00001.parquet'
        for item in pq.read_table(path).to_pylist():
            if item.get('resp_lang') not in ('src',lang):
                rejected['unsupported_indic_response_language'] += 1;continue
            kwargs = [{k:(int(v) if isinstance(v,float) and v.is_integer() else v)
                       for k,v in spec.items() if v is not None} for spec in item['kwargs']]
            instruction_ids=list(item['instruction_id_list'])
            names=dict(hi='Hindi',bn='Bengali',ta='Tamil',te='Telugu',kn='Kannada',mr='Marathi',gu='Gujarati')
            user=item['prompt']
            if 'language:response_language' not in instruction_ids:
                user+='\n\nWrite your entire response in '+names[lang]+'.'
                instruction_ids.append('language:response_language');kwargs.append(dict(language=lang))
            family = 'indicifeval-ground/'+lang+'/'+str(item['key']);mode=stable_mode(family)
            row = prompt_row(family+'/'+mode,family,user,mode,pool='instructions',
                lang=lang,check='indicifeval',gold=dict(instruction_id_list=instruction_ids,kwargs=kwargs),
                source='ai4bharat/IndicIFEval:ground-development-language-explicit')
            issue = instruction_contract(row)
            if issue:
                rejected['indic_instruction/'+lang+'/'+issue] += 1;continue
            candidates['instructions_'+lang].append(row)
    remember(args.agent_registry)
    agent_groups=defaultdict(list)
    for task in rows(args.agent_registry):
        if task['split']!='monitor' or task['lang'] not in LANGS or task['family'] in train_families:
            raise ValueError('invalid/overlapping agent monitor task')
        agent_groups[task['lang'],task['kind']].append(task)
    for lang in LANGS:
        groups=sorted((k,v) for k,v in agent_groups.items() if k[0]==lang)
        if len(groups)<12:raise ValueError('missing customer workflow coverage')
        for i,((_,kind),tasks) in enumerate(groups):
            task=sorted(tasks,key=lambda t:hashlib.sha256(t['id'].encode()).digest())[0]
            mode=MODES[(i+LANGS.index(lang))%3]
            candidates['agent_episodes'].append(dict(id='episode/'+task['id']+'/'+mode,
                family=task['family'],split='monitor',lang=lang,target=lang,mode=mode,
                episode_task={k:task[k] for k in ('id','lang','kind')},validation_qualified=True,
                workflow=kind,domain=task.get('domain'),objective='agent_episode'))
    selected={}
    stratify=lambda r:(r['mode'],r.get('source',''))
    selected['math']=balanced(candidates['math_foundation'],48,stratify)+balanced(candidates['math_advanced'],48,
                         lambda r:(r['mode'],r.get('difficulty',''),r.get('topic','')))
    # Same held-out problems in all modes permit paired mode comparisons.
    # Confidence intervals cluster the three executions by their real parent.
    parents=balanced(candidates['code'],48,lambda r:r.get('source',''))
    selected['code']=[]
    for parent in parents:
        variants={r['mode']:r for r in candidates['code'] if r['family']==parent['family']}
        if set(variants)!=set(MODES):raise ValueError('code parent lacks all three modes')
        selected['code'].extend(variants[m] for m in MODES)
    selected['science']=balanced(candidates['science_en'],96,stratify)
    for lang in LANGS[1:]:
        part=balanced(candidates['science_'+lang],12,stratify)
        if len(part)!=12:raise ValueError('science language development coverage missing: '+lang)
        selected['science'].extend(part)
    selected['instructions']=balanced(candidates['instructions_en'],96,
        lambda r:(r['mode'],len(r['gold']['instruction_id_list']),r['gold']['instruction_id_list'][0]))
    for lang in LANGS[1:]:
        part=balanced(candidates['instructions_'+lang],24,
            lambda r:(r['mode'],r['gold']['instruction_id_list'][0]))
        if len(part)!=24:raise ValueError('insufficient independently checked Indic instructions: '+lang)
        selected['instructions'].extend(part)
    # Agent language variants are correlated. All are retained in traces, but
    # selection statistics cluster them by the 36 parameter-world families.
    selected['agent_episodes']=candidates['agent_episodes']
    selected['native_replay']=[]
    for lang in LANGS[1:]:
        for mode in MODES:
            cell=[r for r in candidates['native_replay'] if r['lang']==lang and r['mode']==mode]
            cell.sort(key=lambda r:hashlib.sha256(r['id'].encode()).digest())
            selected['native_replay'].extend(cell[:8])
    for lang in LANGS[1:]:
        visible=sum(hi-lo for row in selected['native_replay'] if row['lang']==lang for lo,hi in row['loss_spans'])
        if visible<1024:raise ValueError('native retention evidence too small for '+lang)
    for pool,minimum in [('math',96),('code',144),('science',180),('instructions',264),('agent_episodes',96),('native_replay',21)]:
        if len(selected[pool])<minimum:
            raise ValueError('validation coverage too small: '+pool)
    pools={}
    for pool,items in selected.items():
        for row in items:
            if row['family'] in train_families:
                raise ValueError('selected validation parent overlaps training: '+row['id'])
            if row.get('prompt_ids') and fingerprint(user_text(row,render.tok)) in train_questions:
                raise ValueError('selected validation prompt overlaps training: '+row['id'])
            if row.get('prompt_ids') and len(row['prompt_ids'])>8192:
                raise ValueError('validation prompt exceeds admitted context room')
            row.setdefault('cap',8192 if row['mode']=='off' else 16384)
        path=output/(pool+'.jsonl')
        with path.open('w') as target:
            for row in items:target.write(json.dumps(row,separators=(',',':'))+'\n')
        pools[pool]=dict(path=str(path),sha256=digest(path),rows=len(items),
            families=len({r['family'] for r in items}),selection_eligible=pool!='native_replay')
    manifest=dict(schema=SCHEMA,admitted=True,pools=pools,checker_sources=checker_sources,
        source_hashes=sources,upstream_code_revision=upstream_receipt['code_revision'],
        upstream_data_revision=upstream_receipt['data_revision'],
        development_sources=True,official_test_splits_consumed=False,
        inference_temperature=.6,response_caps=dict(off=8192,low=16384,high=16384),
        language_detector_seed=0,indic_development_explicit_response_language=True,
        raw_generations_retained=True,selection='domain_macro_with_domain_regression_safeguards')
    (output/'validation.json').write_text(json.dumps(manifest,indent=2))
    # Existing startup validation accepts a prepared-pack receipt, and hashes
    # every source before any GPU rollout. Selection data is separately versioned.
    pack=dict(schema='prepared_five_bucket_opd_pack_v2',admitted=True,counts=dict(counts),
        rejected=dict(rejected),parent_split_overlap=False,missing_cells=[],
        files={'train':dict(path=str(train_path),sha256=digest(train_path)),
               'monitor':dict(path=str(output/'code.jsonl'),sha256=digest(output/'code.jsonl'))},
        source_hashes=sources,science_gold_admitted_for_rlvr=False,
        model_inference_performed=False,validation_manifest_sha256=digest(output/'validation.json'))
    (output/'receipt.json').write_text(json.dumps(pack,indent=2))
    load_manifest(output/'validation.json',forbidden_families=train_families)
    print(json.dumps(dict(output=str(output),train_counts=dict(counts),rejected=dict(rejected),
                         validation={p:dict(rows=s['rows'],families=s['families']) for p,s in pools.items()})),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for name in ('previous','instructions','code-clusters','code-review','template','tokenizer','math-development',
                 'science-development','english-instructions','instruction-raw','indic-upstream','agent-registry','output'):
        parser.add_argument('--'+name,required=True)
    parser.add_argument('--code-expansion',action='append',required=True)
    parser.add_argument('--compress-train',action='store_true')
    build(parser.parse_args())
