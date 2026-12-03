"""Prepare train-only, verifier-bound RLVR artifacts on a CPU worker."""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import random
import re
import urllib.request

from spark_cpt.opd_validation_contract import digest, fingerprint, load_manifest, canonical_choices, IMAGE, code_issues
from spark_cpt.rlvr_policy import MODES, LANGS, canonical, parent_counts


def records(path):
    with (gzip.open(path,'rt') if str(path).endswith('.gz') else Path(path).open()) as source:
        for line in source:
            if line.strip():
                yield json.loads(line)


def fetch_science(destination):
    """Only public upstream *train* files, pinned to a resolved commit and LFS SHA."""
    destination=Path(destination);destination.mkdir(parents=True,exist_ok=True)
    receipt=destination/'public-sources.json'
    if receipt.exists():
        result=json.loads(receipt.read_text())
        for item in result:
            if digest(item['path'])!=item['sha256']:
                raise ValueError('cached public science file changed')
        return result
    result=[]
    for repo in ('allenai/ai2_arc','allenai/sciq'):
        with urllib.request.urlopen('https://huggingface.co/api/datasets/'+repo+'?blobs=true',timeout=60) as response:
            metadata=json.load(response)
        revision=metadata['sha']
        for item in metadata['siblings']:
            name=item['rfilename']
            if not name.endswith('.parquet') or not re.search(r'(^|/)train-',name):
                continue
            if repo.endswith('ai2_arc') and not name.startswith(('ARC-Challenge/','ARC-Easy/')):
                continue
            expected=item.get('lfs',{}).get('sha256')
            if not expected:
                raise ValueError('public source lacks upstream SHA256')
            path=destination/(repo.replace('/','--')+'--'+name.replace('/','--'))
            if not path.exists():
                url='https://huggingface.co/datasets/'+repo+'/resolve/'+revision+'/'+name
                temporary=path.with_suffix('.partial')
                with urllib.request.urlopen(url,timeout=120) as response, temporary.open('wb') as target:
                    while block:=response.read(1<<20):target.write(block)
                if digest(temporary)!=expected:raise ValueError('public download checksum mismatch')
                temporary.replace(path)
            if digest(path)!=expected:raise ValueError('public source checksum mismatch')
            result.append(dict(repository=repo,revision=revision,upstream_path=name,path=str(path),
                               sha256=expected,source_split='train'))
    if len(result)!=3:raise ValueError('expected ARC-Easy, ARC-Challenge and SciQ train files')
    receipt.write_text(json.dumps(result,indent=2)+'\n')
    return result


def build(args):
    import pyarrow.parquet as pq
    from agent_rl.protocol import Template
    from spark_cpt.rl_if import constraints
    from spark_cpt.opd_validation_scoring import instruction_contract
    from spark_cpt.rl_extract import last_boxed
    output=Path(args.output)
    if output.exists():raise ValueError('RLVR data output must be a new immutable directory')
    source_receipt=json.loads(Path(args.receipt).read_text())
    if not source_receipt.get('admitted') or digest(args.train)!=source_receipt['files']['train']['sha256']:
        raise ValueError('OPD source is not the admitted frozen train pack')
    manifest,monitor=load_manifest(args.validation)
    forbidden={r['family'] for rows in monitor.values() for r in rows}
    texts={fingerprint(r.get('user') or r.get('question') or '') for rows in monitor.values() for r in rows}
    render=Template(args.template,args.tokenizer)
    rejected=Counter();rows=[];seen=set();sources={}
    def remember(path):sources[str(path)]=digest(path)
    for path in (args.train,args.receipt,args.validation,args.tokenizer,args.template,args.if_raw,args.agent_registry,args.math_train):
        remember(path)
    def emit(row):
        if row['family'] in forbidden:
            rejected['monitor_family']+=1;return
        text=row.get('user') or row.get('question')
        if text and fingerprint(text) in texts:
            rejected['monitor_question']+=1;return
        if row['id'] in seen:
            rejected['duplicate_view']+=1;return
        if row['split']!='train' or row['mode'] not in MODES:
            raise ValueError('invalid RLVR training split/mode')
        if row.get('check')=='math':
            from spark_cpt.rlvr_verifiers import gold_expression
            try:gold_expression(row['gold'])
            except ValueError:
                rejected['unparseable_authoritative_math_gold']+=1;return
        if text and (IMAGE.search(text) or render.forged(text)):
            rejected['missing_asset_or_forged_protocol']+=1;return
        if row['rlvr_bucket']!='indic_retention' and row.get('prompt_ids'):
            if len(row['prompt_ids'])+8192>32769:
                rejected['long_prompt']+=1;return
        seen.add(row['id']);rows.append(row)
    active=list(records(args.train))
    if_keys={r['id'].removeprefix('instruction-opd/').rsplit('/',1)[0]:r['family']
             for r in active if r.get('instruction_prefix')}
    raw_if={}
    for batch in pq.ParquetFile(args.if_raw).iter_batches(batch_size=256):
        for raw in batch.to_pylist():
            if raw['key'] in if_keys:raw_if[raw['key']]=raw
    agent_families={r['family'] for r in active if r['objective']=='agent_episode'}
    for row in active:
        bucket=row['budget_bucket']
        if bucket=='indic_retention':
            if row.get('native_visible_targets') is not True:raise ValueError('non-native retention mask')
            emit(dict(row,rlvr_bucket='indic_retention'));continue
        if row.get('instruction_prefix'):
            key=row['id'].removeprefix('instruction-opd/').rsplit('/',1)[0]
            raw=raw_if[key];user=raw['messages'][0]['content'];names,kwargs=constraints(raw['ground_truth'])
            item=dict(row,rlvr_bucket='instructions',user=user,check='ifeval_g',
                      gold=dict(instruction_id_list=names,kwargs=kwargs),rlvr_gold_qualified=True)
            if instruction_contract(item):rejected['invalid_instruction_contract']+=1;continue
            emit(item);continue
        if bucket=='math' and row.get('rlvr_gold_qualified') is True:
            emit(dict(row,rlvr_bucket='math'));continue
        if bucket=='code' and row.get('reference_passed_all_cases') is True:
            text=render.tok.decode(row['prompt_ids'],skip_special_tokens=False)
            text=text.split('<|User|>',1)[-1].split('<｜end▁of▁sentence｜>',1)[0]
            if not row.get('empty_program_failed') or code_issues(text,row['gold']):
                rejected['unqualified_code_contract']+=1;continue
            emit(dict(row,rlvr_bucket='code',user=text));continue
        rejected['unqualified_or_opd_only/'+bucket]+=1
    if args.indic_instructions:
        # These previously prepared Sarvam prompts have deterministic format
        # and response-language constraints, not teacher-authored answers.
        # Keep whole generation batches out when any member was held out.
        from specialist_rl.language_data import if_problem
        source=Path(args.indic_instructions);held=source.with_name('heldout.jsonl')
        remember(source);remember(held)
        def group_id(row):
            match=re.search(r'if-indic-(\d+)',row['id'])
            if not match:raise ValueError('unknown Indic instruction provenance')
            return 'sarvam-if-batch/'+match.group(1)
        excluded={group_id(r) for r in records(held)}
        for row in records(source):
            family=group_id(row)
            if family in excluded:rejected['indic_instruction_heldout_generation_batch']+=1;continue
            if if_problem(row) or instruction_contract(row):
                rejected['indic_instruction_contract']+=1;continue
            for mode in MODES:
                emit(dict(row,id='rlvr-indic-if/'+row['id']+'/'+mode,family=family,split='train',mode=mode,
                    rlvr_bucket='instructions',rlvr_gold_qualified=True,
                    verification_scope='strict_format_and_language_only_not_factual_helpfulness',
                    prompt_ids=render.prompt([dict(role='user',content=row['user'])],[],mode=mode)))
    # The authoritative MATH training partition is also used for a disjoint
    # development slice. Exclude by exact problem fingerprint, not just labels.
    held_math={fingerprint((r.get('user') or r.get('question') or '').split('\n\nGive the final answer')[0])
               for r in monitor.get('math',[])}
    for item in pq.read_table(args.math_train).to_pylist():
        question=item['problem'];answer=last_boxed(item['solution']);family='math-development/'+fingerprint(question)
        if not answer or fingerprint(question) in held_math or family in forbidden:
            rejected['math_development_or_uncheckable']+=1;continue
        for mode in MODES:
            user=question+'\n\nGive the final answer in \\boxed{...}.'
            emit(dict(id='rlvr-math/'+fingerprint(question)+'/'+mode,family=family,split='train',
                lang='en',target='en',mode=mode,rlvr_bucket='math',pool='math',user=user,
                source='DigitalLearningGmbH/MATH-lighteval:train',check='math',gold=answer,
                rlvr_gold_qualified=True,prompt_ids=render.prompt([dict(role='user',content=user)],[],mode=mode)))
    public=fetch_science(args.science_cache)
    science_questions=set()
    for source in public:
        remember(source['path'])
        for item in pq.read_table(source['path']).to_pylist():
            question=item['question']
            if source['repository'].endswith('sciq'):
                answers=[item['correct_answer']]+[item['distractor'+str(i)] for i in (1,2,3)]
                if len(set(a.strip().casefold() for a in answers))!=4:continue
                order=list(range(4));random.Random(fingerprint(question)).shuffle(order)
                labels=list('ABCD');options=[answers[i] for i in order];gold=labels[order.index(0)]
                family='sciq/'+fingerprint(question)
            else:
                labels,options,gold=canonical_choices(item['choices'],item['answerKey'])
                family='arc-development/'+item['id']
            key=fingerprint(question)
            if key in science_questions:continue
            science_questions.add(key)
            for mode in MODES:
                user=question+'\n\n'+'\n'.join(k+': '+v for k,v in zip(labels,options))
                user+='\n\nGive the final answer as Answer: followed by its option letter.'
                emit(dict(id='rlvr-science/'+family+'/'+mode,family=family,split='train',lang='en',target='en',
                    mode=mode,rlvr_bucket='science',pool='science',user=user,check='letter',gold=gold,
                    allowed_choices=labels,source=source['repository'],source_revision=source['revision'],
                    source_split='train',rlvr_gold_qualified=True,
                    prompt_ids=render.prompt([dict(role='user',content=user)],[],mode=mode)))
    for task in records(args.agent_registry):
        if task.get('split')!='train' or task['family'] not in agent_families or task['lang'] not in LANGS:continue
        for mode in MODES:
            emit(dict(id='rlvr-episode/'+task['id']+'/'+mode,family=task['family'],split='train',
                lang=task['lang'],mode=mode,rlvr_bucket='agents',objective='agent_episode',
                episode_task=task,source='approved_agent_world_verified_actions',rlvr_gold_qualified=True))
    counts=Counter(r['rlvr_bucket']+'/'+r['mode'] for r in rows)
    expected={b+'/'+m for b in ('math','code','science','agents','instructions','indic_retention') for m in MODES}
    if expected-set(counts):raise ValueError('missing RLVR buckets/modes')
    native={(r['lang'],r['mode']) for r in rows if r['rlvr_bucket']=='indic_retention'}
    agent={(r['lang'],r['mode']) for r in rows if r['rlvr_bucket']=='agents'}
    if native!={(l,m) for l in LANGS[1:] for m in MODES} or agent!={(l,m) for l in LANGS for m in MODES}:
        raise ValueError('incomplete Indic replay or multilingual agent coverage')
    load_manifest(args.validation,forbidden_families={r['family'] for r in rows})
    # No test/final examples or teacher completions are added to the reward bank.
    output.mkdir(parents=True)
    path=output/'train.jsonl.gz'
    with gzip.open(path,'wt',compresslevel=1) as target:
        for row in sorted(rows,key=lambda r:r['id']):target.write(canonical(row)+'\n')
    result=dict(schema='spark_rlvr_data_v1',admitted=True,files=dict(train=dict(path=str(path),sha256=digest(path))),
        validation_manifest=str(args.validation),validation_sha256=digest(args.validation),
        tokenizer_sha256=digest(args.tokenizer),template_sha256=digest(args.template),source_hashes=sources,
        counts=dict(counts),parents=parent_counts(rows),rows=len(rows),rejected=dict(rejected),
        mode_views_are_not_unique_parents=True,science_uses_public_train_gold_only=True,
        official_test_splits_consumed=False,heldout_family_overlap=False,model_inference_performed=False,
        preparation_source_sha256=digest(__file__),public_science_sources=public)
    (output/'receipt.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for name in ('train','receipt','validation','template','tokenizer','if-raw','agent-registry',
                 'math-train','science-cache','output'):
        parser.add_argument('--'+name,required=True)
    parser.add_argument('--indic-instructions')
    build(parser.parse_args())
