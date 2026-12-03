"""Admit approved, benchmark-decontaminated English instruction OPD prefixes."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re

from spark_cpt.build_opd_pack import grams, sha
from spark_cpt.opd_validation_scoring import instruction_contract

SOURCE_SHA='edb8baed687cd85ce0602911f6c6cc8c8e657da69a7faba036082fa9618008ee'
REVISION='2e3a77407b7fce69f95b248d64a884e3ae1c2423'


def build(args):
    import pyarrow.parquet as pq
    from agent_rl.protocol import Template
    from spark_cpt.opd_prepared_main import shared_support
    from spark_cpt.rl_if import constraints, registry, task_text
    output=Path(args.output)
    if output.exists():raise ValueError('immutable output exists')
    if sha(args.raw)!=SOURCE_SHA:raise ValueError('approved upstream instruction source hash differs')
    raw={};ambiguous=set()
    for batch in pq.ParquetFile(args.raw).iter_batches(batch_size=128):
        for row in batch.to_pylist():
            if row['key'] in raw and raw[row['key']] != row:ambiguous.add(row['key'])
            else:raw[row['key']]=row
    def family(row):
        return hashlib.sha256(' '.join(re.findall(r'\w+',task_text(row['messages'][0]['content'],row['constraint']).lower())).encode()).hexdigest()
    excluded=set()
    for line in Path(args.heldout).open():
        row=json.loads(line);key=row['id'].removeprefix('if_multi_upto5/')
        if key in raw:excluded.add(family(raw[key]))
    banned=set()
    for line in Path(args.ifeval).open():banned.update(grams(json.loads(line)['prompt']))
    for batch in pq.ParquetFile(args.ifbench).iter_batches(columns=['prompt']):
        for text in batch.column(0).to_pylist():banned.update(grams(text))
    if len(banned)<1000:raise ValueError('IF benchmark exclusion registry missing')
    render=Template(args.template,args.tokenizer);support=shared_support(args.support);table=registry()
    rows=[];families=set()
    for line in Path(args.train).open():
        row=json.loads(line)
        if row['lang']!='en' or row.get('target')!='en':continue
        key=row['id'].removeprefix('if_multi_upto5/')
        if key in ambiguous:continue
        original=raw[key];parent=family(original)
        if parent in excluded or parent in families:continue
        user=original['messages'][0]['content'];ids,kwargs=constraints(original['ground_truth'])
        if user!=row['user'] or row['gold']!=dict(instruction_id_list=ids,kwargs=kwargs):
            raise ValueError('curated instruction differs from pinned raw source')
        if render.forged(user) or grams(task_text(user,original['constraint']))&banned:continue
        if not ids or len(ids)!=len(kwargs):continue
        if instruction_contract(dict(check='ifeval_g',user=user,
                gold=dict(instruction_id_list=ids,kwargs=kwargs))):continue
        for name,kw in zip(ids,kwargs):
            checker=table[name](name);checker.build_description(**{k:v for k,v in (kw or {}).items() if v is not None})
        prompts={mode:render.prompt([dict(role='user',content=user)],[],mode=mode) for mode in ('off','low','high')}
        try:
            for prompt in prompts.values():
                support.check_prefix(prompt)
                if len(prompt)>4096:raise ValueError('long prompt')
        except ValueError:continue
        families.add(parent);rows.append((parent,key,prompts))
    rows=sorted(rows)
    if getattr(args,'max_parents',None):rows=rows[:args.max_parents]
    output.mkdir()
    with (output/'train.jsonl').open('w') as target:
        for parent,key,prompts in rows:
            for mode,prompt in prompts.items():
                target.write(json.dumps(dict(id='instruction-opd/'+key+'/'+mode,family='if/'+parent,
                    split='train',lang='en',target='en',mode=mode,budget_bucket='agentic_customer_service',
                    objective='opd',source='allenai/IF_multi_constraints_upto5',source_revision=REVISION,
                    instruction_prefix=True,prompt_ids=prompt,cap={'off':2048,'low':4096,'high':6144}[mode],
                    reference_answers_used=False),separators=(',',':'))+'\n')
    receipt=dict(source='allenai/IF_multi_constraints_upto5',revision=REVISION,raw_sha256=SOURCE_SHA,
        qualifier_sha256=sha(__file__),
        parents=len(rows),variants=len(rows)*3,source_split='train',mode_variants_share_parent=True,
        ambiguous_upstream_keys_excluded=len(ambiguous),
        heldout_parent_overlap=False,benchmark_exclusion_fingerprints=len(banned),
        files={'train':dict(path=str(output/'train.jsonl'),sha256=sha(output/'train.jsonl'))},
        source_hashes={p:sha(p) for p in (args.raw,args.train,args.heldout,args.ifeval,args.ifbench)})
    (output/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('raw','train','heldout','ifeval','ifbench','template','tokenizer','support','output'):p.add_argument('--'+name,required=True)
    p.add_argument('--max-parents',type=int)
    build(p.parse_args())
