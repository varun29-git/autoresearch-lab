"""Expand rewards using public DeepCoder references and complete public suites.

The sandbox payload contains only programs and tests reconstructed from
upstream SHA256-verified public Parquet files. Private prefixes, model outputs,
checkpoint contents and credentials are never included in that payload.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import time

from spark_cpt.opd_validation_contract import digest, fingerprint, code_issues, load_manifest
from spark_cpt.rlvr_data import records
from spark_cpt.rlvr_policy import canonical,MODES


def prepare(args):
    import pyarrow.parquet as pq
    from agent_rl.protocol import Template
    from spark_cpt.rl_code import normalize_tests,extract_code
    render=Template(args.template,args.tokenizer)
    receipt=json.loads(Path(args.source_receipt).read_text())
    public=json.loads(Path(args.provenance).read_text())
    expected={row['path']:row['public_upstream_sha256'] for row in public['checks'] if row['matches']}
    if public['revision']!=receipt['revision'] or len(expected)!=len(receipt['source_files']):
        raise ValueError('complete pinned public-source provenance required')
    allowed={};already=set()
    for row in records(args.train):
        if row['budget_bucket']!='code':continue
        if row['split']!='train' or row['source_revision']!=receipt['revision']:
            raise ValueError('code source identity changed')
        raw_id=row['id'].split('/')[1]
        allowed.setdefault(raw_id,dict(family=row['family'],prompts={},source=row['source']))['prompts'][row['mode']]=row['prompt_ids']
        if row.get('reference_passed_all_cases'):already.add(raw_id)
    load_manifest(args.validation,forbidden_families={r['family'] for r in allowed.values()})
    output=Path(args.output);output.mkdir(exist_ok=False);rejected=Counter();candidates=[];seen=set();files=[]
    for entry in receipt['source_files']:
        path=Path(entry['path']);actual=digest(path)
        if actual!=entry['sha256'] or actual!=expected.get(str(path)):
            raise ValueError('actual cached source does not match the public upstream SHA')
        files.append(dict(path=str(path),sha256=actual,public_upstream_match=True))
        for batch in pq.ParquetFile(path).iter_batches(batch_size=64):
            for raw in batch.to_pylist():
                key=fingerprint(raw.get('problem',''))
                if key not in allowed or key in seen or key in already:continue
                seen.add(key);parent=allowed[key]
                tests=raw.get('tests')
                if isinstance(tests,str):
                    try:tests=json.loads(tests)
                    except ValueError:continue
                if isinstance(tests,dict) and len(tests.get('inputs',[]))!=len(tests.get('outputs',[])):continue
                parsed=normalize_tests(tests)
                if not parsed:continue
                cases,fn=parsed
                gold=dict(tests=cases,fn_name=fn,checker='tokens')
                if not 1<=len(cases)<=args.max_cases or len(canonical(gold).encode())>6<<20:
                    rejected['whole_suite_exceeds_resource_bound']+=1;continue
                if code_issues(raw['problem'],gold):rejected['semantic_or_missing_asset_checker']+=1;continue
                if set(parent['prompts'])!=set(MODES):continue
                solutions=[]
                for text in raw.get('solutions',[]) or []:
                    if not isinstance(text,str):continue
                    code=(extract_code(text) or text).strip()
                    try:ast.parse(code)
                    except (SyntaxError,ValueError,RecursionError):continue
                    ids=render.tok.encode(code,add_special_tokens=False).ids
                    if not 1<=len(ids)<=4096 or render.tok.decode(ids,skip_special_tokens=False).strip()!=code:continue
                    solutions.append(code)
                    if len(solutions)==3:break
                if solutions:candidates.append(dict(key=key,parent=parent,gold=gold,solutions=solutions))
    # Small complete suites first, then deterministic task hash. No tests are removed.
    candidates.sort(key=lambda r:(len(r['gold']['tests']),hashlib.sha256(r['key'].encode()).digest()))
    with (output/'public-candidates.jsonl').open('w') as target:
        for row in candidates:target.write(canonical(row)+'\n')
    proof=dict(schema='rlvr_public_code_payload_v1',revision=receipt['revision'],source_files=files,
        actual_cached_source_hashes_verified=True,programs_and_tests_reconstructed_from_public_source=True,
        private_prefixes_excluded_from_sandbox_payload=True,model_generations_excluded=True,
        candidates=len(candidates),excluded_existing_qualified=len(already),rejected=dict(rejected),
        candidates_sha256=digest(output/'public-candidates.jsonl'))
    (output/'public-provenance.json').write_text(json.dumps(proof,indent=2)+'\n');print(json.dumps(proof),flush=True)


def qualify(args):
    from agent_rl.sandbox_client import SandboxClient,SandboxUnavailable
    root=Path(args.output);proof=json.loads((root/'public-provenance.json').read_text())
    if digest(root/'public-candidates.jsonl')!=proof['candidates_sha256']:
        raise ValueError('public candidate manifest changed')
    if not proof['actual_cached_source_hashes_verified'] or not proof['programs_and_tests_reconstructed_from_public_source']:
        raise ValueError('public provenance is not qualified')
    if not 1<=args.workers<=2:raise ValueError('leave the other sandbox slots available to live OPD')
    client=SandboxClient(args.endpoint,json.loads(Path(args.token).read_text())['train'],cafile=args.ca,timeout=240)
    def check(candidate):
        gold=candidate['gold']
        try:
            if client.check_code('',gold)['success']:return None,'vacuous'
            for program in candidate['solutions']:
                result=client.check_code(program,gold)
                if result['success'] and result['passed']==len(gold['tests']):
                    return candidate,None
            return None,'reference_failure'
        except SandboxUnavailable:return None,'pending_infrastructure'
    completed=set();verified=root/'verified.jsonl'
    if args.resume and verified.exists():
        grouped={}
        for row in records(verified):grouped.setdefault(row['id'].split('/')[1],set()).add(row['mode'])
        completed={key for key,modes in grouped.items() if set(MODES)==modes}
    pending=[r for r in records(root/'public-candidates.jsonl') if r['key'] not in completed][:args.limit]
    count=len(completed);errors=Counter();began=time.monotonic()
    with verified.open('a' if args.resume else 'x') as target,ThreadPoolExecutor(max_workers=args.workers) as pool:
        for at in range(0,len(pending),args.workers):
            if time.monotonic()-began>args.hours*3600:break
            for item,error in pool.map(check,pending[at:at+args.workers]):
                if item is None:
                    errors[error]+=1;continue
                key=item['key'];parent=item['parent']
                for mode,prompt in parent['prompts'].items():
                    row=dict(id='rlvr-qualified-code/'+key+'/'+mode,family=parent['family'],split='train',
                        lang='en',target='en',mode=mode,rlvr_bucket='code',budget_bucket='code',pool='code',
                        source=parent['source'],source_revision=proof['revision'],prompt_ids=prompt,check='code',
                        gold=item['gold'],reference_passed_all_cases=True,empty_program_failed=True,
                        full_case_count=len(item['gold']['tests']),public_payload_provenance_sha256=digest(root/'public-provenance.json'))
                    target.write(canonical(row)+'\n')
                target.flush();count+=1
                print(json.dumps(dict(event='rlvr_public_code_parent_qualified',parents=count,cases=len(item['gold']['tests']))),flush=True)
    (root/'qualification.json').write_text(json.dumps(dict(parents=count,sha256=digest(root/'verified.jsonl'),
        complete=True,workers=args.workers,full_suites=True,errors=dict(errors),activation='not_active'),indent=2)+'\n')


def main():
    parser=argparse.ArgumentParser();sub=parser.add_subparsers(dest='action',required=True)
    p=sub.add_parser('prepare')
    for name in ('train','source-receipt','provenance','validation','template','tokenizer','output'):p.add_argument('--'+name,required=True)
    p.add_argument('--max-cases',type=int,default=200)
    p=sub.add_parser('qualify')
    for name in ('output','endpoint','token','ca'):p.add_argument('--'+name,required=True)
    p.add_argument('--workers',type=int,default=2);p.add_argument('--limit',type=int,default=4096)
    p.add_argument('--resume',action='store_true');p.add_argument('--hours',type=float,default=18.)
    args=parser.parse_args();globals()[args.action](args)


if __name__=='__main__':main()
