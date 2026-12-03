"""Expand a monitor only from its pinned, parent-disjoint DeepCoder split.

Reference execution stays on the approved sandbox. Complete suites are retained;
nonunique-output tasks and missing image/formula tasks require separate repair.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

from spark_cpt.opd_validation_contract import code_issues, digest, fingerprint


def build(args):
    import pyarrow.parquet as pq
    from agent_rl.protocol import Template
    from agent_rl.sandbox_client import SandboxClient
    from spark_cpt.rl_code import extract_code, instruction, normalize_tests
    receipt = json.loads(Path(args.source_receipt).read_text())
    render = Template(args.template,args.tokenizer)
    client = SandboxClient(args.endpoint,json.loads(Path(args.token).read_text())['train'],
                           cafile=args.ca,timeout=240)
    output = Path(args.output)
    output.mkdir(exist_ok=False)
    excluded, allowed = set(), set()
    for line in Path(args.prepared_monitor).open():
        row = json.loads(line)
        if row['budget_bucket'] == 'code':
            allowed.add(row['family'])
            if row.get('reference_passed_all_cases'):
                excluded.add(row['family'])
    if args.cluster_audit:
        allowed &= set(json.loads(Path(args.cluster_audit).read_text())['monitor_allowed_families'])
    for path in args.exclude_parents:
        excluded.update(json.loads(line)['family'] for line in Path(path).open())
    candidates, seen, rejected = [],set(),Counter()
    for source in receipt['source_files']:
        path = Path(source['path'])
        if digest(path) != source['sha256']:
            raise ValueError('pinned code source changed')
        subset = 'primeintellect' if 'primeintellect' in str(path) else 'taco'
        for batch in pq.ParquetFile(path).iter_batches(batch_size=64):
            for raw in batch.to_pylist():
                problem = raw.get('problem','')
                family = fingerprint(problem)
                if family not in allowed or family in seen or family in excluded or int(family[:8],16)%20 != 0:
                    continue
                seen.add(family)
                spec = json.loads(raw['tests']) if isinstance(raw.get('tests'),str) else raw.get('tests')
                if isinstance(spec,dict) and len(spec.get('inputs',[])) != len(spec.get('outputs',[])):
                    rejected['misaligned_tests'] += 1;continue
                parsed = normalize_tests(spec)
                if not parsed:
                    rejected['invalid_test_schema'] += 1;continue
                tests,fn = parsed
                gold = dict(tests=tests,fn_name=fn,checker='exact')
                if code_issues(problem,gold) or len(tests)>args.max_cases:
                    rejected['requires_special_checker_or_resources'] += 1;continue
                if len(json.dumps(tests).encode()) > 6 << 20 or render.forged(problem):
                    rejected['oversize_or_forged'] += 1;continue
                solutions = []
                for source_code in raw.get('solutions',[]):
                    if not isinstance(source_code,str):continue
                    code = extract_code(source_code) or source_code
                    if len(render.tok.encode(code,add_special_tokens=False).ids)>2048:continue
                    try:ast.parse(code)
                    except (SyntaxError,ValueError,RecursionError):continue
                    solutions.append(code)
                    if len(solutions)==2:break
                if not solutions:
                    rejected['no_python_reference'] += 1;continue
                user = instruction(problem,fn,subset)
                prompts = {m:render.prompt([dict(role='user',content=user)],[],mode=m)
                           for m in ('off','low','high')}
                if max(map(len,prompts.values()))>4096:
                    rejected['long_prompt'] += 1;continue
                candidates.append((family,subset,user,prompts,gold,solutions))
    candidates.sort(key=lambda x:hashlib.sha256(('validation-v2/'+x[0]).encode()).digest())
    # Check source proportions as separate queues rather than only short/easy suites.
    queues = {s:iter([c for c in candidates if c[1]==s]) for s in ('primeintellect','taco')}
    ordered=[]
    while queues:
        for key in list(queues):
            try:ordered.append(next(queues[key]))
            except StopIteration:del queues[key]
    def qualify(candidate):
        family,subset,user,prompts,gold,solutions = candidate
        if client.check_code('',gold)['success']:
            return None,'vacuous_suite'
        for code in solutions:
            if client.check_code(code,gold)['success']:
                return (candidate,hashlib.sha256(code.encode()).hexdigest()),None
        return None,'no_reference_passed'
    accepted=[]
    with (output/'parents.jsonl').open('w') as target, ThreadPoolExecutor(max_workers=args.workers) as workers:
        # Bounded rounds avoid grading the entire source after enough parents pass.
        for start in range(0,len(ordered),args.workers):
            for value,error in workers.map(qualify,ordered[start:start+args.workers]):
                if error:
                    rejected[error] += 1;continue
                candidate,reference_sha = value
                family,subset,user,prompts,gold,_ = candidate
                # Exact qualification implies whitespace-token qualification;
                # numeric values are never rounded by the token comparator.
                gold = dict(gold,checker='tokens')
                row = dict(family=family,source=subset,source_revision=receipt['revision'],
                    user=user,prompts=prompts,gold=gold,split='monitor',
                    reference_passed_all_cases=True,empty_program_failed=True,
                    full_case_count=len(gold['tests']),reference_sha256=reference_sha)
                target.write(json.dumps(row,separators=(',',':'))+'\n');target.flush()
                accepted.append(row)
                print(json.dumps(dict(event='code_monitor_parent_qualified',parents=len(accepted),
                                      source=subset,full_cases=len(gold['tests']))),flush=True)
            if len(accepted)>=args.parents:break
    report = dict(schema='qualified_code_monitor_expansion_v2',admitted=len(accepted)>=args.parents,
        parents=len(accepted),rejected=dict(rejected),source_files=receipt['source_files'],
        source_receipt_sha256=digest(args.source_receipt),checker='tokens',
        prepared_monitor_sha256=digest(args.prepared_monitor),
        reference_qualification_checker='exact',all_cases_required=True,
        files={'parents':dict(path=str(output/'parents.jsonl'),sha256=digest(output/'parents.jsonl'))})
    (output/'receipt.json').write_text(json.dumps(report,indent=2))
    if not report['admitted']:
        raise ValueError('not enough qualified code monitor parents')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('source-receipt','prepared-monitor','template','tokenizer','endpoint','token','ca','output'):
        p.add_argument('--'+key,required=True)
    p.add_argument('--cluster-audit')
    p.add_argument('--exclude-parents',action='append',default=[])
    p.add_argument('--parents',type=int,default=64)
    p.add_argument('--max-cases',type=int,default=200)
    p.add_argument('--workers',type=int,default=4)
    build(p.parse_args())
