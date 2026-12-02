"""Full-test DeepCoder intake through the external sandbox, without model use.

Only approved TACO/PrimeIntellect train files are eligible. A bounded bootstrap
can start before the larger intake finishes. Every accepted program passes all
provided cases; large suites are deferred whole, never reduced to easy cases.
"""
from __future__ import annotations

import argparse
import base64
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import heapq
import json
from pathlib import Path
import re
import struct
import urllib.request


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda:source.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def grams(text):
    words = re.findall(r'\w+', text.lower())
    return [hashlib.sha256(' '.join(words[i:i+13]).encode()).digest() for i in range(len(words)-12)]


def build(args):
    import pyarrow.parquet as pq
    from agent_rl.protocol import Template
    from agent_rl.sandbox_client import SandboxClient, SandboxUnavailable
    from spark_cpt.rl_code import normalize_tests, extract_code, instruction
    from spark_cpt.opd_objective import SharedSupport
    render = Template(args.template, args.tokenizer)
    support_doc = json.loads(Path(args.support).read_text())
    support = SharedSupport(tuple(support_doc['input_ids']), tuple(support_doc['generation_ids']),
                            support_doc['tokenizer_sha256'], support_doc['id_map_sha256'])
    generation_ids = set(support.generation_ids)
    client = SandboxClient(args.endpoint, json.loads(Path(args.token).read_text())['train'],
                           cafile=args.ca, timeout=240)
    if not client.capabilities().get('code_check'):
        raise ValueError('remote code checker unavailable')
    output = Path(args.output); output.mkdir(parents=True, exist_ok=True)
    if (output/'train.jsonl').exists():
        raise ValueError('immutable output already exists')
    rejected, source_files = Counter(), []
    banned = set()
    for directory, columns in (('openai_humaneval', ('prompt',)), ('mbpp', ('text', 'prompt'))):
        for path in Path(args.raw, directory).rglob('*.parquet'):
            table = pq.read_table(path)
            column = next((c for c in columns if c in table.column_names), None)
            if column:
                for text in table[column].to_pylist():
                    banned.update(grams(text))
    if len(banned) < 1000:
        raise ValueError('benchmark-exclusion fingerprints missing')
    metadata_url = ('https://huggingface.co/api/datasets/agentica-org/DeepCoder-Preview-Dataset/revision/'
                    +args.revision+'?blobs=true')
    with urllib.request.urlopen(metadata_url, timeout=30) as response:
        metadata = json.load(response)
    expected_hashes = {f['rfilename']: f.get('lfs', {}).get('sha256') for f in metadata['siblings']}
    candidates, families = [], set()
    for subset in ('taco', 'primeintellect'):
        for path in sorted(Path(args.raw, 'deepcoder', subset).glob('*.parquet')):
            digest = sha(path)
            if expected_hashes.get(subset+'/'+path.name) != digest:
                raise ValueError('cached source differs from pinned upstream content hash')
            source_files.append(dict(path=str(path), revision=args.revision, sha256=digest))
            for batch in pq.ParquetFile(path).iter_batches(batch_size=64):
                for row in batch.to_pylist():
                    problem = row.get('problem', '')
                    family = hashlib.sha256(' '.join(re.findall(r'\w+', problem.lower())).encode()).hexdigest()
                    if family in families:
                        rejected['duplicate_parent'] += 1; continue
                    families.add(family)
                    if not problem or render.forged(problem) or any(g in banned for g in grams(problem)):
                        rejected['invalid_or_benchmark_overlap'] += 1; continue
                    raw = json.loads(row['tests']) if isinstance(row.get('tests'), str) else row.get('tests')
                    if isinstance(raw, dict) and len(raw.get('inputs', [])) != len(raw.get('outputs', [])):
                        rejected['misaligned_tests'] += 1; continue
                    parsed = normalize_tests(raw)
                    if not parsed:
                        rejected['invalid_tests'] += 1; continue
                    tests, fn = parsed
                    if not 1 <= len(tests) <= args.max_cases or len(json.dumps(tests).encode()) > 6 << 20:
                        rejected['whole_suite_deferred_for_resources'] += 1; continue
                    solutions = [extract_code(s) or s for s in row.get('solutions', []) if isinstance(s, str) and s.strip()][:3]
                    solutions = [s for s in solutions if (lambda ids:len(ids) <= 2048 and set(ids) <= generation_ids)(
                        render.tok.encode(s, add_special_tokens=False).ids)]
                    if not solutions:
                        rejected['no_reference'] += 1; continue
                    user = instruction(problem, fn, subset)
                    prompts = {}
                    try:
                        for mode in ('off', 'low', 'high'):
                            prompt = render.prompt([{'role':'user','content':user}], [], mode=mode)
                            support.check_prefix(prompt)
                            if len(prompt) > 4096:
                                raise ValueError('long_prompt')
                            prompts[mode] = prompt
                    except ValueError:
                        rejected['long_or_teacher_incompatible_prompt'] += 1; continue
                    candidates.append((family, subset, prompts, dict(tests=tests, fn_name=fn, checker='exact'), solutions))
                    # Keep only the deterministic lowest-hash candidates in RAM.
                    if len(candidates) > args.limit*2:
                        candidates = heapq.nsmallest(args.limit, candidates, key=lambda c:c[0])
    candidates = heapq.nsmallest(args.limit, candidates, key=lambda c:c[0])

    if args.questions_only:
        # OPD consumes only the problem prefix. Do not attach unqualified test
        # gold to these records or make them eligible for reward selection.
        counts = Counter()
        handles = {s:(output/f'{s}.jsonl').open('w') for s in ('train','monitor','final')}
        try:
            for family, subset, prompts, gold, solutions in candidates:
                value = int(family[:8],16)%20
                split = 'monitor' if value == 0 else ('final' if value == 1 else 'train')
                for mode, prompt in prompts.items():
                    row = dict(id='deepcoder/'+family+'/'+mode, family=family, source=subset,
                        source_revision=args.revision, split=split, lang='en', target='en', mode=mode,
                        budget_bucket='code', objective='opd', pool='code', prompt_ids=prompt,
                        cap={'off':3072,'low':4096,'high':8192}[mode],
                        rlvr_gold_qualified=False, qualification='question_only_pending_full_suite',
                        reference_code_or_tests_supplied_to_model=False)
                    handles[split].write(json.dumps(row,separators=(',',':'))+'\n')
                    counts[split+'/'+mode] += 1
        finally:
            for handle in handles.values():handle.close()
        result = dict(source='agentica-org/DeepCoder-Preview-Dataset', revision=args.revision,
            source_files=source_files, counts=dict(counts), rejected=dict(rejected),
            question_only=True, rlvr_gold_admitted=False, candidate_parents=len(candidates),
            output_sha256={s:sha(output/f'{s}.jsonl') for s in handles},
            independent_final=True, prompt_variants_share_parent_split=True,
            benchmark_exclusion_fingerprints=len(banned), model_inference_performed=False)
        (output/'receipt.json').write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps(result),flush=True)
        return

    def verified(candidate):
        family, subset, prompts, gold, solutions = candidate
        try:
            empty = client.check_code('', gold)
            if empty['success']:
                return candidate, 'vacuous_suite'
            for solution in solutions:
                result = client.check_code(solution, gold)
                if result['success']:
                    return candidate, None
            return candidate, 'no_reference_passed_all_cases'
        except SandboxUnavailable:
            return candidate, 'pending_infrastructure_not_a_negative_example'

    counts = Counter()
    handles = {s:(output/f'{s}.jsonl').open('w') for s in ('train', 'monitor', 'final')}
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for candidate, error in pool.map(verified, candidates):
                if error:
                    rejected[error] += 1; continue
                family, subset, prompts, gold, _ = candidate
                reference_tokens = max(len(render.tok.encode(s, add_special_tokens=False).ids) for s in candidate[4])
                value = int(family[:8], 16)%20
                split = 'monitor' if value == 0 else ('final' if value == 1 else 'train')
                for mode, prompt in prompts.items():
                    row = dict(id='deepcoder/'+family+'/'+mode, family=family, source=subset,
                        source_revision=args.revision, split=split, lang='en', target='en', mode=mode,
                        budget_bucket='code', objective='opd', pool='code', prompt_ids=prompt,
                        prompt=base64.b64encode(struct.pack(f'<{len(prompt)}H', *prompt)).decode(),
                        cap={'off':min(3072, max(1024, (3*reference_tokens+1)//2)),
                             'low':4096,'high':8192}[mode], check='code', gold=gold,
                        teacher_tokens=reference_tokens,
                        reference_passed_all_cases=True, empty_program_failed=True,
                        full_case_count=len(gold['tests']))
                    handles[split].write(json.dumps(row, separators=(',', ':'))+'\n'); handles[split].flush()
                    counts[split+'/'+mode] += 1
                print(json.dumps(dict(event='code_parent_qualified', accepted=sum(counts.values())//3,
                                      split=split, full_cases=len(gold['tests']))), flush=True)
    finally:
        for handle in handles.values():
            handle.close()
    result = dict(source='agentica-org/DeepCoder-Preview-Dataset', revision=args.revision,
        source_files=source_files, counts=dict(counts), rejected=dict(rejected),
        bootstrap_candidate_parents=len(candidates), all_cases_required=True,
        maximum_suite_cases=args.max_cases, output_sha256={s:sha(output/f'{s}.jsonl') for s in handles},
        independent_final=True, prompt_variants_share_parent_split=True,
        benchmark_exclusion_fingerprints=len(banned), model_inference_performed=False)
    (output/'receipt.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser()
    for name in ('raw', 'revision', 'template', 'tokenizer', 'support', 'endpoint', 'token', 'ca', 'output'):
        parser.add_argument('--'+name, required=True)
    parser.add_argument('--limit', type=int, default=256)
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--max-cases', type=int, default=200)
    parser.add_argument('--questions-only', action='store_true')
    args = parser.parse_args()
    if not 1 <= args.workers <= 16 or not 1 <= args.limit <= 20000:
        raise ValueError('invalid intake bounds')
    build(args)


if __name__ == '__main__':
    main()
