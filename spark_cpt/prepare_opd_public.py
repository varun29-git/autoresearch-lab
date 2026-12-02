"""Curate approved public math/science questions without exporting the tokenizer.

The output contains questions and provenance, never source reasoning traces as
OPD targets. Synthetic science answers are explicitly not qualified RLVR gold.
"""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import heapq
import json
from pathlib import Path
import re


def family(text):
    return hashlib.sha256(' '.join(re.findall(r'\w+', text.lower())).encode()).hexdigest()


def english(text):
    letters = sum(c.isalpha() for c in text)
    latin = sum(c.isascii() and c.isalpha() for c in text)
    return len(text) >= 30 and letters > 10 and latin/letters >= .7


def final_choice(text):
    last = text.strip().splitlines()[-1] if text.strip() else ''
    last = re.sub(r'\\(?:boxed|text|mathrm)\b', '', last)
    last = last.replace('->', ':').replace('→', ':')
    last = re.sub(r'[*#{}\[\]()< >]', '', last).strip(' .!$\\')
    explicit = re.fullmatch(r'(?:(?:the)?(?:final)?(?:answerchoice|selectedoption|correctoption|correctchoice|correctanswer|answer|choice|option)(?:is|:|=)?)?([A-J])',last,re.I)
    patterns = (
        r'(?:Selected\s+Option\s*(?:->|→)|Answer\s+Choice\s*:)\s*[\{\(\[]?\s*([A-J])[\}\)\]]?\s*[.*]*$',
        r'<Answer:\s*([A-J])\s*>\s*$',
        r'\\boxed\{\s*(?:\\(?:text|mathrm)\{)?\s*([A-J])\s*\}?\}\s*[.$]*$',
        r'\*\*([A-J])\*\*\s*[.!]*$',
        r'(?:^|\n)\s*([A-J])\s*[.!]?\s*$',
    )
    answers = {m.upper() for p in patterns for m in re.findall(p, text, re.I)}
    if explicit:answers.add(explicit.group(1).upper())
    return next(iter(answers)) if len(answers) == 1 else None


def build(root, output, math_limit=20000, science_limit=10000):
    import pyarrow.parquet as pq
    root, output = Path(root), Path(output)
    if output.exists():
        raise ValueError('immutable curated output already exists')
    parents, rejected, source_receipts = {}, Counter(), []

    def locate(source, pattern):
        p = next((root/source.replace('/', '--')).rglob(pattern))
        receipt = json.loads(p.with_suffix(p.suffix+'.receipt.json').read_text())
        h = hashlib.sha256()
        with p.open('rb') as handle:
            for block in iter(lambda:handle.read(8 << 20), b''):
                h.update(block)
        if h.hexdigest() != receipt['sha256'] or receipt['sha256'] != receipt['expected_sha256']:
            raise ValueError('source receipt/content mismatch')
        source_receipts.append(receipt)
        return p, receipt

    path, receipt = locate('openai/gsm8k', 'train-*.parquet')
    for batch in pq.ParquetFile(path).iter_batches(batch_size=128):
        for row in batch.to_pylist():
            question, answer = row['question'], row['answer'].rsplit('####', 1)[-1].strip().replace(',', '')
            if not re.fullmatch(r'-?\d+(?:\.\d+)?', answer):
                rejected['gsm8k_invalid_answer'] += 1; continue
            key = family(question)
            parents[key] = dict(id='gsm8k/'+key, family=key, budget_bucket='math',
                question=question, source='openai/gsm8k', source_revision=receipt['revision'],
                check='math', gold=answer, rlvr_gold_qualified=True)
    path, receipt = locate('project-numina/NuminaMath-1.5', 'train-*.parquet')
    selected = []
    for batch in pq.ParquetFile(path).iter_batches(batch_size=128):
        for row in batch.to_pylist():
            question, answer = row['problem'], str(row.get('answer') or '').strip()
            if (row.get('problem_is_valid') != 'Yes' or row.get('solution_is_valid') != 'Yes'
                    or row.get('question_type') != 'math-word-problem'
                    or any(s in str(row.get('source','')).lower() for s in ('amc', 'aime', 'gsm8k'))
                    or not answer or len(answer) > 256 or answer.lower() in ('proof', 'not found', 'nan')
                    or not english(question) or len(question) > 16000
                    or re.search(r'\b(prove|show that|diagram|image|figure below)\b', question, re.I)):
                rejected['numina_unqualified'] += 1; continue
            key = family(question)
            if key in parents:
                rejected['duplicate_parent'] += 1; continue
            selected.append((key, dict(id='numina/'+key, family=key, budget_bucket='math',
                question=question, source='project-numina/NuminaMath-1.5',
                source_revision=receipt['revision'], source_category=row['source'],
                check='math', gold=answer, rlvr_gold_qualified=False)))
            if len(selected) > math_limit*2:
                selected = heapq.nsmallest(math_limit, selected, key=lambda p:p[0])
    for key, row in heapq.nsmallest(math_limit, selected, key=lambda p:p[0]):
        parents[key] = row
    path, receipt = locate('nvidia/Nemotron-SFT-Science-v2', 'syn_mcq.jsonl')
    selected = []
    with path.open() as source:
        for line in source:
            row = json.loads(line); messages = row.get('messages', [])
            if (not messages or messages[0].get('role') != 'user'
                    or any(m.get('role') == 'tool' or m.get('tool_calls') or m.get('function_call') for m in messages)
                    or row.get('metadata', {}).get('question_format') != 'MCQ'):
                rejected['science_requires_tools_or_wrong_format'] += 1; continue
            question = messages[0].get('content') or ''
            answer = messages[-1].get('content') or ''
            choices = set(re.findall(r'(?:\(([A-J])\)|\[([A-J])\]|(?m:^\s*([A-J])[.):]))', question))
            choices = {s for match in choices for s in match if s}
            chosen = final_choice(answer)
            if not english(question) or len(question)>16000 or chosen not in choices:
                rejected['science_ambiguous_or_missing_choice'] += 1; continue
            key = family(question)
            selected.append((key, dict(id='science/'+key, family=key, budget_bucket='science',
                question=question, source='nvidia/Nemotron-SFT-Science-v2',
                source_revision=receipt['revision'], topic=row['metadata'].get('topic'),
                check='letter', gold=chosen, rlvr_gold_qualified=False,
                synthetic_reference=True, no_tool_reference=True)))
            if len(selected)>science_limit*2:
                selected = heapq.nsmallest(science_limit, selected, key=lambda p:p[0])
    for key,row in heapq.nsmallest(science_limit, selected, key=lambda p:p[0]):
        parents[key] = row
    counts = Counter()
    with gzip.open(output, 'wt') as target:
        for key,row in sorted(parents.items()):
            counts[row['source']] += 1
            target.write(json.dumps(row, separators=(',', ':'))+'\n')
    result = dict(parent_counts=dict(counts), rejected=dict(rejected), source_receipts=source_receipts,
                  tokenizer_or_model_exported=False, source_traces_used_as_targets=False,
                  requires_tokenization_and_benchmark_exclusion=True,
                  synthetic_gold_not_qualified_for_rlvr=True,
                  output_sha256=hashlib.sha256(output.read_bytes()).hexdigest())
    output.with_suffix('.receipt.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();build(a.root,a.output)


if __name__ == '__main__':
    main()
