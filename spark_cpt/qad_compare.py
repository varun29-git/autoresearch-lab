"""Bounded paired native-GGUF comparison using the released OPD task checkers."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from spark_cpt.qad_bench import native, save


def selected(rows):
    wanted = {'gsm8k/en/0/off', 'gsm8k/en/0/low', 'gsm8k/en/0/high',
              'science/en/college_biology/0/off', 'science/en/college_biology/0/high',
              'ifeval/en/1000/off', 'ifeval/en/1000/low', 'ifeval/en/1000/high',
              'bfcl/simple_0/off', 'bfcl/simple_0/high',
              'humaneval/en/HumanEval/0/off', 'humaneval/en/HumanEval/0/low', 'humaneval/en/HumanEval/0/high',
              'mbpp/en/Mbpp/11/off', 'mbpp/en/Mbpp/11/low', 'mbpp/en/Mbpp/11/high'}
    wanted |= {f'gsm8k_indic/{language}/0/off' for language in ('hi', 'bn', 'ta', 'te', 'kn', 'mr', 'gu')}
    wanted.add('gsm8k_indic/hi/0/high')
    result = [row for row in rows if row['id'] in wanted]
    if len(result) != len(wanted) or len({row['id'] for row in result}) != len(wanted):
        raise ValueError('bounded benchmark inventory differs')
    return result


def prepare(root):
    source = [json.loads(line) for line in (root/'benchmark/tasks.jsonl').read_text().splitlines()]
    rows = selected(source)
    with (root/'benchmark/tasks.jsonl').open('w') as target:
        for row in rows:
            target.write(json.dumps(row, ensure_ascii=False)+'\n')
    return len(rows)


def run(root, model, name, device, image):
    root = Path(root)
    report = native(root, model, name, device, image,
                    caps=dict(off=512, low=1024, high=2048), parallel=4, context=32768)
    groups = list(report['groups'].values())
    report['overall'] = dict(
        tasks=sum(group['n'] for group in groups),
        accuracy=sum(group['accuracy']*group['n'] for group in groups)/sum(group['n'] for group in groups),
        cap_rate=sum(group['cap_rate']*group['n'] for group in groups)/sum(group['n'] for group in groups),
        unclosed_rate=sum(group['unclosed_rate']*group['n'] for group in groups)/sum(group['n'] for group in groups),
        repetition_rate=sum(group['repetition_rate']*group['n'] for group in groups)/sum(group['n'] for group in groups),
        caps=dict(off=512, low=1024, high=2048),
        quality_scope='bounded paired smoke panel, not full benchmark certification')
    save(root/'bench-results'/name/'summary.json', report)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'run'])
    parser.add_argument('--root', required=True)
    parser.add_argument('--model')
    parser.add_argument('--name')
    parser.add_argument('--device', default='CUDA0')
    parser.add_argument('--image', default='ci1-qad-verifier')
    args = parser.parse_args()
    if args.action == 'prepare':
        print(prepare(Path(args.root)))
    else:
        print(json.dumps(run(Path(args.root), args.model, args.name, args.device, args.image), indent=2))
