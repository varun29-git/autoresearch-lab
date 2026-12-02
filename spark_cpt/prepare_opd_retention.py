"""Materialize native visible-answer replay from an existing audited SFT index.

Original conversation tokens stay intact. Only native-language prose after the
thinking boundary is scored; private English reasoning and tool calls are not
charged to the Indic retention target budget. No teacher generation or GPU work.
"""
from __future__ import annotations

import argparse
from collections import Counter
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re


SCRIPTS = dict(hi=(0x0900, 0x097f), mr=(0x0900, 0x097f), bn=(0x0980, 0x09ff),
               ta=(0x0b80, 0x0bff), te=(0x0c00, 0x0c7f), kn=(0x0c80, 0x0cff), gu=(0x0a80, 0x0aff))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda: source.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def materialize(index, tokenizer, output, context=16384):
    import numpy as np
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(tokenizer))
    close = tok.token_to_id('</think>')
    if close is None:
        raise ValueError('thinking boundary missing')
    receipt = json.loads(Path(index).with_suffix('.receipt.json').read_text())
    if sha(index) != receipt['index_sha256']:
        raise ValueError('previously audited source index changed')
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    paths = {s: output/f'indic-retention-{s}.jsonl' for s in ('train', 'monitor')}
    if any(p.exists() for p in paths.values()):
        raise ValueError('output already exists; preserve immutable materialization')

    @lru_cache(maxsize=16)
    def payload(path, cap, size):
        if Path(path).stat().st_size != size:
            raise ValueError('source payload size changed')
        return np.memmap(path, dtype='<u2', mode='r').reshape(-1, cap)

    counts, targets, rejected = Counter(), Counter(), Counter()
    handles = {s: p.open('w') for s, p in paths.items()}
    try:
        with Path(index).open() as source:
            for line in source:
                r = json.loads(line)
                lang = r['lang']
                if lang not in SCRIPTS:
                    continue
                ids = payload(r['file'], r['cap'], r['payload_bytes'])[r['row'], r['start']:r['end']].tolist()
                if len(ids) > context+1:
                    rejected['long_context'] += 1
                    continue
                spans = []
                for lo, hi in r['loss_spans']:
                    boundary = next((i for i in range(lo, hi) if ids[i] == close), None)
                    # In off mode the generation prompt already supplied
                    # </think>, so the original assistant mask starts after it.
                    if boundary is None and r['mode'] == 'off':
                        start = lo
                    elif boundary is not None:
                        start = boundary+1
                    else:
                        continue
                    if start >= hi:
                        continue
                    text = tok.decode(ids[start:hi], skip_special_tokens=False)
                    if '<tool_call>' in text:
                        continue
                    letters = sum(c.isalpha() for c in text)
                    lower, upper = SCRIPTS[lang]
                    native = sum(lower <= ord(c) <= upper and c.isalpha() for c in text)
                    if native < 20 or native/max(letters, 1) < .5:
                        continue
                    spans.append([start, hi])
                if not spans:
                    rejected['no_substantial_native_answer'] += 1
                    continue
                full = tok.decode(ids, skip_special_tokens=False)
                block = re.search(r'<tools>(.*?)</tools>', full, re.S)
                tools = [json.loads(l) for l in block.group(1).splitlines() if l.strip()] if block else []
                schemas = sorted((t.get('function', t)['name'], t.get('function', t).get('parameters', {})) for t in tools)
                family = hashlib.sha256(json.dumps(schemas, sort_keys=True).encode()).hexdigest()
                split = 'monitor' if int(family[:8], 16) % 20 == 0 else 'train'
                row = dict(id='native-replay/'+r['id']+'/'+r['mode'], family=family, split=split,
                           lang=lang, mode=r['mode'], budget_bucket='indic_retention',
                           objective='replay', ids=ids, loss_spans=spans, native_visible_targets=True,
                           source_record=dict(id=r['id'], file=r['file'], row=r['row'], start=r['start'],
                                              end=r['end'], index_sha256=receipt['index_sha256']))
                handles[split].write(json.dumps(row, separators=(',', ':'))+'\n')
                key = split+'/'+lang+'/'+r['mode']
                counts[key] += 1; targets[key] += sum(hi-lo for lo, hi in spans)
    finally:
        for handle in handles.values():
            handle.close()
    required = {s+'/'+l+'/'+m for s in ('train', 'monitor') for l in SCRIPTS for m in ('off', 'low', 'high')}
    result = dict(schema='native_visible_retention_materialization_v1', source_index=str(index),
                  source_index_sha256=receipt['index_sha256'], tokenizer_sha256=sha(tokenizer),
                  files={s:dict(path=str(p), sha256=sha(p)) for s,p in paths.items()},
                  counts=dict(counts), trained_native_targets=dict(targets), rejected=dict(rejected),
                  missing_cells=sorted(required-set(counts)),
                  admitted=not bool(required-set(counts)),
                  native_visible_only=True, english_thinking_charged_to_retention=False,
                  monitor_use='native visible-answer CE retention; not an agent benchmark or free-form CS qualification')
    (output/'receipt.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--index', required=True)
    parser.add_argument('--tokenizer', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    result = materialize(args.index, args.tokenizer, args.output)
    return 0 if result['admitted'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
