"""Bounded, revision-pinned public source intake; never a training admission.

Only public Hugging Face dataset URLs from the supplied approved intake manifest
are accepted. Raw files and their receipts must be written outside the repository.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import urllib.request


def fetch(row, output):
    if not re.fullmatch(r'[0-9a-f]{40}', row['revision']):
        raise ValueError('immutable source revision required')
    expected = 'https://huggingface.co/datasets/'+row['source']+'/resolve/'+row['revision']+'/'+row['file']
    if row['url'] != expected or not 0 < row['max_bytes'] <= 4 << 30:
        raise ValueError('unapproved URL or intake ceiling')
    if not re.fullmatch(r'[0-9a-f]{64}', row.get('expected_sha256', '')):
        raise ValueError('revision-bound upstream LFS SHA256 required; CDN ETags are not file hashes')
    relative = Path(row['file'])
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError('invalid source file path')
    dest = Path(output)/row['source'].replace('/', '--')/row['revision']/relative
    dest.parent.mkdir(parents=True, exist_ok=True)
    receipt = dest.with_suffix(dest.suffix+'.receipt.json')
    if receipt.exists() and dest.exists():
        old = json.loads(receipt.read_text())
        if old['source'] != row['source'] or old['revision'] != row['revision']:
            raise ValueError('source identity changed')
        h = hashlib.sha256()
        with dest.open('rb') as source:
            for block in iter(lambda:source.read(8 << 20), b''):
                h.update(block)
        if h.hexdigest() != old['sha256']:
            raise ValueError('existing source file changed')
        return old
    temporary = dest.with_suffix(dest.suffix+'.part')
    request = urllib.request.Request(row['url'], headers={'User-Agent':'CI1-approved-source-intake'})
    h, size = hashlib.sha256(), 0
    try:
        with urllib.request.urlopen(request, timeout=180) as response, temporary.open('wb') as target:
            etag = response.headers.get('ETag', '').strip('"')
            for block in iter(lambda:response.read(8 << 20), b''):
                size += len(block)
                if size > row['max_bytes']:
                    raise ValueError('source file exceeds intake ceiling')
                h.update(block); target.write(block)
            target.flush(); os.fsync(target.fileno())
        actual = h.hexdigest()
        if actual != row['expected_sha256']:
            raise ValueError('download SHA256 differs from upstream content hash')
        os.replace(temporary, dest)
        result = dict(source=row['source'], revision=row['revision'], file=row['file'],
                      path=str(dest), bytes=size, sha256=actual, upstream_etag=etag,
                      expected_sha256=row['expected_sha256'],
                      accepted_training_rows=None, training_admitted=False)
        receipt.write_text(json.dumps(result, indent=2)+'\n')
        print(json.dumps(result), flush=True)
        return result
    finally:
        if temporary.exists():
            temporary.unlink()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    plan = json.loads(Path(args.manifest).read_text())
    with ThreadPoolExecutor(max_workers=3) as pool:
        result = list(pool.map(lambda row:fetch(row, args.output), plan['files']))
    Path(args.output, 'intake-receipt.json').write_text(json.dumps(
        dict(files=result, training_admitted=False), indent=2)+'\n')


if __name__ == '__main__':
    main()
