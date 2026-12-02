"""Hash, upload, and optionally reclaim an explicit stopped-artifact file list.

The controller creates signed multipart URLs and completes/verifies S3 objects.
This worker never receives permanent AWS credentials. Pruning requires a
separate verified-object manifest and a second local hash under the writer lock.
"""
from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import time
import urllib.request


def write_json(path, data):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2)+'\n')
    os.replace(temporary, path)


def signature(path):
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError('only regular, nonsymlink files may be archived')
    st = path.stat()
    return dict(bytes=st.st_size, inode=st.st_ino, mtime_ns=st.st_mtime_ns)


def hash_plan(plan, output):
    if len({row['path'] for row in plan['files']}) != len(plan['files']):
        raise ValueError('duplicate file')
    results = []
    part_size = plan.get('part_size', 256 << 20)
    if not 5 << 20 <= part_size <= 512 << 20:
        raise ValueError('invalid multipart size')
    for row in plan['files']:
        path = Path(row['path'])
        before = signature(path)
        if before['bytes'] != row['bytes']:
            raise ValueError('source size changed')
        whole = hashlib.sha256(); parts = []
        with path.open('rb') as source:
            while block := source.read(part_size):
                whole.update(block)
                parts.append(dict(number=len(parts)+1, bytes=len(block),
                    sha256=base64.b64encode(hashlib.sha256(block).digest()).decode()))
        if signature(path) != before:
            raise ValueError('source changed during hash')
        results.append(dict(row, signature=before, sha256=whole.hexdigest(), parts=parts))
        write_json(output, dict(plan_sha256=hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest(),
                                part_size=part_size, files=results))
        print(json.dumps(dict(event='hashed', file=path.name, bytes=before['bytes'])), flush=True)


def upload_plan(plan, output):
    results = []
    for row in plan['files']:
        if signature(row['path']) != row['signature']:
            raise ValueError('source identity changed')
        part_results = []

        def put(part):
            with Path(row['path']).open('rb') as source:
                source.seek((part['number']-1)*plan['part_size'])
                block = source.read(part['bytes'])
            checksum = base64.b64encode(hashlib.sha256(block).digest()).decode()
            if len(block) != part['bytes'] or checksum != part['sha256']:
                raise ValueError('source part changed before upload')
            for attempt in range(3):
                request = urllib.request.Request(part['url'], data=block, method='PUT',
                    headers={'x-amz-checksum-sha256': checksum})
                try:
                    with urllib.request.urlopen(request, timeout=180) as response:
                        if response.headers.get('x-amz-checksum-sha256') != checksum:
                            raise ValueError('S3 part checksum differs')
                        return dict(PartNumber=part['number'], ETag=response.headers['ETag'],
                                    ChecksumSHA256=checksum)
                except Exception as error:
                    if attempt == 2:
                        # Signed URLs are credentials; never print their URL in
                        # an HTTPError traceback or progress receipt.
                        raise RuntimeError('S3 part upload failed: '+type(error).__name__) from None
                    time.sleep(1+attempt)

        workers = plan.get('upload_workers', 2)
        if not 1 <= workers <= 16:
            raise ValueError('invalid archive upload concurrency')
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(put, p) for p in row['parts']]
            for future in as_completed(futures):
                part_results.append(future.result())
                write_json(str(output)+'.progress', dict(file=row['path'], uploaded_parts=len(part_results),
                                                         total_parts=len(futures)))
        if signature(row['path']) != row['signature']:
            raise ValueError('source changed during upload')
        results.append(dict(path=row['path'], bucket=row['bucket'], key=row['key'],
                            upload_id=row['upload_id'], parts=sorted(part_results, key=lambda p:p['PartNumber'])))
        write_json(output, dict(files=results))
        print(json.dumps(dict(event='uploaded_parts', file=Path(row['path']).name, parts=len(part_results))), flush=True)


def prune_verified(plan, output):
    from specialist_rl.checkpoint_io import checkpoint_lock
    removed = []
    for row in plan['files']:
        if not row.get('s3_verified') or not row.get('s3_checksum_sha256'):
            raise ValueError('missing independently verified S3 checksum')
        path = Path(row['path'])
        if str(path.resolve()) in plan['preserve_paths']:
            raise ValueError('preserved artifact cannot be pruned')
        if not any(path.resolve().is_relative_to(Path(p).resolve()) for p in plan['allowed_roots']):
            raise ValueError('path outside explicitly admitted archive roots')
        with checkpoint_lock(plan['lock_path']):
            if signature(path) != row['signature']:
                raise ValueError('source identity changed before prune')
            h = hashlib.sha256()
            with path.open('rb') as source:
                for block in iter(lambda:source.read(16 << 20), b''):
                    h.update(block)
            if h.hexdigest() != row['sha256'] or signature(path) != row['signature']:
                raise ValueError('source differs from verified object')
            path.unlink()
            removed.append(dict(path=str(path), bytes=row['bytes'], bucket=row['bucket'], key=row['key'],
                                sha256=row['sha256'], pruned_at=time.time()))
            write_json(output, dict(files=removed, reclaimed_bytes=sum(r['bytes'] for r in removed)))
            print(json.dumps(dict(event='archived_local_copy_pruned', file=str(path), bytes=row['bytes'])), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=('hash', 'upload', 'prune'))
    parser.add_argument('--plan', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    os.nice(10)
    plan = json.loads(Path(args.plan).read_text())
    {'hash':hash_plan, 'upload':upload_plan, 'prune':prune_verified}[args.phase](plan, args.output)


if __name__ == '__main__':
    main()
