"""Transfer finished Bodhan shard snapshots to a private S3 prefix."""
from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import gzip
import hashlib
import json
from pathlib import Path
import tempfile
import time


OUTPUT_DIRS = ('ultradata-translated', 'ultradata-math-translated', 'ultradata-rl-translated')
DATA_FILES = ('accepted.jsonl', 'rejected.jsonl')
BLOCK_BYTES = 4 * 2**20


def signature(path):
    info = path.stat()
    return info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


@dataclass(frozen=True)
class Shard:
    directory: Path
    relative: str
    stats: dict
    generation: str
    files: dict

    def stable(self):
        return all(signature(self.directory / name) == saved for name, saved in self.files.items())


def discover(root, *, now):
    for output in OUTPUT_DIRS:
        for marker in (root / output).rglob('stats.json'):
            directory = marker.parent
            try:
                if directory.is_symlink() or any(
                    (directory / name).is_symlink() for name in (*DATA_FILES, marker.name)
                ):
                    continue
                files = {name: signature(directory / name) for name in (*DATA_FILES, marker.name)}
                stamp = files[marker.name][2]
                if any(files[name][2] > stamp for name in DATA_FILES) or now - stamp / 1e9 < 30:
                    continue
                raw = marker.read_bytes()
                stats = json.loads(raw)
                rejected = sum(stats['rejected'].values())
                if stats['accepted'] + rejected != stats['records'] or stats['records'] < 1:
                    continue
                if any(bool(files[name][1]) != bool(count)
                       for name, count in zip(DATA_FILES, (stats['accepted'], rejected))):
                    continue
                relative = directory.relative_to(root).as_posix()
                generation = hashlib.sha256(raw + json.dumps(files, sort_keys=True).encode()).hexdigest()
                shard = Shard(directory, relative, stats, generation, files)
                if shard.stable():
                    yield shard
            except (OSError, ValueError, KeyError, AttributeError, TypeError):
                # The producer writes stats last. A partial or superseded marker
                # will be picked up on the next pass if it becomes complete.
                continue


class Transfer:
    def __init__(self, s3, bucket, owner, prefix, scratch):
        self.s3 = s3
        self.bucket = bucket
        self.owner = owner
        self.prefix = prefix.rstrip('/')
        self.scratch = scratch

    def head(self, key):
        from botocore.exceptions import ClientError
        try:
            return self.s3.head_object(Bucket=self.bucket, Key=key, ExpectedBucketOwner=self.owner,
                                       ChecksumMode='ENABLED')
        except ClientError as error:
            if error.response['Error']['Code'] in {'404', 'NoSuchKey', 'NotFound'}:
                return None
            raise

    def put(self, key, body, size, checksum, kind, metadata):
        receipt = self.s3.put_object(Bucket=self.bucket, Key=key, Body=body, ContentLength=size,
                                     ExpectedBucketOwner=self.owner, ContentType=kind,
                                     ChecksumSHA256=checksum, Metadata=metadata,
                                     ServerSideEncryption='AES256')
        if receipt.get('ChecksumSHA256') != checksum:
            raise RuntimeError('S3 PUT returned a different SHA-256')
        actual = self.head(key)
        if (not actual or actual['ContentLength'] != size or actual.get('ChecksumSHA256') != checksum
                or actual.get('Metadata') != metadata):
            raise RuntimeError('S3 readback failed checksum, size, or metadata verification')

    def upload_shard(self, shard):
        prefix = f'{self.prefix}/{shard.relative}'
        commit_key = f'{prefix}/stats.json'
        marker = self.head(commit_key)
        if (marker and marker.get('ChecksumSHA256')
                and marker.get('Metadata', {}).get('generation') == shard.generation):
            return {'uploaded': False, 'bytes': 0, 'accepted': shard.stats['accepted']}
        metadata = {'generation': shard.generation}
        assets = {}
        for name in DATA_FILES:
            key = f'{prefix}/versions/{shard.generation}/{name}.gz'
            saved = self.head(key)
            if saved and saved.get('Metadata') == metadata and saved.get('ChecksumSHA256'):
                assets[name] = dict(key=key, bytes=saved['ContentLength'], sha256=saved['ChecksumSHA256'])
                continue
            with tempfile.TemporaryFile(dir=self.scratch) as output:
                with (shard.directory / name).open('rb') as src, gzip.GzipFile(
                    fileobj=output, mode='wb', compresslevel=1, mtime=0
                ) as compressed:
                    for block in iter(lambda: src.read(BLOCK_BYTES), b''):
                        compressed.write(block)
                if not shard.stable():
                    raise RuntimeError('producer updated the shard during snapshot')
                size = output.tell()
                digest = hashlib.sha256()
                output.seek(0)
                for block in iter(lambda: output.read(BLOCK_BYTES), b''):
                    digest.update(block)
                checksum = base64.b64encode(digest.digest()).decode()
                output.seek(0)
                self.put(key, output, size, checksum, 'application/gzip', metadata)
                assets[name] = dict(key=key, bytes=size, sha256=checksum)
        if not shard.stable():
            raise RuntimeError('producer updated the shard before publication')
        committed = dict(shard.stats, transfer={'generation': shard.generation, 'assets': assets,
                                               'checksum_encoding': 'base64-sha256'})
        data = json.dumps(committed, ensure_ascii=False, sort_keys=True).encode()
        checksum = base64.b64encode(hashlib.sha256(data).digest()).decode()
        self.put(commit_key, data, len(data), checksum, 'application/json', metadata)
        return {'uploaded': True, 'bytes': sum(x['bytes'] for x in assets.values()),
                'accepted': shard.stats['accepted']}


def main():
    import boto3
    from botocore.config import Config

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--bucket', required=True)
    parser.add_argument('--owner', required=True)
    parser.add_argument('--prefix', required=True)
    parser.add_argument('--region', default='us-east-1')
    parser.add_argument('--scratch', default='/tmp')
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--oldest-first', action='store_true')
    parser.add_argument('--max-shards', type=int)
    parser.add_argument('--inventory-only', action='store_true')
    args = parser.parse_args()
    shards = sorted(discover(args.root, now=time.time()),
                    key=lambda shard: shard.files['stats.json'][2], reverse=not args.oldest_first)
    if args.max_shards is not None:
        if args.max_shards < 1:
            parser.error('--max-shards must be positive')
        shards = shards[:args.max_shards]
    print(json.dumps(dict(event='inventory', shards=len(shards),
                          accepted=sum(s.stats['accepted'] for s in shards),
                          input_bytes=sum(s.files[name][1] for s in shards for name in DATA_FILES))),
          flush=True)
    if args.inventory_only:
        return 0
    if not shards:
        raise RuntimeError('no complete translation shards found')
    s3 = boto3.client('s3', region_name=args.region, config=Config(
        max_pool_connections=max(10, args.workers), connect_timeout=10, read_timeout=90,
        retries={'mode': 'standard', 'total_max_attempts': 4}))
    s3.head_bucket(Bucket=args.bucket, ExpectedBucketOwner=args.owner)
    worker = Transfer(s3, args.bucket, args.owner, args.prefix, args.scratch)
    uploaded = skipped = failures = sent = 0
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        pending = {executor.submit(worker.upload_shard, shard): shard for shard in shards}
        for future in as_completed(pending):
            shard = pending[future]
            try:
                result = future.result()
            except Exception as error:
                failures += 1
                print(json.dumps(dict(event='shard_error', shard=shard.relative,
                                      error=type(error).__name__, message=str(error))), flush=True)
                continue
            if result['uploaded']:
                uploaded += 1
                sent += result['bytes']
                print(json.dumps(dict(event='shard_verified', shard=shard.relative, **result)), flush=True)
            else:
                skipped += 1
    print(json.dumps(dict(event='cycle_done', uploaded=uploaded, already_verified=skipped,
                          failures=failures, compressed_bytes=sent)), flush=True)
    return int(failures > 0)


if __name__ == '__main__':
    raise SystemExit(main())
