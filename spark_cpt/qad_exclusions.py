"""Augment public benchmark exclusions using pinned Parquet columns only.

Avoids dataset loader feature-conversion issues and never reads executable
dataset scripts. Evaluation strings are excluded, never training records.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path


SOURCES=[
    ('google/IFEval',None,('prompt',)),
    ('openai/openai_humaneval',None,('prompt',)),
    ('google-research-datasets/mbpp','full/',('text',)),
    ('livecodebench/code_generation_lite','release_v6/',('question_content',)),
    ('princeton-nlp/SWE-bench_Verified',None,('problem_statement',)),
    ('princeton-nlp/SWE-bench','data/test-',('problem_statement',)),
]
PINNED_REVISIONS={
    # The current repository layout no longer necessarily retains these files.
    # This published release-v6 snapshot is the protected benchmark version.
    'livecodebench/code_generation_lite':'a16d03780493b939b3601fb9da2ac3ed2b23caa2',
}


def collect(work):
    from huggingface_hub import HfApi,HfFileSystem
    import pyarrow.parquet as pq
    root=Path(work)
    # Unicode paragraph separators can occur inside a valid JSON string.
    # JSONL is delimited by LF, not by str.splitlines()'s Unicode boundaries.
    with (root/'holdout-base.jsonl').open() as handle:
        base=[json.loads(line)['text'] for line in handle if line.strip()]
    base_receipt=json.loads((root/'holdout-base-receipt.json').read_text())
    api=HfApi(); jobs=[]; sources=[]
    for repo,prefix,columns in SOURCES:
        info=api.dataset_info(repo,revision=PINNED_REVISIONS.get(repo),files_metadata=True)
        paths=[f.rfilename for f in info.siblings if f.rfilename.endswith(('.parquet','.jsonl'))
               and (prefix is None or f.rfilename.startswith(prefix))]
        if not paths: raise ValueError('benchmark data files missing: '+repo)
        sources.append(dict(repo=repo,revision=info.sha,files=paths,columns=list(columns)))
        jobs.extend((repo,info.sha,path,columns) for path in paths)
    def read(job):
        repo,revision,path,columns=job; fs=HfFileSystem()
        with fs.open(f'datasets/{repo}@{revision}/{path}','rb',block_size=1<<20) as stream:
            if path.endswith('.jsonl'):
                rows=[json.loads(line) for line in stream if line.strip()]
            else:
                table=pq.ParquetFile(stream).read(columns=list(columns))
                rows=table.to_pylist()
        if not rows or any(set(columns)-set(row) for row in rows):
            raise ValueError('missing benchmark question column: '+repo+'/'+path)
        texts=[str(row[column]) for row in rows for column in columns if row[column]]
        return repo,texts
    counts={}
    with ThreadPoolExecutor(max_workers=6) as pool:
        for repo,texts in pool.map(read,jobs):
            counts[repo]=counts.get(repo,0)+len(texts); base.extend(texts)
            print(json.dumps(dict(event='holdout_columns',repo=repo,texts=counts[repo])),flush=True)
    failures=base_receipt['failures'].copy()
    if counts.get('google/IFEval',0)>=500: failures.pop('google/IFEval',None)
    if failures: raise ValueError('unresolved base benchmark collection failures: '+json.dumps(failures))
    unique=sorted(set(base)); path=root/'holdout-texts.jsonl'
    with path.open('w') as handle:
        for text in unique: handle.write(json.dumps(dict(text=text),ensure_ascii=False)+'\n')
    report=dict(complete=True,distinct_texts=len(unique),source_revisions=sources,
                extra_source_counts=counts,base_distinct_texts=base_receipt['distinct_texts'],
                failures=failures,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                method='exact normalized questions and deterministic 13-word fingerprints; not a semantic contamination proof')
    (root/'holdout-receipt.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--work',required=True)
    collect(parser.parse_args().work)
