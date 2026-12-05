"""Prepare a small, development-only code-off validation supplement.

Uses MBPP's published sanitized *training* split, never its final test split.
These references are not used for optimizer updates or counted in the 5B stream.
Downloaded programs are parsed for syntax, never executed by this preparer.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path

from spark_cpt.data import file_sha
from spark_cpt.qad_shard import pack_batch

REPO='google-research-datasets/mbpp'
REVISION='4bb6404fdc6cacfda99d4ac4205087b89d32030c'


def build(output,tokenizer,template,exclusions_sha256,n=64):
    from huggingface_hub import HfFileSystem
    import pyarrow.parquet as pq
    from spark_cpt.sft_render import Renderer
    root=Path(output)
    if root.exists():raise ValueError('immutable development validation output already exists')
    root.mkdir(parents=True);renderer=Renderer(template,tokenizer,32768)
    source=f'datasets/{REPO}@{REVISION}/sanitized/train-00000-of-00001.parquet'
    with HfFileSystem().open(source,'rb') as stream:
        parquet=pq.ParquetFile(stream)
        try:records=parquet.read().to_pylist()
        finally:parquet.close()
    records.sort(key=lambda r:hashlib.sha256(('20261205/'+str(r['task_id'])).encode()).digest())
    identity=dict(repo=REPO,revision=REVISION,config='sanitized',split='train',n=n,
        tokenizer_sha256=file_sha(tokenizer),template_sha256=file_sha(template),development_only=True,
        benchmark_exclusions_sha256=exclusions_sha256)
    plan=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest();rows=[]
    for record in records:
        prompt=record['prompt'];code='\n'.join([*(record.get('test_imports') or []),record['code']])
        try:ast.parse(code)
        except SyntaxError:continue
        rendered,reason=renderer.render([dict(role='user',content=prompt),
            dict(role='assistant',content='```python\n'+code.strip()+'\n```')],'en')
        if reason:continue
        identifier='qad-dev-mbpp-train/'+str(record['task_id'])
        family='english-user-turns/'+hashlib.sha256(json.dumps([prompt]).encode()).hexdigest()[:16]
        rows.append(dict(rendered,id=identifier,original_id=identifier,family=family,lang='en',
            source='en_qat_mbpp_dev_off',bucket='code',replay=False,exposure=1,loss_kind='assistant',
            provenance=dict(**identity,task_id=record['task_id'],publisher_gold=True,
                optimizer_training_permitted=False,program_executed_here=False)))
        if len(rows)==n:break
    if len(rows)!=n:raise ValueError('insufficient complete MBPP development references')
    uri='s3://nemotron-training-data-us-east-1/spark-cpt/qat-ready-20261205-v1/dev-validation/shards'
    receipt=pack_batch(rows,root/'shards',number=1,length=32768,tokenizer_sha256=file_sha(tokenizer),
        exclusions_sha256=exclusions_sha256,
        plan_sha256=plan,uri=uri,seed='qad-dev-20261205')
    # This separate development source is combined only in the validation reader.
    receipt['development_validation_only']=True
    receipt['training_exclusions_applied_to_this_validation_source']=False
    folder=root/'receipts';folder.mkdir();(folder/'mbpp-dev.json').write_text(json.dumps(receipt,indent=2)+'\n')
    (root/'source.json').write_text(json.dumps(identity|{'plan_sha256':plan,'views':len(rows)},indent=2)+'\n')
    return receipt


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--tokenizer',required=True);p.add_argument('--template',required=True)
    p.add_argument('--exclusions-sha256',required=True)
    a=p.parse_args();print(json.dumps(build(a.output,a.tokenizer,a.template,a.exclusions_sha256)))
