"""Pinned R1 code references with publisher execution evidence and exact code binding.

No teacher generation or execution of downloaded programs. Prompts are recovered
from pinned upstream training splits using NVIDIA's published index mapping.
"""
from contextlib import closing
import gzip
import hashlib
import json
import random
import re
from pathlib import Path

LICENSES={'apache-2.0','mit','cc-by-4.0','odc-by','odc-by-1.0','odc-by-4.0'}


def source_prompt(source,row):
    prompt=row.get('question') if source=='taco' else row.get('description')
    if not isinstance(prompt,str) or not prompt.strip(): return None
    if source=='open-r1/codeforces':
        for field,label in [('input_format','Input'),('output_format','Output')]:
            if row.get(field): prompt+='\n\n'+label+'\n\n'+row[field]
        if row.get('examples'):
            prompt+='\n\nExamples'
            for example in row['examples']:
                for field,label in [('input','Input'),('output','Output')]:
                    if example.get(field) is not None: prompt+='\n\n'+label+'\n\n'+example[field]
        if row.get('note'): prompt+='\n\nNote\n\n'+row['note']
    return prompt


def parquet_rows(repo,revision,prefix,columns):
    from huggingface_hub import HfApi,HfFileSystem
    import pyarrow.parquet as pq
    info=HfApi().dataset_info(repo,revision=revision)
    if info.sha!=revision: raise ValueError('code source revision differs')
    paths=sorted(f.rfilename for f in info.siblings if f.rfilename.startswith(prefix)
                 and f.rfilename.endswith('.parquet'))
    if not paths: raise ValueError('pinned code source files missing')
    fs=HfFileSystem()
    for path in paths:
        with fs.open(f'datasets/{repo}@{revision}/{path}','rb',block_size=8<<20) as stream:
            parquet=pq.ParquetFile(stream)
            try:
                for batch in parquet.iter_batches(batch_size=32,columns=columns,use_threads=False):
                    yield from batch.to_pylist()
            finally: parquet.close()


def prompt_catalog(spec):
    from huggingface_hub import HfFileSystem
    import orjson
    result={}; fs=HfFileSystem()
    for source,item in spec['prompt_sources'].items():
        prompts=[]
        if source=='apps':
            with fs.open(f"datasets/{item['repo']}@{item['revision']}/train.jsonl",'rb') as stream:
                for line in stream:
                    if line.strip(): prompts.append(orjson.loads(line)['question'])
        else:
            columns=['question'] if source=='taco' else ['description'] if source=='code_contests' else [
                'description','input_format','output_format','examples','note']
            with closing(parquet_rows(item['repo'],item['revision'],item['prefix'],columns)) as records:
                for row in records:
                    # Preserve null rows: dropping one would shift every later index.
                    prompts.append(source_prompt(source,row))
        result[source]=prompts
    return result


def reference(row):
    try:
        if float(row['pass_rate'])!=1.0 or row['judgement'].strip().lower()!='right': return None
    except (KeyError,TypeError,ValueError,AttributeError): return None
    text=row.get('r1_generation'); solution=row.get('solution')
    if not isinstance(text,str) or not isinstance(solution,str): return None
    solution=solution.strip()
    if '</think>' not in text or not solution: return None
    thought,answer=text.split('</think>',1)
    thought=thought.strip().removeprefix('<think>').strip(); answer=answer.strip()
    codes=re.findall(r'```[^\n]*\n(.*?)```',answer,re.S)
    if not thought or not answer or not any(code.strip()==solution for code in codes): return None
    return thought,answer


def load_prompts(config):
    spec=config['public_code']; cache=Path(config['work'])/'public-code-prompts.json.gz'
    identity=hashlib.sha256(json.dumps(spec['prompt_sources'],sort_keys=True).encode()).hexdigest()
    if cache.exists():
        with gzip.open(cache,'rt') as handle: result=json.load(handle)
        if result['source_spec_sha256']!=identity: raise ValueError('cached prompt sources differ')
        return result['prompts']
    prompts=prompt_catalog(spec)
    with gzip.open(cache,'wt') as handle: json.dump(dict(source_spec_sha256=identity,prompts=prompts),handle)
    print(json.dumps(dict(event='public_code_prompts_ready',rows={k:len(v) for k,v in prompts.items()},
                          missing={k:sum(not x for x in v) for k,v in prompts.items()})),flush=True)
    return prompts


def rows(config,seen,seen_views=(),blocked_prompt=None,dropped=None):
    from huggingface_hub import HfApi,HfFileSystem
    import pyarrow.parquet as pq
    from spark_cpt.sft_render import Renderer
    spec=config['public_code']; prompts=load_prompts(config)
    info=HfApi().dataset_info(spec['repo'],revision=spec['revision'])
    if info.sha!=spec['revision']: raise ValueError('code generation revision differs')
    paths=[f.rfilename for f in info.siblings if f.rfilename.startswith(('train/python/','train/cpp/'))
           and f.rfilename.endswith('.parquet')]
    random.Random(config['seed']).shuffle(paths)
    renderer=Renderer(config['template'],config['tokenizer'],config['sequence_length']); fs=HfFileSystem()
    columns=['id','question_id','license','r1_generation','solution','judgement','pass_rate','dataset','split','index']
    for path in paths:
        with fs.open(f"datasets/{spec['repo']}@{spec['revision']}/{path}",'rb',block_size=8<<20) as stream:
            parquet=pq.ParquetFile(stream)
            try:
                for batch in parquet.iter_batches(batch_size=32,columns=columns,use_threads=False):
                    for record in batch.to_pylist():
                        if record.get('split')!='train': continue
                        if str(record.get('license','')).lower() not in LICENSES: continue
                        identity='ocr2/'+record['id']
                        if identity in seen_views: continue
                        source=record.get('dataset')
                        if source not in prompts: continue
                        try:
                            index=int(record['index'])
                            if index<0: continue
                            problem=prompts[source][index]
                        except (KeyError,IndexError,ValueError,TypeError): continue
                        if not isinstance(problem,str) or not problem.strip(): continue
                        family='english-user-turns/'+hashlib.sha256(json.dumps([problem],ensure_ascii=True).encode()).hexdigest()[:16]
                        if seen[family]>=config.get('max_code_views_per_family',2): continue
                        if blocked_prompt is not None and blocked_prompt(problem):
                            if dropped is not None:dropped['benchmark_prompt_overlap_before_tokenization']+=1
                            continue
                        pair=reference(record)
                        if pair is None: continue
                        thought,answer=pair
                        direct=int(hashlib.sha256(family.encode()).hexdigest()[:8],16)%10==0
                        messages=[dict(role='user',content=problem),dict(role='assistant',content=answer)]
                        if not direct: messages[-1]['reasoning_content']=thought
                        rendered,reason=renderer.render(messages,'en',effort='low' if len(thought)<=6000 else 'high')
                        if reason: continue
                        yield dict(rendered,id=identity,original_id=identity,family=family,lang='en',source='en_ocr2_pass1',
                            provenance=dict(repo=spec['repo'],revision=spec['revision'],file=path,
                                prompt_source=source,prompt_revision=spec['prompt_sources'][source]['revision'],
                                prompt_index=int(record['index']),question_id=record['question_id'],license=record['license'],
                                publisher_execution_pass_rate=1.0,executed_solution_matches_final_code=True,
                                all_reasoning_steps_verified=False))
            finally: parquet.close()
