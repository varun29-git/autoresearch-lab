"""Verified open-teacher math references rendered with the stock Spark template."""
import hashlib
import json
from contextlib import closing


def records(config):
    """Read pinned columns synchronously; close scanners on an early budget stop."""
    from huggingface_hub import HfApi,HfFileSystem
    import pyarrow.parquet as pq
    import random
    spec=config['public_math']; api=HfApi()
    info=api.dataset_info(spec['repo'],revision=spec['revision'])
    if info.sha!=spec['revision']: raise ValueError('math dataset revision differs')
    paths=[f.rfilename for f in info.siblings if f.rfilename.startswith(spec['config']+'/')
           and f.rfilename.endswith('.parquet')]
    if not paths: raise ValueError('pinned math Parquet files missing')
    random.Random(config['seed']).shuffle(paths)
    columns=['problem','source','uuid','generations','correctness_math_verify','is_reasoning_complete']
    fs=HfFileSystem()
    for path in paths:
        with fs.open(f"datasets/{spec['repo']}@{spec['revision']}/{path}",'rb',block_size=8<<20) as stream:
            parquet=pq.ParquetFile(stream)
            try:
                for batch in parquet.iter_batches(batch_size=32,columns=columns,use_threads=False):
                    yield from batch.to_pylist()
            finally: parquet.close()


def references(row):
    """R1 answers accepted by Math-Verify, never a Llama-only judge verdict."""
    correct=row.get('correctness_math_verify') or []
    complete=row.get('is_reasoning_complete') or []
    for i,text in enumerate(row.get('generations') or []):
        if i>=len(correct) or correct[i] is not True or i>=len(complete) or complete[i] is not True:
            continue
        if not isinstance(text,str) or '</think>' not in text: continue
        thought,answer=text.split('</think>',1)
        thought=thought.strip().removeprefix('<think>').strip(); answer=answer.strip()
        if thought and answer: yield thought,answer


def rows(config,variant=0):
    from spark_cpt.sft_render import Renderer
    spec=config['public_math']
    renderer=Renderer(config['template'],config['tokenizer'],config['sequence_length'])
    with closing(records(config)) as data:
        for record in data:
            problem=record.get('problem')
            if not isinstance(problem,str) or not problem.strip(): continue
            key=json.dumps([problem],ensure_ascii=True)
            family='english-user-turns/'+hashlib.sha256(key.encode()).hexdigest()[:16]
            # Distinct families get first priority. A second independently accepted
            # trace is considered only after the first pass and unused older pools.
            direct=int(hashlib.sha256(family.encode()).hexdigest()[:8],16)%10==0
            pairs=list(references(record))
            if variant:
                if direct or len(pairs)<2: continue
                first_words=pairs[0][0].casefold().split()
                second_words=pairs[1][0].casefold().split()
                first_grams={tuple(first_words[i:i+7]) for i in range(max(0,len(first_words)-6))}
                second_grams={tuple(second_words[i:i+7]) for i in range(max(0,len(second_words)-6))}
                if first_grams and second_grams and len(first_grams & second_grams)/len(first_grams | second_grams)>.7:
                    continue
                pairs=pairs[1:2]
            for thought,answer in pairs:
                messages=[dict(role='user',content=problem),dict(role='assistant',content=answer)]
                if not direct: messages[-1]['reasoning_content']=thought
                effort='low' if len(thought)<=6000 else 'high'
                rendered,reason=renderer.render(messages,'en',effort=effort)
                if reason: continue
                if any(hi-lo>(8192 if direct else 16384) for lo,hi in rendered['loss_spans']): continue
                identity='openr1/'+str(record.get('uuid') or hashlib.sha256(problem.encode()).hexdigest())
                identity+='/'+hashlib.sha256((thought+'\n'+answer).encode()).hexdigest()[:16]
                yield dict(rendered,id=identity,original_id=identity,family=family,lang='en',source='en_openr1_verified',
                    provenance=dict(repo=spec['repo'],revision=spec['revision'],config=spec['config'],
                        source=record.get('source'),math_verify_accepted=True,reasoning_complete=True,
                        llama_only_acceptance=False,all_reasoning_steps_verified=False))
                break
