"""Build a bounded CPU-only QAD dataset from tokenizer-aligned curated pools.

The first half is native-visible Indic replay from the selected SFT catalog.
The English half excludes known parents, except optional code responses checked
against the old exact-response catalog; it never loops the same response.
Whole-conversation packing and label decoding reuse the existing Spark path.
No VM, model inference, training, or translation service is launched or stopped.
"""
from __future__ import annotations

import argparse
import base64
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import io
from functools import lru_cache
import json
import multiprocessing
import os
from pathlib import Path
import re
import shutil
import time

import numpy as np
import orjson

from spark_cpt.data import file_sha
from spark_cpt.qad_shard import LANGS, ExactBudget, native_spans, original_family, pack_batch, target_count,view_digest
from spark_cpt.target_language import SCRIPT_OF, answer_consistent, script_counts

ROLE=re.compile(r'<\|(System|User|Tool|Bot)\|>')
ROW_ID=re.compile(br'^\s*\{\s*"id"\s*:\s*"([^"\\]+)"')
END='<｜end▁of▁sentence｜>'
BOS='<｜start▁of▁sentence｜>'


def direct_messages(text,mode):
    """Recover only a simple non-tool exchange for stock-template off rendering."""
    if '<tool_call>' in text or '<|Tool|>' in text: return None
    default=('you are a helpful assistant.\n`thinking_effort` guides on how much to think in your thinking channel '
        '(not including the response channel), supported values include `low` and `high`.\n'
        f'Now the system is invoked with `thinking_effort={mode}`.')
    marks=list(ROLE.finditer(text)); messages=[]
    for i,mark in enumerate(marks):
        body=text[mark.end():marks[i+1].start() if i+1<len(marks) else len(text)]
        body=body.replace(BOS,'').replace(END,'').strip()
        role=mark[1]
        if role=='System':
            if not body.startswith(default): return None
            body=body[len(default):].strip()
            if body: messages.append(dict(role='system',content=body))
        elif role=='User': messages.append(dict(role='user',content=body))
        elif role=='Bot':
            if '</think>' not in body: return None
            body=body.split('</think>',1)[1].strip()
            if not body: return None
            messages.append(dict(role='assistant',content=body))
        else: return None
    if [m['role'] for m in messages if m['role']!='system']!=['user','assistant']: return None
    return messages


def normalized(text):
    return ' '.join(re.findall(r'\w+',text.casefold()))


def fingerprints(text):
    words=normalized(text).split()
    return (hashlib.blake2b(' '.join(words[i:i+13]).encode(),digest_size=8).digest()
            for i in range(max(0,len(words)-12)))


def benchmark_overlap(prompt,blocked_exact,blocked_grams,short_matcher):
    norm=normalized(prompt)
    short_hit=short_matcher is not None and next(short_matcher.iter(' '+norm+' '),None) is not None
    return norm in blocked_exact or short_hit or any(g in blocked_grams for g in fingerprints(prompt))


def tool_trace_ok(text):
    marks=list(ROLE.finditer(text)); pending=0
    for i,match in enumerate(marks):
        role=match[1]
        body=text[match.end():marks[i+1].start() if i+1<len(marks) else len(text)]
        if role in ('Bot','User') and pending: return False
        if role=='Bot': pending+=body.count('<tool_call>')
        if role=='Tool':
            count=body.count('<tool_response>')
            if count>pending: return False
            pending-=count
    return pending==0


def native_family(identifier):
    base=re.sub(r'-(?:hi|bn|ta|te|kn|mr|gu)$','',identifier)
    return original_family(base)


class Store:
    def __init__(self,config):
        import boto3
        from botocore.config import Config
        self.config=config
        self.s3=boto3.Session().client('s3',region_name=config['region'],config=Config(max_pool_connections=48,
                    read_timeout=180,retries={'max_attempts':8,'mode':'standard'}))
        self.bucket=config['bucket']; self.prefix=config['output_prefix'].rstrip('/')
        self.upload_map=None
        if config.get('upload_map'):
            with gzip.open(config['upload_map'],'rt') as handle: self.upload_map=json.load(handle)

    def bytes(self,key,*,expected=None,etag=None):
        from botocore.exceptions import BotoCoreError
        for attempt in range(5):
            try:
                response=self.s3.get_object(Bucket=self.bucket,Key=key,**({'IfMatch':etag} if etag else {}))
                try: data=response['Body'].read()
                finally: response['Body'].close()
                if expected and (len(data)!=expected['bytes'] or hashlib.sha256(data).hexdigest()!=expected['sha256']):
                    raise ValueError('source checksum mismatch: '+key)
                return data
            except (BotoCoreError,OSError):
                if attempt==4: raise
                time.sleep(2**attempt)

    def lines(self,item,*,excluded_families=(),dropped=None):
        """Pinned streaming input. A partial body failure aborts the cell safely."""
        response=self.s3.get_object(Bucket=self.bucket,Key=item['key'],IfMatch='"'+item['etag'].strip('"')+'"')
        try:
            for line in response['Body'].iter_lines(chunk_size=8<<20):
                if not line: continue
                match=ROW_ID.match(line[:512])
                if match and original_family(match[1].decode()) in excluded_families:
                    if dropped is not None: dropped['old_selected_english_parent']+=1
                    continue
                yield orjson.loads(line)
        finally: response['Body'].close()

    def publish(self,path,relative,*,mutable=False):
        """Verify the stored checksum before allowing local payload cleanup."""
        path=Path(path); key=self.prefix+'/'+relative; digest=file_sha(path)
        raw=bytes.fromhex(digest); encoded=base64.b64encode(raw).decode()
        if self.upload_map is None:
            try:
                with path.open('rb') as handle:
                    self.s3.put_object(Bucket=self.bucket,Key=key,Body=handle,ChecksumSHA256=encoded,
                                       **({} if mutable else {'IfNoneMatch':'*'}))
            except self.s3.exceptions.ClientError as error:
                if error.response['Error']['Code'] not in ('PreconditionFailed','ConditionalRequestConflict'): raise
            stored=self.s3.head_object(Bucket=self.bucket,Key=key,ChecksumMode='ENABLED')
            if stored['ContentLength']!=path.stat().st_size or stored.get('ChecksumSHA256')!=encoded:
                raise ValueError('stored output checksum differs: '+relative)
        else:
            import requests
            urls=self.upload_map[relative]
            with path.open('rb') as handle:
                response=requests.put(urls['put'],data=handle,
                    headers={} if mutable else {'If-None-Match':'*'},timeout=(30,300))
            if response.status_code not in (200,412):
                raise RuntimeError(f'output PUT failed with status {response.status_code} for {relative}; refresh scoped upload links')
            result=hashlib.sha256(); size=0
            with requests.get(urls['get'],stream=True,timeout=(30,300)) as response:
                if response.status_code!=200:
                    raise RuntimeError(f'output verification GET failed with status {response.status_code} for {relative}')
                for block in response.iter_content(4<<20): result.update(block); size+=len(block)
            if size!=path.stat().st_size or result.hexdigest()!=digest:
                raise ValueError('independent stored-output checksum differs: '+relative)
        return dict(uri='s3://'+self.bucket+'/'+key,sha256=digest,bytes=path.stat().st_size)


class Cell:
    def __init__(self,config,store,name,bucket,language,targets):
        self.config=config; self.store=store; self.name=name; self.bucket=bucket; self.language=language
        self.root=Path(config['work'])/'cells'/name; self.root.mkdir(parents=True,exist_ok=True)
        self.selector=ExactBudget(targets); self.buffer=[]; self.receipts=[]; self.counter=0
        self.validation=[]; self.validation_receipts=[]; self.validation_targets=0
        self.selected=Counter(); self.dropped=Counter(); self.sources=Counter(); self.modes=Counter()
        self.originals=set(); self.families=set(); self.seen=set()
        self.started=time.time(); self.holdout_modes=set(); self.last_progress=0

    def emit(self,row,split='train'):
        buffer=self.buffer if split=='train' else self.validation
        buffer.append(row)
        if split=='train':
            n=target_count(row); self.selected['targets']+=n; self.selected['views']+=1
            self.sources[row['source']]+=n; self.modes[row['mode']]+=n
            if row['lang']=='en':
                self.selected['known_parent_new_response_targets' if row.get('provenance',{}).get('parent_seen_in_catalog') else 'new_parent_key_targets']+=n
            self.originals.add(row['original_id']); self.families.add(row['family'])
        else:
            self.validation_targets+=target_count(row); self.holdout_modes.add(row['mode'])
        if len(buffer)>=self.config.get('batch_documents',4096): self.flush(split)
        if time.time()-self.last_progress>30:
            self.progress(); self.last_progress=time.time()

    def flush(self,split):
        buffer=self.buffer if split=='train' else self.validation
        if not buffer: return
        receipts=self.receipts if split=='train' else self.validation_receipts
        number=len(receipts)+1
        folder=self.root/split; folder.mkdir(exist_ok=True)
        if shutil.disk_usage(folder).free < self.config.get('minimum_free_gib',20)*(1<<30):
            raise RuntimeError('CPU preparation disk reserve reached; no source or model files removed')
        uri='s3://'+self.store.bucket+'/'+self.store.prefix+'/'+split+'/'+self.name+'/shards'
        receipt=pack_batch(buffer,folder,number=number,length=self.config['sequence_length'],
            tokenizer_sha256=self.config['tokenizer_sha256'],exclusions_sha256=self.config['exclusions_sha256'],
            plan_sha256=self.config['plan_sha256'],uri=uri,seed=self.config['seed'])
        for field in ('payload','index','index_offsets'):
            path=folder/receipt[field]['uri'].rsplit('/',1)[-1]
            stored=self.store.publish(path,split+'/'+self.name+'/shards/'+path.name)
            if stored!=receipt[field]: raise ValueError('uploaded receipt binding differs')
        path=folder/f'{number:06d}.receipt.json'
        path.write_text(json.dumps(receipt,indent=2)+'\n')
        self.store.publish(path,split+'/receipts/'+self.name+f'-{number:06d}.json')
        receipts.append(receipt)
        for field in ('payload','index','index_offsets'):
            (folder/receipt[field]['uri'].rsplit('/',1)[-1]).unlink()
        buffer.clear(); self.progress()

    def offer(self,row):
        family=row['family']
        # All languages/variants with this source-family key share the split.
        if int.from_bytes(hashlib.sha256(family.encode()).digest()[:8],'little')%1000==0:
            if self.validation_targets<self.config.get('validation_targets_per_cell',100000) or row['mode'] not in self.holdout_modes:
                if row['original_id'] not in self.seen:
                    self.seen.add(row['original_id']); self.emit(row,'validation')
            return
        for accepted in self.selector.offer(row): self.emit(accepted)

    def progress(self):
        report=dict(cell=self.name,bucket=self.bucket,language=self.language,
                    selected=dict(self.selected),remaining_targets=self.selector.remaining,
                    durable_training_targets=sum(x['valid_targets'] for x in self.receipts),
                    durable_shards=len(self.receipts),validation_targets=self.validation_targets,
                    source_targets=dict(self.sources),mode_targets=dict(self.modes),dropped=dict(self.dropped),
                    unique_original_views=len(self.originals),unique_source_family_keys=len(self.families),
                    seconds=time.time()-self.started)
        p=self.root/'progress.json'; p.write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(dict(event='cell_progress',**report)),flush=True)
        return report

    def finish(self):
        try: self.selector.finish()
        except ValueError:
            if not self.config.get('allow_shortfall'): raise
        self.flush('train'); self.flush('validation')
        got=sum(r['valid_targets'] for r in self.receipts)
        if got!=self.selector.total:
            if not (self.config.get('allow_shortfall') and got>0 and self.selector.remaining):
                raise ValueError('durable cell target total differs from whole-record budget')
            result_short=self.selector.remaining
            self.selector.total=got; self.selector.remaining=0
            self.dropped['budget_shortfall_tokens']=result_short
        result=self.progress(); result['complete']=True
        p=self.root/'COMPLETE.json'; p.write_text(json.dumps(result,indent=2)+'\n')
        self.store.publish(p,'cells/'+self.name+'/COMPLETE.json')
        return result


def clean(row,tokenizer,config,blocked_exact,blocked_grams,*,native=False,short_matcher=None):
    if len(row['ids'])>config['sequence_length']: return None,'overlength_complete_record'
    if not row['loss_spans']: return None,'no_visible_targets'
    cap=8192 if row['mode']=='off' else 16384
    if any(hi-lo>cap for lo,hi in row['loss_spans']): return None,'trained_turn_exceeds_generation_cap'
    text=tokenizer.decode(row['ids'],skip_special_tokens=False)
    if not tool_trace_ok(text): return None,'incomplete_tool_observations'
    prompts=[]; marks=list(ROLE.finditer(text))
    if not marks or marks[-1][1]!='Bot': return None,'missing_final_assistant_response'
    final=text[marks[-1].end():].split('</think>',1)[-1].replace(END,'').replace(BOS,'').strip()
    if not final: return None,'missing_final_assistant_response'
    for i,m in enumerate(marks):
        if m[1]=='User': prompts.append(text[m.end():marks[i+1].start() if i+1<len(marks) else len(text)].replace(END,'').replace('<｜start▁of▁sentence｜>',''))
    if not prompts: return None,'missing_user_prompt'
    for prompt in prompts:
        if benchmark_overlap(prompt,blocked_exact,blocked_grams,short_matcher):
            return None,'benchmark_prompt_overlap'
    trained='\n'.join(tokenizer.decode(row['ids'][lo:hi],skip_special_tokens=True) for lo,hi in row['loss_spans'])
    if not native and (not answer_consistent(trained,'en') or not answer_consistent(final,'en')):
        return None,'non_english_supervision'
    paragraphs=[p.strip() for p in trained.split('\n\n') if len(p.strip())>=160]
    if paragraphs and max(Counter(paragraphs).values())>=4: return None,'repeated_long_paragraph'
    if native:
        counts=script_counts(trained); own=counts[SCRIPT_OF[row['lang']]]
        if own<8 or own < .5*sum(counts.values()) or not answer_consistent(trained,row['lang']):
            return None,'native_visible_script_mismatch'
        final_counts=script_counts(final)
        if final_counts[SCRIPT_OF[row['lang']]]<8 or not answer_consistent(final,row['lang']):
            return None,'native_final_answer_mismatch'
    # A bounded round-trip catches accidental tokenizer/template changes while
    # the source receipts bind the entire reused tokenized corpus to this tokenizer.
    if int(hashlib.sha256(row['original_id'].encode()).hexdigest()[:8],16)%1000==0:
        if tokenizer.encode(text,add_special_tokens=False).ids!=row['ids']:
            return None,'tokenizer_roundtrip_mismatch'
    return row,None


def restore_cell(cell,spec):
    """Resume only SHA-verified durable packs, rebuilding state from actual tokens."""
    import requests
    link_sets={}
    paths=spec.get('download_maps') or {'s3://'+cell.store.bucket+'/'+spec['output_prefix'].rstrip('/')+'/':spec['download_map']}
    for prefix,path in paths.items():
        with gzip.open(path,'rt') as handle:link_sets[prefix]=json.load(handle)
    seen=Counter(); views=set(); digests=set()
    catalog=[(str(path.relative_to(spec['cell'])),file_sha(path))
             for split in ('train','validation')
             for path in sorted((Path(spec['cell'])/split).glob('*.receipt.json'))]
    identity=hashlib.sha256(json.dumps(catalog,separators=(',',':')).encode()).hexdigest()
    if identity!=spec['receipts_sha256']: raise ValueError('resume receipt catalog differs')
    for split in ('train','validation'):
        for path in sorted((Path(spec['cell'])/split).glob('*.receipt.json')):
            receipt=json.loads(path.read_text())
            if (receipt['tokenizer_sha256']!=cell.config['tokenizer_sha256']
                    or receipt['exclusions_sha256']!=cell.config['exclusions_sha256']
                    or receipt['sequence_length']!=cell.config['sequence_length']):
                raise ValueError('resume source tokenizer or exclusions differ')
            bodies={}
            for field in ('payload','index'):
                item=receipt[field]
                base=next((p for p in sorted(link_sets,key=len,reverse=True) if item['uri'].startswith(p)),None)
                if base is None: raise ValueError('resume payload outside approved source')
                relative=item['uri'][len(base):]
                response=requests.get(link_sets[base][relative]['get'],timeout=(30,300))
                if response.status_code!=200: raise RuntimeError('resume source GET failed: '+relative)
                body=response.content
                if len(body)!=item['bytes'] or hashlib.sha256(body).hexdigest()!=item['sha256']:
                    raise ValueError('resume source checksum differs')
                bodies[field]=body
            payload=np.frombuffer(bodies['payload'],dtype='<u2').reshape(-1,receipt['sequence_length'])
            count=0
            for number,line in enumerate(bodies['index'].splitlines()):
                for segment in orjson.loads(line)['segments']:
                    doc=segment['document']; family=doc['family']; identifier=doc['original_id']
                    if doc['bucket']!=cell.bucket or doc['lang']!=cell.language:
                        raise ValueError('resume document belongs to another cell')
                    ids=payload[number,segment['start']:segment['end']]; spans=segment['loss_spans']
                    n=sum(hi-lo for lo,hi in spans); count+=n; digest=view_digest(family,ids,spans)
                    if digest in digests: raise ValueError('duplicate response in resume catalog')
                    seen[family]+=1; views.add(identifier); digests.add(digest)
                    if split=='train':
                        cell.selected['targets']+=n; cell.selected['views']+=1
                        key='known_parent_new_response_targets' if doc.get('provenance',{}).get('parent_seen_in_catalog') else 'new_parent_key_targets'
                        cell.selected[key]+=n; cell.sources[doc['source']]+=n; cell.modes[doc['mode']]+=n
                        cell.originals.add(identifier); cell.families.add(family)
                    else:
                        cell.validation_targets+=n; cell.holdout_modes.add(doc['mode']); cell.seen.add(identifier)
            if count!=receipt['valid_targets']: raise ValueError('resume label count differs')
            target=cell.root/split/path.name; target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes(path.read_bytes())
            (cell.receipts if split=='train' else cell.validation_receipts).append(receipt)
    cell.selector.remaining-=cell.selected['targets']
    if cell.selector.remaining<=0: raise ValueError('resume budget must leave new targets to select')
    cell.progress()
    return seen,views,digests


def build(config):
    from tokenizers import Tokenizer
    identity={k:v for k,v in config.items() if k not in ('plan_sha256','upload_map')}
    expected=hashlib.sha256(json.dumps(identity,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    if expected!=config['plan_sha256']: raise ValueError('immutable preparation plan differs')
    if file_sha(config['tokenizer'])!=config['tokenizer_sha256']: raise ValueError('selected tokenizer differs')
    if file_sha(config['holdout_texts'])!=config['exclusions_sha256']: raise ValueError('benchmark exclusion text binding differs')
    if file_sha(config['english_inventory'])!=config['english_inventory_sha256']:
        raise ValueError('English source inventory differs')
    for name,expected_hash in config['catalog_hashes'].items():
        if file_sha(Path(config['work'])/name)!=expected_hash:
            raise ValueError('source exposure catalog differs: '+name)
    store=Store(config); root=Path(config['work'])
    with gzip.open(root/'old-receipts.json.gz','rt') as handle: old=json.load(handle)
    with gzip.open(root/'old-english-families.txt.gz','rt') as handle: old_english={line.strip() for line in handle}
    old_views=set()
    if config.get('old_english_views'):
        path=Path(config['old_english_views'])
        if file_sha(path)!=config['old_english_views_sha256']: raise ValueError('response exclusion catalog differs')
        data=path.read_bytes()
        if len(data)%16: raise ValueError('response exclusion geometry differs')
        old_views={data[i:i+16] for i in range(0,len(data),16)}
    heldout=[orjson.loads(line)['text'] for line in Path(config['holdout_texts']).read_bytes().split(b'\n') if line.strip()]
    blocked_exact={normalized(t) for t in heldout}; blocked_grams={g for t in heldout for g in fingerprints(t)}
    if len(blocked_exact)<10000: raise ValueError('benchmark exclusion inventory is incomplete')
    import ahocorasick
    short_matcher=ahocorasick.Automaton()
    for text in blocked_exact:
        if len(text)>=20 and 3<=len(text.split())<13: short_matcher.add_word(' '+text+' ',True)
    short_matcher.make_automaton()
    with gzip.open(config['english_inventory'],'rt') as handle: english_files=json.load(handle)
    tokenizer=Tokenizer.from_file(config['tokenizer']); think_close=tokenizer.token_to_id('</think>')
    call_open=tokenizer.token_to_id('<tool_call>')
    if think_close is None or call_open is None: raise ValueError('selected tokenizer lacks stock chat markers')
    def native_job(lang,targets):
        cell=Cell(config,store,lang+'_indic','indic_retention',lang,targets)
        mine=[entry for entry in old if entry['receipt']['leaf'].split('/')[0]==lang]
        mine.sort(key=lambda e:hashlib.sha256((config['seed']+e['key']).encode()).digest())
        seen_pass=set()
        for exposure in range(1,config.get('max_indic_presentations',2)+1):
            seen_pass.clear()
            for entry in mine:
                if not cell.selector.remaining: return cell.finish()
                receipt=entry['receipt']
                metadata=store.bytes(entry['index_key'],expected=receipt['index'],etag=entry['index_etag'])
                payload_key=entry['index_key'].rsplit('/',1)[0]+'/'+receipt['payload']['uri'].rsplit('/',1)[-1]
                raw=store.bytes(payload_key,expected=receipt['payload'])
                payload=np.frombuffer(raw,dtype='<u2').reshape(-1,receipt['sequence_length'])
                for number,line in enumerate(metadata.splitlines()):
                    descriptor=orjson.loads(line)
                    for segment in descriptor['segments']:
                        doc=segment['document']; source=doc['source']; identifier=doc['id']
                        if source not in config['native_sources'] or identifier in seen_pass: continue
                        seen_pass.add(identifier)
                        ids=payload[number,segment['start']:segment['end']].tolist()
                        spans=native_spans(ids,segment['loss_spans'],think_close)
                        # Tool calls train in the agent/code domain, not native retention.
                        visible=[]
                        for lo,hi in spans:
                            end=next((i for i in range(lo,hi) if ids[i]==call_open),hi)
                            if lo<end: visible.append([lo,end])
                        row=dict(doc,id=identifier+f'/{config.get("exposure_tag","qad5b")}/{exposure}',original_id=identifier,
                            family=native_family(identifier),ids=ids,loss_spans=visible,
                            bucket='indic_retention',replay=True,exposure=exposure,loss_kind='native_visible',
                            provenance=dict(old_receipt=entry['key'],original_catalog_replay=True,
                                exact_checkpoint_exposure_verified=False))
                        row,reason=clean(row,tokenizer,config,blocked_exact,blocked_grams,native=True,short_matcher=short_matcher)
                        if reason: cell.dropped[reason]+=1; continue
                        cell.offer(row)
                        if not cell.selector.remaining: return cell.finish()
        return cell.finish()
    def english_job(bucket,targets):
        cell=Cell(config,store,'en_'+bucket,bucket,'en',targets)
        from spark_cpt.sft_render import Renderer
        renderer=Renderer(config['template'],config['tokenizer'],config['sequence_length'])
        sources=set(config['english_sources'][bucket]); seen=Counter(); seen_views=set(); seen_digests=set()
        if config.get('resume_cells',{}).get(cell.name):
            seen,seen_views,seen_digests=restore_cell(cell,config['resume_cells'][cell.name])
        allow_new_response=bucket=='code' and bool(old_views)
        @lru_cache(maxsize=100000)
        def blocked_prompt(text):
            return benchmark_overlap(text,blocked_exact,blocked_grams,short_matcher)
        files=[f for f in english_files if f['key'].rsplit('/',1)[-1].split('-')[0] in sources]
        files.sort(key=lambda f:hashlib.sha256((config['seed']+f['key']).encode()).digest())
        def candidates():
            if bucket=='code' and config.get('public_code'):
                from spark_cpt.qad_public_code import rows
                yield from rows(config,seen,seen_views,blocked_prompt,cell.dropped)
            if bucket=='math' and config.get('public_math'):
                from spark_cpt.qad_public_math import rows
                yield from rows(config)
            for item in files:
                for row in store.lines(item,excluded_families=() if allow_new_response else old_english,dropped=cell.dropped):
                    yield dict(row,provenance=dict(source_key=item['key'],source_etag=item['etag']))
            if bucket=='math' and config.get('public_math'):
                from spark_cpt.qad_public_math import rows
                yield from rows(config,variant=1)
        for row in candidates():
                family=row.get('family') or original_family(row['id'])
                parent_seen=family in old_english
                if parent_seen and not allow_new_response: cell.dropped['old_selected_english_parent']+=1; continue
                digest=view_digest(family,row['ids'],row['loss_spans'])
                if allow_new_response and digest in old_views:
                    cell.dropped['old_exact_english_response']+=1; continue
                limit=2 if row['source']=='en_openr1_verified' else config.get('max_code_views_per_family',1) if bucket=='code' else 1
                if seen[family]>=limit or row['id'] in seen_views:
                    cell.dropped['duplicate_english_parent_or_view']+=1; continue
                original=row
                if (bucket in ('science','agents_and_instructions','code') and row['mode']!='off'
                        and int(hashlib.sha256(family.encode()).hexdigest()[:8],16)%10==0):
                    messages=direct_messages(tokenizer.decode(row['ids'],skip_special_tokens=False),row['mode'])
                    if messages:
                        rendered,reason=renderer.render(messages,'en')
                        if rendered:
                            provenance=dict(row.get('provenance',{}),derived_from_view=row['id'],
                                variant='stock_off_template_without_explicit_thought')
                            row=dict(row,**rendered); row['id']+='/off'; row['provenance']=provenance
                digest=view_digest(family,row['ids'],row['loss_spans'])
                if allow_new_response and digest in old_views:
                    row=original; digest=view_digest(family,row['ids'],row['loss_spans'])
                    cell.dropped['duplicate_off_variant_reverted']+=1
                if digest in seen_digests: cell.dropped['duplicate_response_within_release']+=1; continue
                row=dict(row,original_id=row['id'],family=family,bucket=bucket,replay=False,exposure=1,
                         loss_kind='assistant',provenance=dict(row.get('provenance',{}),
                         original_english_catalog_parent_absent=not parent_seen,parent_seen_in_catalog=parent_seen,
                         exact_old_catalog_response_absent=allow_new_response,later_opd_overlap_verified=False))
                row,reason=clean(row,tokenizer,config,blocked_exact,blocked_grams,short_matcher=short_matcher)
                if reason: cell.dropped[reason]+=1; continue
                seen[family]+=1; seen_views.add(row['id']); seen_digests.add(digest); cell.offer(row)
                if not cell.selector.remaining: return cell.finish()
        return cell.finish()
    jobs=[]
    shares=config['budgets']; indi=shares['indic_retention']; quotient,remainder=divmod(indi,len(LANGS))
    for i,lang in enumerate(LANGS): jobs.append((native_job,(lang,quotient+(i<remainder))))
    jobs.extend((english_job,(b,n)) for b,n in shares.items() if b!='indic_retention')
    names=[l+'_indic' for l in LANGS]+['en_'+b for b in shares if b!='indic_retention']
    if config.get('only_cells'):
        requested=set(config['only_cells'])
        if not requested or requested-set(names): raise ValueError('unknown requested data cells')
        pairs=[(n,j) for n,j in zip(names,jobs) if n in requested]
        names=[n for n,_ in pairs]; jobs=[j for _,j in pairs]
    results=[]
    if config.get('execution','threads')=='fork':
        # The worker is Linux. Fork keeps large immutable exclusion catalogs
        # shared while Python filtering runs on independent CPU cores.
        context=multiprocessing.get_context('fork')
        def run_child(function,args):
            nonlocal store,tokenizer
            store=Store(config); tokenizer=Tokenizer.from_file(config['tokenizer'])
            function(*args)
        processes=[context.Process(target=run_child,args=(function,args)) for function,args in jobs]
        for process in processes: process.start()
        for process in processes: process.join()
        if any(p.exitcode for p in processes):
            raise RuntimeError('one or more data cells are incomplete; no READY marker published')
        for name in names:
            results.append(json.loads((root/'cells'/name/'COMPLETE.json').read_text()))
    else:
        with ThreadPoolExecutor(max_workers=config.get('workers',8)) as pool:
            futures=[pool.submit(function,*args) for function,args in jobs]
            for future in futures: results.append(future.result())
    total=sum(r['selected']['targets'] for r in results)
    if config.get('only_cells'):
        if any(set(r['mode_targets'])!={'off','low','high'} for r in results):
            raise ValueError('a corrected cell lacks off/low/high coverage')
        report=dict(schema='spark_qad_cell_set_v1',complete=True,partial_dataset=True,scored_targets=total,
                    cells=results,plan_sha256=config['plan_sha256'],tokenizer_sha256=config['tokenizer_sha256'],
                    exclusions_sha256=config['exclusions_sha256'],sequence_length=config['sequence_length'])
        p=root/'CELL_SET_COMPLETE.json'; p.write_text(json.dumps(report,indent=2)+'\n')
        store.publish(p,'CELL_SET_COMPLETE.json'); return report
    indic_got=sum(r['selected']['targets'] for r in results if r['bucket']=='indic_retention')
    if not config.get('allow_shortfall'):
        if total!=sum(shares.values()) or indic_got!=shares['indic_retention']:
            raise ValueError('final target budget differs from the configured shares')
    if any(set(r['mode_targets'])!={'off','low','high'} for r in results):
        raise ValueError('a data cell lacks off/low/high coverage; no READY marker published')
    report=dict(schema='spark_qad_first5b_v1',complete=True,scored_targets=total,cells=results,
        tokenizer_sha256=config['tokenizer_sha256'],exclusions_sha256=config['exclusions_sha256'],
        plan_sha256=config['plan_sha256'],sequence_length=config['sequence_length'],
        upload_checksums_verified=True,native_gpu_qualified=False,training_launched=False,
        native_thinking_counted_as_retention=False,english_loops=0,
        novelty_limitations='English source-parent exclusion covers the old selected catalog; later OPD and cross-language semantic overlap are not proven.',
        quality_limitations='Source-curated references, structural/benchmark/script filters; not every reasoning step or supplied program independently re-executed.')
    p=root/'COMPLETE.json'; p.write_text(json.dumps(report,indent=2)+'\n')
    store.publish(p,'COMPLETE.json')
    ready=root/'READY'; ready.write_text(config['plan_sha256']+'\n'); store.publish(ready,'READY')
    print(json.dumps(dict(event='complete',scored_targets=total)),flush=True)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--config',required=True)
    config=json.loads(Path(parser.parse_args().config).read_text())
    build(config)
