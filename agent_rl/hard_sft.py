"""Continue on existing whole agent/customer trajectories in low/high/off modes."""
from __future__ import annotations
import argparse
from collections import Counter,defaultdict
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import random
import signal
import threading
import time
from types import SimpleNamespace

LANGS={'en':.4,'hi':.12,'bn':.08,'ta':.08,'te':.08,'kn':.08,'mr':.08,'gu':.08}
MODES={'off':.4,'low':.35,'high':.25}
CATEGORIES={'customer':.4,'tools':.4,'grounded':.2}
SOURCES={'en_agent2cs':'customer','agentcs':'customer','en_agent4tc':'tools','agentv4':'tools',
         'en_agent2tc':'tools','en_toucan':'tools','en_agent4ka':'grounded','agentsearch':'grounded','en_agent2search':'grounded'}


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8<<20),b''):h.update(block)
    return h.hexdigest()


def prepare(config):
    import numpy as np
    from tokenizers import Tokenizer
    from agent_rl.protocol import ROLE,CALL,strict_calls,BOS,END
    from agent_rl.prepare import validate_conversation
    tok=Tokenizer.from_file(config['tokenizer']);rejected=Counter()
    def audit(ids):
        text=tok.decode(ids,skip_special_tokens=False);marks=list(ROLE.finditer(text));messages=[];tools=[]
        import re
        for i,m in enumerate(marks):
            role={'bot':'assistant','developer':'system'}.get(m.group(1).lower(),m.group(1).lower())
            body=text[m.end():marks[i+1].start() if i+1<len(marks) else len(text)].replace(BOS,'').replace(END,'').strip()
            if role=='system':
                block=re.search(r'<tools>(.*?)</tools>',body,re.S)
                if block:
                    tools.extend({'type':'function','function':json.loads(l)} for l in block.group(1).splitlines() if l.strip())
                messages.append({'role':role,'content':body})
            elif role=='assistant':
                if '</think>' not in body:raise ValueError('missing_answer_boundary')
                body=body.split('</think>',1)[1];msg={'role':role,'content':CALL.sub('',body).strip()}
                blocks=CALL.findall(body)
                if blocks:
                    calls=strict_calls(''.join('<tool_call>'+b+'</tool_call>' for b in blocks),
                          {t['function']['name']:t['function'].get('parameters',{}) for t in tools})
                    msg['tool_calls']=[{'type':'function','function':c} for c in calls]
                messages.append(msg)
            elif role=='tool':messages.extend({'role':'tool','content':b} for b in re.findall(r'<tool_response>(.*?)</tool_response>',body,re.S))
            else:messages.append({'role':role,'content':body})
        validate_conversation(messages,tools)
    rows=[];counts=Counter();seen=set();sources={}
    excluded=set()
    if config.get('exclude'):
        with open(config['exclude']) as f:excluded={json.loads(l)['id'] for l in f}
    for cap in (16384,8192,4096,32768):
        for meta in sorted((Path(config['sft_root'])/f'stage-{cap}/shards').glob('part-*.segments.jsonl')):
            payload=meta.with_name(meta.name.replace('.segments.jsonl','.uint16'))
            if not payload.exists():continue
            sources[str(meta)]=digest(meta)
            data=np.memmap(payload,dtype='<u2',mode='r').reshape(-1,cap)
            with meta.open() as f:
                for index,line in enumerate(f):
                    descriptor=json.loads(line)
                    for seg in descriptor['segments']:
                        doc=seg['document'];lang=doc['lang'];mode=doc['mode'];source=doc['source']
                        if lang not in LANGS or mode not in MODES or source not in SOURCES:continue
                        if doc['id'] in excluded or not seg.get('document_end') or seg.get('document_offset',0):continue
                        key=(lang,mode,SOURCES[source]);identity=(doc['id'],mode)
                        if counts[key]>=config.get('per_cell',250) or identity in seen:continue
                        n=seg['end']-seg['start'];spans=seg['loss_spans']
                        if not config.get('min_tokens',2048)<=n<=config['context']+1 or not spans:continue
                        if any(not 0<lo<hi<=n for lo,hi in spans):raise ValueError('invalid source assistant span')
                        if any(spans[i][0]<spans[i-1][1] for i in range(1,len(spans))):raise ValueError('overlapping source assistant spans')
                        ids=data[index,seg['start']:seg['end']].tolist()
                        if ids[0]!=0 or ids[-1]!=1:raise ValueError('invalid whole-conversation boundary')
                        try:audit(ids)
                        except (ValueError,KeyError,TypeError,IndexError) as error:
                            rejected[str(error)[:80]]+=1;continue
                        rows.append(dict(file=str(payload),cap=cap,row=index,start=seg['start'],end=seg['end'],
                                         loss_spans=spans,id=doc['id'],lang=lang,mode=mode,source=source,category=SOURCES[source],
                                         target_tokens=sum(hi-lo for lo,hi in spans),payload_bytes=payload.stat().st_size))
                        counts[key]+=1;seen.add(identity)
            del data
    missing=[(lang,mode) for lang in LANGS for mode in MODES if not any(r['lang']==lang and r['mode']==mode for r in rows)]
    if missing:raise ValueError('missing language/thinking cells: '+str(missing))
    p=Path(config['index']);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('w') as f:
        for r in rows:f.write(json.dumps(r,separators=(',',':'))+'\n')
    receipt={'rows':len(rows),'counts':{'/'.join(k):v for k,v in counts.items()},'index_sha256':digest(p),
             'source_metadata':sources,'source':'existing accepted packed SFT; whole conversations, no rewritten reasoning',
             'target_tokens':sum(r['target_tokens'] for r in rows),'input_tokens':sum(r['end']-r['start'] for r in rows),
             'modes':MODES,'languages':LANGS,'context':config['context'],'rejected':dict(rejected)}
    p.with_suffix('.receipt.json').write_text(json.dumps(receipt,indent=2))
    print(json.dumps({k:v for k,v in receipt.items() if k!='source_metadata'}),flush=True)


def train(config):
    from specialist_rl.recovery_entry import constrain_crash_artifacts
    constrain_crash_artifacts()
    import numpy as np
    import torch
    from spark_cpt import rl_train as base
    from spark_cpt.rl_loss import token_logprobs
    from spark_cpt.train import build_model,build_optimizer,save as atomic_save
    from specialist_rl.checkpoint_io import checkpoint_lock,protected_save
    from agent_rl.packing import pack
    out=Path(config['output']);out.mkdir(parents=True,exist_ok=True)
    receipt=json.loads(Path(config['index']).with_suffix('.receipt.json').read_text())
    if digest(config['index'])!=receipt['index_sha256']:raise ValueError('hard trajectory index changed')
    for path,expected in receipt['source_metadata'].items():
        if digest(path)!=expected:raise ValueError('source metadata changed')
    for key in ('LOCK','RESERVE_BYTES','BUFFER_BYTES'):os.environ['CI1_CHECKPOINT_'+key]=str(config['checkpoint_'+key.lower()])
    with checkpoint_lock(config['checkpoint_lock']):
        for p in out.glob('ckpt-*.tmp'):p.unlink()
    last=[time.time()]
    def watchdog():
        while True:
            time.sleep(15)
            if time.time()-last[0]>1200 or time.time()>config['hard_deadline']:os._exit(70)
    threading.Thread(target=watchdog,daemon=True).start()
    policy=hashlib.sha256(json.dumps(dict(config,index_sha256=receipt['index_sha256'],
                         trainer_sha256=digest(__file__)),sort_keys=True).encode()).hexdigest()
    a=SimpleNamespace(init=config['init'],portable=False,precision='bf16',activation_checkpointing=False,
                      output=str(out),pack_length=config['context'],microbatch=1,grad_clip=1.,seed='hard-agent-sft',kl=0.)
    torch.cuda.set_device(0);torch.manual_seed(314159);device=torch.device('cuda')
    model,recipe=build_model(a,a.pack_length+8)
    optimizer=build_optimizer(model,SimpleNamespace(train_rows_from=0,peak_lr=config.get('lr',1e-6),weight_decay=0.))
    checkpoints=sorted(out.glob('ckpt-*.pt'));previous=None
    if checkpoints:previous=torch.load(checkpoints[-1],map_location='cpu',mmap=True,weights_only=False)
    resume=previous is not None and previous.get('hard_sft_contract')==policy
    if resume:
        model.load_state_dict(previous['model'],strict=True);base.restore_optimizer(optimizer,previous['optimizer']);state=previous['state']
    else:
        parent_step=previous.get('state',{}).get('step',0) if previous else 0
        loaded=torch.load(config['weights'],map_location='cpu',mmap=True,weights_only=False)
        model.load_state_dict(loaded['model'],strict=True)
        state={'step':max(parent_step,loaded.get('state',{}).get('step',0)),'hard_sft_step':0,'counts':{},
               'parent_checkpoint':str(checkpoints[-1]) if checkpoints else None,'parent_weights':config['weights'],
               'parent_counts':previous.get('state',{}).get('counts',{}) if previous else {}}
        del loaded
    del previous
    from tokenizers import Tokenizer
    run=base.Run(a,model,None,Tokenizer.from_file(config['tokenizer']),optimizer,base.Dist(),device)
    cells=defaultdict(list)
    with open(config['index']) as f:
        for line in f:
            r=json.loads(line);cells[r['lang'],r['mode'],r['category']].append(r)
    keys=sorted(cells);p={k:1/len(keys) for k in keys}
    for _ in range(100):
        for axis,target in enumerate((LANGS,MODES,CATEGORIES)):
            for value,wanted in target.items():
                total=sum(p[k] for k in keys if k[axis]==value)
                if not total:raise ValueError('empty sampling marginal')
                for k in keys:
                    if k[axis]==value:p[k]*=wanted/total
    weights=[p[k]/(sum(r['target_tokens'] for r in cells[k])/len(cells[k])) for k in keys]
    @lru_cache(maxsize=16)
    def payload(path,cap,size):
        if Path(path).stat().st_size!=size:raise ValueError('source payload size changed')
        return np.memmap(path,dtype='<u2',mode='r').reshape(-1,cap)
    def materialize(r):
        ids=payload(r['file'],r['cap'],r['payload_bytes'])[r['row'],r['start']:r['end']].tolist()
        if ids[0]!=0 or ids[-1]!=1:raise ValueError('source conversation boundaries changed')
        return {'ids':ids,'loss_spans':r['loss_spans']}
    def log(row):
        row={'time':time.time(),'phase':'hard_agent_sft','policy_hash':policy,**row}
        with (out/'hard-sft-events.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        print(json.dumps(row),flush=True);last[0]=time.time()
    stop=[];signal.signal(signal.SIGTERM,lambda *_:stop.append(True))
    def save():
        path=out/f'ckpt-{state["step"]:06d}.pt'
        protected_save(atomic_save,path,{'model':model.state_dict(),'optimizer':base.compact_optimizer(optimizer.state_dict()),
                       'state':state,'phase':'hard_agent_sft','hard_sft_contract':policy,'recipe':recipe})
        log({'event':'checkpoint','step':state['step'],'file':path.name})
    log({'event':'start','resume':resume,'rows':receipt['rows'],'modes':MODES,'context':config['context'],
         'source_weights':config['weights'],'deadline':config['deadline'],'counts':state['counts']})
    last_save=time.time()
    while time.time()<config['deadline'] and not stop:
        begin=time.time();rng=random.Random(f'{policy}/{state["hard_sft_step"]}');records=[];used=0;mode_counts=Counter()
        while used<config.get('input_tokens_per_update',16384):
            key=rng.choices(keys,weights,k=1)[0];r=rng.choice(cells[key]);records.append(materialize(r));used+=r['end']-r['start']-1;mode_counts[r['mode']]+=r['target_tokens']
        packed=pack(records,a.pack_length);tokens=sum(int(r['mask'].sum()) for r in packed)
        optimizer.zero_grad(set_to_none=True)
        for group in optimizer.param_groups:group['lr']=group['base_lr']*min(1.,(state['hard_sft_step']+1)/10)
        ce=0.
        for row in packed:
            batch=[row];hidden=run._forward_hidden(batch);mask=run._tensor(batch,'mask');targets=run._tensor(batch,'targets').clamp_min(0)
            loss=-token_logprobs(hidden,model.tok_embeddings.weight,targets,mask,chunk=512).sum()/max(tokens,1)
            loss.backward();ce+=float(loss.detach());del loss,hidden
        norm=torch.nn.utils.clip_grad_norm_(run.trained,1.,foreach=True)
        if not torch.isfinite(norm):raise RuntimeError('nonfinite hard-agent gradient')
        model.clear_fp8_weight_cache();optimizer.step();model.clear_fp8_weight_cache()
        state['step']+=1;state['hard_sft_step']+=1;c=state['counts']
        c['presentations']=c.get('presentations',0)+len(records);c['target_tokens']=c.get('target_tokens',0)+tokens
        for mode,n in mode_counts.items():c[mode+'_target_tokens']=c.get(mode+'_target_tokens',0)+n
        log({'event':'update','step':state['step'],'hard_sft_step':state['hard_sft_step'],'seconds':time.time()-begin,
             'ce':ce,'grad_norm':float(norm),'target_tokens':tokens,'mode_target_tokens':dict(mode_counts),'counts':c,
             'peak_memory_GiB':torch.cuda.max_memory_allocated()/2**30})
        if state['hard_sft_step']==1 or time.time()-last_save>=600:save();last_save=time.time()
    save()
    protected_save(atomic_save,out/'model-sft.pt',{'model':model.state_dict(),'state':state,'hard_sft_contract':policy})
    log({'event':'stopped','reason':'signal' if stop else 'time_budget','counts':state['counts']})
    return 0


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--prepare',action='store_true');a=p.parse_args()
    config=json.loads(Path(a.config).read_text())
    return prepare(config) if a.prepare else train(config)


if __name__=='__main__':raise SystemExit(main())
