"""Single-MI300X full-conversation SFT and complete-episode RL phases."""
from __future__ import annotations
import argparse
from collections import Counter,defaultdict
import contextlib
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import signal
import time
from types import SimpleNamespace


def load_rows(path):
    with Path(path).open() as f:return [json.loads(line) for line in f if line.strip()]


def masked_signature(path):
    """Gold targets and sampling/split identity, independent of tool observations."""
    from agent_rl.prepare import canonical
    h=hashlib.sha256()
    for r in load_rows(path):
        value=[r[k] for k in ('id','lang','family','source','category','verified','mode')]
        value.append([r['ids'][lo:hi] for lo,hi in r['loss_spans']])
        h.update(canonical(value).encode());h.update(b'\n')
    return h.hexdigest()


def cleanup_orphans(output,lock_path):
    """Only this trainer's incomplete atomic-save files, with no writer active."""
    from specialist_rl.checkpoint_io import checkpoint_lock
    output=Path(output);removed=[]
    with checkpoint_lock(lock_path):
        paths=list(output.glob('ckpt-[0-9][0-9][0-9][0-9][0-9][0-9].tmp'))
        paths += [output/name for name in ('model-sft.tmp','model-best.tmp')]
        for p in paths:
            if p.is_symlink():raise RuntimeError('unexpected checkpoint temporary symlink')
            if not p.exists():continue
            removed.append({'file':p.name,'bytes':p.stat().st_size});p.unlink()
        if removed:
            with (output/'orphan-cleanup.jsonl').open('a') as f:f.write(json.dumps({'time':time.time(),'removed':removed})+'\n')
    return removed


def adopt_resume(state,config,policy_hash):
    """Explicit, archived scheduling fork; data, model and deadlines stay fixed."""
    if state['policy_hash']==policy_hash:return state
    from agent_rl.prepare import sha,canonical
    parent_path=config.get('resume_parent_config')
    if not parent_path or sha(parent_path)!=config.get('resume_parent_config_sha256'):
        raise ValueError('resume parent manifest missing or changed')
    parent=json.loads(Path(parent_path).read_text())
    parent_hash=hashlib.sha256(canonical(parent).encode()).hexdigest()
    if parent_hash!=state['policy_hash'] or parent_hash!=config.get('resume_parent_policy_hash'):
        raise ValueError('resume parent policy mismatch')
    allowed={'source_hashes','source_commit','sft_eval_every','rl_eval_every','checkpoint_every',
             'checkpoint_min_seconds','checkpoint_max_seconds','sft_max_steps','resume_parent_config',
             'resume_parent_config_sha256','resume_parent_policy_hash','resume_change'}
    correction=config.get('resume_environment_correction')
    if correction:
        if correction!='refund_eligibility_observation_v1':raise ValueError('unknown environment correction')
        allowed|={'data','resume_environment_correction'}
        old_data=Path(parent['data']);new_data=Path(config['data'])
        for name in ('rl-train.jsonl','rl-monitor.jsonl','rl-final.jsonl'):
            if sha(old_data/name)!=sha(new_data/name):raise ValueError('eligibility correction changed task worlds')
        for name in ('sft-train.jsonl','sft-monitor.jsonl'):
            if masked_signature(old_data/name)!=masked_signature(new_data/name):
                raise ValueError('eligibility correction changed assistant golds or splits')
    if any(parent.get(k)!=config.get(k) for k in (set(parent)|set(config))-allowed):
        raise ValueError('scheduling fork changed an immutable campaign field')
    for path in set(parent['source_hashes'])|set(config['source_hashes']):
        if parent['source_hashes'].get(path)==config['source_hashes'].get(path):continue
        if not (path.endswith('/agent_rl/train.py') or '/agent_rl/tests/' in path
                or correction and path.endswith('/agent_rl/environment.py')):
            raise ValueError('scheduling fork changed model/environment source')
    new=copy.deepcopy(state)
    new.setdefault('phase_forks',[]).append({'parent_policy_hash':parent_hash,'policy_hash':policy_hash,
                'at_step':state['step'],'reason':config['resume_change']})
    new['policy_hash']=policy_hash
    if correction:
        new.setdefault('prior_environment_evaluations',[]).append({'policy_hash':parent_hash,'best':copy.deepcopy(state.get('best',{}))})
        new['needs_rebaseline']=True
    return new


def report_episodes(results):
    cells=defaultdict(list)
    for r in results:cells[r['lang']].append(r)
    def aggregate(rows):
        n=len(rows)
        return dict(n=n,success=sum(r['success'] for r in rows)/max(n,1),
                    critical_episodes=sum(bool(r['violations']) for r in rows),
                    attempted_violations=sum(r['attempted_violations'] for r in rows),
                    truncated=sum(r['truncated'] for r in rows)/max(n,1),
                    mean_tokens=sum(r['tokens'] for r in rows)/max(n,1),
                    mean_actions=sum(r['actions'] for r in rows)/max(n,1))
    return dict(aggregate(results),languages={lang:aggregate(rows) for lang,rows in sorted(cells.items())})


class Mixture:
    """Expected assistant-token shares, correcting for each cell's mean length."""
    def __init__(self,rows):
        self.cells=defaultdict(list)
        lang_weights={'en':.40,'hi':.12,'bn':.08,'ta':.08,'te':.08,'kn':.08,'mr':.08,'gu':.08}
        category_weights={'verified':.30,'customer':.30,'tools':.25,'grounded':.15}
        for r in rows:self.cells[r['lang'],r['category']].append(r)
        expected={(l,c) for l in lang_weights for c in category_weights}
        if set(self.cells)!=expected:raise ValueError(f'incomplete bilingual SFT cells: {sorted(expected-set(self.cells))}')
        self.keys=sorted(self.cells)
        self.weights=[lang_weights[l]*category_weights[c] / (
            sum(sum(hi-lo for lo,hi in r['loss_spans']) for r in self.cells[l,c])/len(self.cells[l,c]))
            for l,c in self.keys]

    def draw(self,seed,budget):
        rng=random.Random(str(seed));out=[];used=0
        while used<budget:
            key=rng.choices(self.keys,self.weights,k=1)[0]
            row=rng.choice(self.cells[key]);out.append(row);used+=len(row['ids'])-1
        return out


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True)
    p.add_argument('--phase',required=True,choices=('acceptance','sft','rl','final'))
    p.add_argument('--steps',type=int);a=p.parse_args()
    config=json.loads(Path(a.config).read_text())
    from agent_rl.prepare import sha,canonical
    from specialist_rl.readiness import write_json_atomic
    output=Path(config['output']);output.mkdir(parents=True,exist_ok=True)
    data=Path(config['data']);receipt=json.loads((data/'preparation.json').read_text())
    # Acceptance happens before the first GPU import/allocation in this process.
    for name,wanted in receipt['files'].items():
        if sha(data/name)!=wanted:raise ValueError('data hash mismatch: '+name)
    for path,wanted in config.get('source_hashes',{}).items():
        if sha(path)!=wanted:raise ValueError('source hash mismatch: '+path)
    if sha(config['tokenizer'])!=receipt['tokenizer_sha256'] or sha(config['template'])!=receipt['template_sha256']:
        raise ValueError('tokenizer/template mismatch')
    policy_hash=hashlib.sha256(canonical(config).encode()).hexdigest()
    def log(row):
        row={'time':time.time(),'phase':a.phase,**row}
        with (output/'events.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        print(json.dumps(row),flush=True)
    os.environ['CI1_CHECKPOINT_LOCK']=config['checkpoint_lock']
    os.environ['CI1_CHECKPOINT_RESERVE_BYTES']=str(config['reserve_bytes'])
    os.environ['CI1_CHECKPOINT_BUFFER_BYTES']=str(config['buffer_bytes'])
    cleanup_orphans(output,config['checkpoint_lock'])
    from specialist_rl.recovery_entry import constrain_crash_artifacts
    constrain_crash_artifacts()
    import numpy as np
    import torch
    from spark_cpt import rl_train as base
    from spark_cpt.rl_loss import token_logprobs,grpo_token_loss
    from spark_cpt.train import build_model,build_optimizer,save as atomic_save
    from spark_cpt.rollout import Sampler
    from specialist_rl.checkpoint_io import protected_save
    from agent_rl.packing import pack
    from agent_rl.protocol import Template
    from agent_rl.episodes import episodes
    if int(os.environ.get('WORLD_SIZE','1'))!=1:raise ValueError('one GPU per agent campaign is required')
    if not torch.cuda.is_available():raise RuntimeError('native GPU phase requires CUDA/ROCm')
    torch.cuda.set_device(0);device=torch.device('cuda')
    torch.manual_seed(271828)
    args=SimpleNamespace(init=config['init'],portable=False,precision='bf16',activation_checkpointing=False,
                         output=str(output),pack_length=config['context'],microbatch=1,grad_clip=1.,
                         clip_low=.2,clip_high=.28,tis_cap=2.,kl=.01,seed='agent-world-v1')
    model,recipe=build_model(args,args.pack_length+8)
    latest=sorted(output.glob('ckpt-*.pt'))
    checkpoint=torch.load(latest[-1],map_location='cpu',mmap=True,weights_only=False) if latest else None
    state={'step':0,'counts':{},'phase_steps':{},'best':{},'policy_hash':policy_hash,'sft_baseline_ce':None,
           'strikes':0,'restores':0,'lr_scale':1.}
    if checkpoint:
        state=adopt_resume(checkpoint['state'],config,policy_hash)
    same_phase=checkpoint is not None and checkpoint['phase']==a.phase
    resume=same_phase or (checkpoint is not None and checkpoint['phase']=='acceptance' and a.phase=='sft')
    if resume:weights=checkpoint['model'];source=str(latest[-1])
    elif a.phase in ('rl','final'):
        source=str(output/('model-sft.pt' if a.phase=='rl' else 'model-best.pt'))
        weights=torch.load(source,map_location='cpu',mmap=True,weights_only=False)['model']
    else:
        source=config['weights'];weights=torch.load(source,map_location='cpu',mmap=True,weights_only=False)['model']
    model.load_state_dict(weights,strict=True);del weights
    optimizer=build_optimizer(model,SimpleNamespace(train_rows_from=0,peak_lr=1e-6 if a.phase!='rl' else 5e-7,weight_decay=0.))
    if resume:base.restore_optimizer(optimizer,checkpoint['optimizer'])
    del checkpoint
    sample_model,_=build_model(args,args.pack_length+8,path=args.init)
    sampler=Sampler(sample_model,eos_ids=(1,),pad_id=2,fast=True,graphs=True,kernels=False)
    reference=None
    if a.phase=='rl':
        reference,_=build_model(args,args.pack_length+8,path=args.init)
        frozen=torch.load(output/'model-sft.pt',map_location='cpu',mmap=True,weights_only=False)['model']
        reference.load_state_dict(frozen,strict=True);del frozen
    run=base.Run(args,model,sampler,Template(config['template'],config['tokenizer']).tok,optimizer,base.Dist(),device,kl_reference=reference)
    acceptance_probe=run.trained[0].detach().reshape(-1)[:1024].cpu().clone() if a.phase=='acceptance' else None
    template=Template(config['template'],config['tokenizer'])
    rows=load_rows(data/'sft-train.jsonl');mixture=Mixture(rows)
    replay=[r for r in rows if r['verified']]
    monitor=load_rows(data/'sft-monitor.jsonl')
    tasks=load_rows(data/'rl-train.jsonl')
    held=load_rows(data/('rl-final.jsonl' if a.phase=='final' else 'rl-monitor.jsonl'))
    phase_deadline=config['hard_deadline']-600 if a.phase=='final' else config[a.phase+'_deadline'] if a.phase in ('sft','rl') else time.time()+1200
    stopping=[];signal.signal(signal.SIGTERM,lambda *_:stopping.append(True))
    def save_checkpoint():
        payload={'model':model.state_dict(),'optimizer':base.compact_optimizer(optimizer.state_dict()),
                 'state':state,'phase':a.phase,'recipe':recipe,'rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state()}
        path=output/f'ckpt-{state["step"]:06d}.pt'
        protected_save(atomic_save,path,payload)
        log({'event':'checkpoint','file':path.name,'step':state['step']})
    def save_model(name,evaluation):
        protected_save(atomic_save,output/name,{'model':model.state_dict(),'state':state,'evaluation':evaluation})
    if resume:
        restored=torch.load(latest[-1],map_location='cpu',mmap=True,weights_only=False)
        torch.set_rng_state(restored['rng']);torch.cuda.set_rng_state(restored['cuda_rng']);del restored
    def ce_update(records,weight=1.,backward=True):
        packed=pack(records,args.pack_length);ntokens=sum(r['mask'].sum() for r in packed);total=0.
        for row in packed:
            batch=[row];hidden=run._forward_hidden(batch)
            mask=run._tensor(batch,'mask');target=run._tensor(batch,'targets').clamp_min(0)
            logp=token_logprobs(hidden,model.tok_embeddings.weight,target,mask,chunk=512)
            loss=-logp.sum()/max(ntokens,1)
            if backward:(weight*loss).backward()
            total+=float(loss.detach());del hidden,loss
        return total,int(ntokens)
    def ce_monitor():
        chosen=[]
        for lang in ('en','hi','bn','ta','te','kn','mr','gu'):
            for category in ('customer','tools','grounded'):
                native=[r for r in monitor if r['lang']==lang and r['category']==category]
                chosen+=sorted(native,key=lambda r:hashlib.sha256(r['id'].encode()).hexdigest())[:1]
        with torch.no_grad():value,n=ce_update(chosen,backward=False)
        return value
    def evaluate(limit=32,final=False):
        sampler.load_from(model)
        chosen=[]
        per_lang=limit//8
        for lang in ('en','hi','bn','ta','te','kn','mr','gu'):
            native=[s for s in held if s['lang']==lang]
            # Round-robin kind ordering preserves all scenario kinds before
            # adding more worlds; every language gets the same task families.
            native=sorted(native,key=lambda s:(int(s['family'].rsplit('/',1)[-1])//12,int(s['family'].rsplit('/',1)[-1])%12))
            chosen+=native[:per_lang]
        results=[]
        for lo in range(0,len(chosen),16):
            if time.time()>=phase_deadline or stopping:break
            results+=episodes(chosen[lo:lo+16],sampler,template,seed=f'eval/{state["step"]}/{lo}',temperature=0.,
                              context=args.pack_length,deadline=phase_deadline,
                              heartbeat=lambda turn,tokens:log({'event':'eval_heartbeat','batch':lo,'turn':turn,'tokens':tokens}))
        result=report_episodes(results)
        result['violation_reasons']=dict(Counter(v for r in results for v in r['violations']))
        with (output/'evaluations.jsonl').open('a') as f:
            for r in results:f.write(json.dumps({'step':state['step'],'phase':a.phase,
                        'policy_hash':policy_hash,**{k:v for k,v in r.items() if k!='decisions'}},ensure_ascii=False)+'\n')
        result['legacy_ce']=ce_monitor() if not final else None
        if state['sft_baseline_ce'] is None and result['legacy_ce'] is not None:state['sft_baseline_ce']=result['legacy_ce']
        log({'event':'evaluation','step':state['step'],'report':result})
        return result
    log({'event':'start','step':state['step'],'source':source,'resume':resume,'policy_hash':policy_hash,'deadline':phase_deadline})
    if a.phase=='final':
        result=evaluate(config.get('final_episodes',192),final=True)
        write_json_atomic(output/'final-evaluation.json',{'policy_hash':policy_hash,'report':result,'counts':state['counts']})
        return 0
    rebaseline=state.pop('needs_rebaseline',False)
    initial=evaluate(8 if a.phase=='acceptance' else 96) if not same_phase or rebaseline else None
    if initial is not None:
        state['strikes']=0;state['restores']=0;state['lr_scale']=1.
        state['best'][a.phase]={'step':state['step'],'report':initial}
        save_model('model-sft.pt' if a.phase!='rl' else 'model-best.pt',initial)
    started=time.time();last_checkpoint=started;phase_step=state['phase_steps'].get(a.phase,0)
    max_steps=a.steps if a.steps is not None else config.get('sft_max_steps',2400) if a.phase=='sft' else 100000
    for _ in range(max_steps):
        if time.time()>=phase_deadline or stopping:break
        begin=time.time();seed=f'{a.phase}/{state["step"]}'
        stats={};records=[];rl_rows=[]
        if a.phase=='rl':
            sampler.load_from(model)
            rng=random.Random(seed)
            # Warm up on reachable atomic tasks, then expand the horizon.
            kinds={'refund','policy_qa','plan_lookup','expired','unsupported'} if phase_step<50 else None
            candidates=[s for s in tasks if kinds is None or s['kind'] in kinds]
            chosen=[]
            langs=('en','hi','bn','ta','te','kn','mr','gu')
            for i in range(config.get('rl_prompts',4)):
                lang='en' if i==0 else langs[(phase_step*3+i-1)%8]
                chosen.append(rng.choice([s for s in candidates if s['lang']==lang]))
            group=config.get('group',4)
            generated=episodes([s for s in chosen for _ in range(group)],sampler,template,seed=seed,
                               context=args.pack_length,deadline=phase_deadline,
                               heartbeat=lambda turn,tokens:log({'event':'rollout_heartbeat','step':state['step'],'turn':turn,'tokens':tokens}))
            for i in range(len(chosen)):
                group_rows=generated[i*group:(i+1)*group];rewards=[r['reward'] for r in group_rows]
                if max(rewards)>min(rewards):
                    for r in group_rows:
                        for d in r['decisions']:records.append(dict(d,advantage=r['reward']-sum(rewards)/group))
            rl_rows=pack(records,args.pack_length)
            if rl_rows:run.old_logprobs(rl_rows)
            stats=report_episodes(generated)
            stats['rl_decisions']=len(records);stats['mixed_outcome_groups']=sum(
                any(r['success'] for r in generated[i*group:(i+1)*group]) and not all(r['success'] for r in generated[i*group:(i+1)*group]) for i in range(len(chosen)))
            perfect=stats['success']==1 and not stats['critical_episodes'] and not stats['mixed_outcome_groups']
            state['solved_streak']=state.get('solved_streak',0)+1 if perfect else 0
            for key,value in {'episodes':len(generated),'successful_episodes':sum(r['success'] for r in generated),
                              'sampled_assistant_tokens':sum(r['tokens'] for r in generated),'rl_decisions':len(records)}.items():
                state['counts'][key]=state['counts'].get(key,0)+value
            with (output/'trajectories.jsonl').open('a') as f:
                for r in generated:f.write(json.dumps({k:v for k,v in r.items() if k!='decisions'},ensure_ascii=False)+'\n')
        optimizer.zero_grad(set_to_none=True)
        warm=min(1.,(phase_step+1)/10)*state.get('lr_scale',1.)
        for group_params in optimizer.param_groups:group_params['lr']=group_params['base_lr']*warm
        rl_tokens=sum(int(r['mask'].sum()) for r in rl_rows);kl_total=0.
        for row in rl_rows:
            batch=[row];hidden=run._forward_hidden(batch);mask=run._tensor(batch,'mask')
            old=run._tensor(batch,'old_logp',torch.float32)
            correction=(old-run._tensor(batch,'sampler_logp',torch.float32)).exp().clamp(max=args.tis_cap)
            advantage=run._tensor(batch,'advantage',torch.float32)*correction
            loss,metrics=grpo_token_loss(hidden,model.tok_embeddings.weight,run._tensor(batch,'targets').clamp_min(0),mask,old,advantage,
                  normalizer=max(rl_tokens,1),ref_logp=run._tensor(batch,'ref_logp',torch.float32),kl_coef=args.kl,chunk=512)
            loss.backward();kl_total+=float(metrics['kl'])*int(row['mask'].sum());del loss,hidden
        if a.phase=='rl':
            rng=random.Random(seed+'/replay');supervised=[rng.choice(replay) for _ in range(2)]
        else:supervised=mixture.draw(seed,config.get('sft_input_tokens',16384))
        ce,ce_tokens=ce_update(supervised,weight=.1 if a.phase=='rl' else 1.)
        norm=torch.nn.utils.clip_grad_norm_(run.trained,1.,foreach=True)
        if not torch.isfinite(norm):raise RuntimeError('nonfinite agent gradient')
        model.clear_fp8_weight_cache();optimizer.step();model.clear_fp8_weight_cache()
        state['step']+=1;phase_step+=1;state['phase_steps'][a.phase]=phase_step
        state['counts']['sft_examples']=state['counts'].get('sft_examples',0)+len(supervised)
        state['counts']['supervised_tokens']=state['counts'].get('supervised_tokens',0)+ce_tokens
        state['counts']['rl_tokens']=state['counts'].get('rl_tokens',0)+rl_tokens
        log({'event':'update','step':state['step'],'phase_step':phase_step,'seconds':time.time()-begin,
             'ce':ce,'ce_tokens':ce_tokens,'rl_tokens':rl_tokens,'kl':kl_total/max(rl_tokens,1),
             'grad_norm':float(norm),'metrics':stats,'counts':state['counts'],
             'peak_memory_GiB':torch.cuda.max_memory_allocated()/2**30})
        eval_every=config.get(a.phase+'_eval_every',config.get('eval_every',100))
        if phase_step==100 or phase_step%eval_every==0:
            evaluation=evaluate(96)
            best=state['best'][a.phase]['report']
            healthy=evaluation['legacy_ce']<=state['sft_baseline_ce']*1.15 and evaluation['critical_episodes']<=best['critical_episodes']
            healthy &= all(r['success']>=best['languages'][lang]['success']-.25 for lang,r in evaluation['languages'].items())
            better=evaluation['success']>best['success'] or (evaluation['success']==best['success'] and evaluation['legacy_ce']<best['legacy_ce'])
            if healthy and better:
                state['best'][a.phase]={'step':state['step'],'report':evaluation}
                save_model('model-sft.pt' if a.phase!='rl' else 'model-best.pt',evaluation)
            state['strikes']=0 if healthy else state.get('strikes',0)+1
            if state['strikes']>=2:
                best_path=output/('model-sft.pt' if a.phase!='rl' else 'model-best.pt')
                selected=torch.load(best_path,map_location='cpu',mmap=True,weights_only=False)
                model.load_state_dict(selected['model'],strict=True);del selected
                optimizer.state.clear();state['lr_scale']*=.5
                state['strikes']=0;state['restores']=state.get('restores',0)+1
                log({'event':'restore','step':state['step'],'lr_scale':state['lr_scale'],'restores':state['restores']})
                if state['restores']>=3:break
            if a.phase=='sft' and phase_step>=500 and evaluation['success']>=.9 and not evaluation['critical_episodes'] and all(
                    r['success']>=.75 for r in evaluation['languages'].values()) and healthy:
                log({'event':'sft_qualification_converged','step':state['step']});break
            if a.phase=='rl' and phase_step>=100 and state.get('solved_streak',0)>=20 and evaluation['success']>=.95 and not evaluation['critical_episodes'] and healthy:
                log({'event':'initial_environment_converged','step':state['step'],'solved_sampled_group_streak':state['solved_streak']});break
        since_checkpoint=time.time()-last_checkpoint
        if ((phase_step%config.get('checkpoint_every',20)==0 and since_checkpoint>=config.get('checkpoint_min_seconds',0))
                or since_checkpoint>=config.get('checkpoint_max_seconds',600)):
            save_checkpoint();last_checkpoint=time.time()
        if a.steps is not None and phase_step>=a.steps:break
    save_checkpoint()
    if stopping:
        log({'event':'phase_interrupted','step':state['step'],'counts':state['counts']})
        return 130
    if a.phase=='acceptance':
        saved=torch.load(sorted(output.glob('ckpt-*.pt'))[-1],map_location='cpu',mmap=True,weights_only=False)
        if len(saved['optimizer']['state'])!=len(optimizer.state):raise RuntimeError('optimizer checkpoint incomplete')
        if not all(torch.equal(v.cpu(),saved['model'][k]) for k,v in model.state_dict().items()):raise RuntimeError('checkpoint weights differ')
        delta=float((run.trained[0].detach().reshape(-1)[:1024].cpu()-acceptance_probe).abs().max())
        if not delta>0:raise RuntimeError('acceptance optimizer did not change the weight probe')
        write_json_atomic(output/'acceptance.json',{'passed':bool(resume and phase_step>=3),'resumed':resume,
                          'step':state['step'],'optimizer_states':len(optimizer.state),'weight_probe_delta':delta,'policy_hash':policy_hash})
    write_json_atomic(output/(a.phase+'-complete.json'),{'step':state['step'],'counts':state['counts'],'best':state['best'].get(a.phase),'policy_hash':policy_hash})
    log({'event':'phase_complete','step':state['step'],'counts':state['counts']})
    return 0


if __name__=='__main__':raise SystemExit(main())
