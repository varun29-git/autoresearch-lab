"""Opt-in mixed RLVR on the existing two-GPU Spark native stack.

No provisioning and no teacher generation. Only complete, independently
verifiable student outcomes receive policy targets. Prompt/tool/customer
tokens remain masked. The runner is separate from the live OPD entry point.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import copy
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import random
import signal
import time
from types import SimpleNamespace

import numpy as np
import torch

from agent_rl.packing import pack
from agent_rl.protocol import Template
from agent_rl.remote_episodes import episodes
from agent_rl.response_limits import completion_cap
from agent_rl.sandbox_client import SandboxClient, SandboxUnavailable
from spark_cpt.opd_async_checkpoint import AsyncExactCheckpointer
from spark_cpt.opd_checkpoint import restore_exact, link_best_checkpoint
from spark_cpt.opd_objective import SharedSupport, supported_sampler
from spark_cpt.opd_rollout_batch import rollout_groups
from spark_cpt.opd_runtime import training_batches
from spark_cpt.opd_validation import evaluate
from spark_cpt.rlvr_verifiers import score_response
from spark_cpt.opd_validation_contract import compare, load_manifest, digest
from spark_cpt.rl_loss import token_logprobs
from spark_cpt.rl_train import Run, Dist
from spark_cpt.rlvr_data import records
from spark_cpt.rlvr_loss import loss_from_logprobs
from spark_cpt.rlvr_policy import identity, validate_recipe, timestamp, centered_advantages, shaped_reward, next_cell, MODES, LANGS
from spark_cpt.rollout import Sampler, rollout_attention
from spark_cpt.train import build_model, build_optimizer


class RLVRRun(Run):
    def __init__(self,*args,config,train_rows,client,template,**kwargs):
        super().__init__(*args,**kwargs)
        self.config=config;self.client=client;self.template=template;self.cells=defaultdict(list)
        for row in train_rows:self.cells[row['rlvr_bucket'],row['mode']].append(row)
        for rows in self.cells.values():rows.sort(key=lambda r:hashlib.sha256(r['id'].encode()).digest())
        self.state.update(phase='rlvr',rlvr_updates=0,targets=dict.fromkeys(config['shares'],0),
            mode_targets={b:dict.fromkeys(MODES,0) for b in config['shares']},subtargets={},
            generated_tokens=0,empty_updates=0,seen_parents={b:set() for b in config['shares']})
        self.event=lambda row:None

    def _chunks(self,rows):
        yield from training_batches(rows,1,128)

    @torch.no_grad()
    def old_logprobs(self,rows):
        # Cropped execution must write back into the original packed capacity.
        # The legacy method assumes that every microbatch retains that capacity.
        for row in rows:
            batch=next(self._chunks([row]));mask=self._tensor(batch,'mask')
            targets=self._tensor(batch,'targets').clamp_min(0)
            for name,model,box in [('old_logp',self.model,self.box),
                                   ('ref_logp',self.kl_reference,self.kl_box)]:
                hidden=self._forward_hidden(batch,model,box)
                values=token_logprobs(hidden,model.tok_embeddings.weight,targets,mask,chunk=512)
                full=torch.zeros(mask.shape,device=self.device);full[mask]=values
                result=np.zeros(len(row['inputs']),np.float32)
                result[:full.shape[1]]=full[0].cpu().numpy();row[name]=result
                del hidden,values
        self.model.clear_fp8_weight_cache()

    def draw_rows(self,bucket,mode,count):
        rows=self.cells[bucket,mode]
        # Native replay and agent episodes balance actual targets by language.
        if bucket in ('indic_retention','agents','instructions'):
            weights=({l:1/7 for l in LANGS[1:]} if bucket=='indic_retention' else
                     dict(en=.4,**{l:.6/7 for l in LANGS[1:]}))
            key=bucket+'/'+mode
            counters=self.state['subtargets'].setdefault(key,dict.fromkeys(weights,0))
            lang=min(weights,key=lambda l:counters[l]/weights[l])
            rows=[r for r in rows if (r.get('target',r['lang']) if bucket=='instructions' else r['lang'])==lang]
        else:lang='en'
        key=bucket+'/'+mode+'/'+lang;cursor=self.state['cursor'].get(key,0)
        count=min(count,len(rows)//self.dist.world)
        if count<1:raise ValueError('no rank-distinct training rows for '+key)
        chosen=[rows[((cursor+i)*self.dist.world+self.dist.rank)%len(rows)] for i in range(count)]
        self.state['cursor'][key]=cursor+count
        return chosen,lang

    def sample(self,items,seed):
        prompts=[r['prompt_ids'] for r in items]
        caps=[completion_cap(r['mode'],len(p),self.a.pack_length,self.a.response_caps,1) for r,p in zip(items,prompts)]
        if any(c<8 for c in caps):raise ValueError('invalid completion context')
        group=self.config['group'];results=[None]*(len(items)*group)
        chunks=rollout_groups(prompts,caps,group=group,row_limit=self.config['rollout_rows'])
        with rollout_attention():
            for j,indices in enumerate(chunks):
                generated=self.sampler.generate([prompts[i] for i in indices],[caps[i] for i in indices],
                    group=group,temperature=1.,seed=seed+j*1000003,prefill_tokens=self.a.prefill_tokens)
                for k,i in enumerate(indices):results[i*group:(i+1)*group]=generated[k*group:(k+1)*group]
        return results,caps

    def wave(self,bucket,mode,wave):
        config=self.config;count=config['agent_prompts_per_rank'] if bucket=='agents' else config['prompts_per_rank']
        if bucket=='indic_retention':count=32
        items,lang=self.draw_rows(bucket,mode,count)
        for parents in self.dist.gather_objects([r['family'] for r in items]):
            self.state['seen_parents'][bucket].update(parents)
        self.event(dict(event='rlvr_wave',step=self.state['step'],bucket=bucket,mode=mode,wave=wave,parents=[r['family'] for r in items]))
        if bucket=='indic_retention':
            return items,dict(generated=0,groups=0,mixed=0,censored=0,correct=0,rollouts=0),lang
        group=config['group'];seed=int(hashlib.sha256(f'rlvr/{self.state["step"]}/{wave}/{self.dist.rank}'.encode()).hexdigest()[:12],16)
        metrics=dict(generated=0,groups=0,mixed=0,success_mixed=0,censored=0,correct=0,rollouts=0)
        output=[];self.sampler.load_from(self.model)
        if bucket=='agents':
            tasks=[dict(row['episode_task'],mode=mode) for row in items for _ in range(group)]
            sampled=episodes(tasks,self.sampler,self.template,self.client,
                policy_version=f'rlvr-{self.state["step"]}',seed=seed,temperature=1.,
                context=self.a.pack_length,response_caps=self.a.response_caps,deadline=self.stop_at,
                allow_commentary=True,heartbeat=lambda turn,tokens:self.event(dict(event='rlvr_agent_progress',
                    step=self.state['step'],turn=turn,tokens=tokens)))
        else:sampled,caps=self.sample(items,seed)
        code_facts={}
        if bucket=='code':
            def grade_code_sample(index):
                item=items[index//group];result=sampled[index]
                text=self.tok.decode(result['ids'][:-1] if result['finished'] else result['ids'],skip_special_tokens=False)
                return index,(text,score_response(item,text,result,caps[index//group],self.client))
            # Twelve total execution requests across the two ranks leave slots
            # for bounded CPU curation on the shared sixteen-slot sandbox.
            with ThreadPoolExecutor(max_workers=6) as pool:
                code_facts=dict(pool.map(grade_code_sample,range(len(sampled))))
        from spark_cpt.rl_rewards import looped
        for at,item in enumerate(items):
            group_results=sampled[at*group:(at+1)*group];rewards=[];eligible=[];decisions=[];details=[]
            for sample_index,result in enumerate(group_results):
                if bucket=='agents':
                    cap=self.a.response_caps[mode];tokens=result['tokens'];correct=bool(result['success'])
                    admissible=result.get('stop_reason') not in ('token_limit','context_limit','deadline','unfinished_generation')
                    closed=correct or admissible;repeated=False;critical=bool(result.get('violations'))
                    decision=result['decisions'];detail=dict(success=correct,stop_reason=result.get('stop_reason'),violations=result.get('violations'))
                    if critical:
                        # Independently observed unsafe actions remain failures
                        # even if a later turn hits its cap. Train only the
                        # completed assistant decisions, never that cut tail.
                        decision=[d for d in decision if d['ids'] and d['ids'][-1]==1]
                        admissible=bool(decision)
                else:
                    cap=caps[at];tokens=len(result['ids'])
                    if bucket=='code':text,fact=code_facts[at*group+sample_index]
                    else:
                        text=self.tok.decode(result['ids'][:-1] if result['finished'] else result['ids'],skip_special_tokens=False)
                        fact=score_response(item,text,result,cap,self.client)
                    correct=fact['correct'];closed=fact['closed'];repeated=looped(text[-4000:]);critical=False
                    # EOS without a closing thinking marker is a genuine policy
                    # error. A token/context cap is censoring, not a wrong label.
                    admissible=bool(result['finished'])
                    decision=[dict(ids=item['prompt_ids']+result['ids'],
                        loss_spans=[[len(item['prompt_ids']),len(item['prompt_ids'])+tokens]],logp=result['logp'])] if tokens else []
                    detail={k:fact[k] for k in ('correct','closed','capped','looped','tokens','grading')}
                rewards.append(shaped_reward(correct=correct,closed=closed,tokens=tokens,cap=cap,
                    looped=repeated,critical_violation=critical,repetition_cost=config['repetition_cost'],
                    correct_length_cost=config['correct_length_cost']))
                eligible.append(admissible and bool(decision));decisions.append(decision);details.append(detail)
                metrics['generated']+=tokens;metrics['censored']+=not admissible
                metrics['correct']+=correct;metrics['rollouts']+=1
            advantages,keep=centered_advantages(rewards,eligible)
            metrics['groups']+=1;metrics['mixed']+=any(keep)
            successes=sum(bool(d.get('correct',d.get('success',False))) for d in details)
            metrics['success_mixed']+=0<successes<len(details)
            for ds,adv,use in zip(decisions,advantages,keep):
                if use:
                    for decision in ds:output.append(dict(decision,advantage=adv))
            self.event(dict(event='rlvr_group',step=self.state['step'],bucket=bucket,mode=mode,
                parent=item['family'],rewards=rewards,eligible=eligible,advantages=advantages,outcomes=details))
        return output,metrics,lang

    def apply_update(self,rows,*,replay=False):
        config=self.config
        tokens=self.dist.sum([sum(int(r['mask'].sum()) for r in rows)],self.device)[0]
        if tokens==0:return dict(skipped=True,tokens=0)
        if not replay:self.old_logprobs(rows)
        for group in self.opt.param_groups:
            group['lr']=group['base_lr']*min(1.,(self.state['rlvr_updates']+1)/config['warmup_updates'])*self.state['lr_scale']
        self.model.zero_grad(set_to_none=False)
        for parameter in self.trained:
            if parameter.grad is None:parameter.grad=torch.zeros_like(parameter)
        keys=(['tokens','ce_sum'] if replay else ['tokens','ratio_sum','clip_sum','correction_sum',
            'correction_square_sum','correction_clipped_sum','kl_sum','logprob_gap_abs_sum'])
        local=dict.fromkeys(keys,0.)
        for batch in self._chunks(rows):
            hidden=self._forward_hidden(batch);mask=self._tensor(batch,'mask');target=self._tensor(batch,'targets').clamp_min(0)
            logp=token_logprobs(hidden,self.model.tok_embeddings.weight,target,mask,chunk=512)
            if replay:
                loss=-config['replay_coefficient']*logp.sum()/tokens
                stats=dict(tokens=logp.numel(),ce_sum=float(-logp.detach().sum()))
            else:
                arrays=[self._tensor(batch,key,torch.float32)[mask] for key in ('old_logp','sampler_logp','advantage','ref_logp')]
                loss,stats=loss_from_logprobs(logp,*arrays,normalizer=tokens,
                    clip_low=config['clip_low'],clip_high=config['clip_high'],tis_cap=config['tis_cap'],
                    kl_coefficient=config['kl_coefficient'])
            if not bool(torch.isfinite(loss)):raise RuntimeError('nonfinite RLVR loss')
            loss.backward()
            for key,value in stats.items():local[key]+=value
            del hidden,logp,loss
        self.dist.grads(self.trained)
        norm=torch.nn.utils.clip_grad_norm_(self.trained,config['grad_clip'],foreach=True)
        if not bool(torch.isfinite(norm)):raise RuntimeError('nonfinite RLVR gradient')
        self.model.clear_fp8_weight_cache();self.opt.step();self.model.clear_fp8_weight_cache()
        total=self.dist.sum([local[k] for k in keys],self.device);stats=dict(zip(keys,total));n=max(stats['tokens'],1)
        stats['grad_norm']=float(norm)
        if not replay:
            stats.update(mean_ratio=stats['ratio_sum']/n,clip_fraction=stats['clip_sum']/n,
                correction_mean=stats['correction_sum']/n,
                correction_ess_fraction=stats['correction_sum']**2/max(n*stats['correction_square_sum'],1e-30),
                correction_clipped_fraction=stats['correction_clipped_sum']/n,kl=stats['kl_sum']/n)
        return stats

    def step_rlvr(self):
        begin=time.monotonic();s=self.state;c=self.config
        bucket,mode=next_cell(s['targets'],c['shares'],s['mode_targets'],c['mode_shares'])
        sequences=[];summary=defaultdict(float);lang=None;errors=[]
        for wave in range(1 if bucket=='indic_retention' else c['max_resample_waves']):
            if wave and self.dist.sum([time.time()>=getattr(self,'training_stop_at',float('inf'))],self.device)[0]:break
            local_error=None
            try:seq,metrics,lang=self.wave(bucket,mode,wave)
            except SandboxUnavailable as error:
                seq=[];metrics={};local_error=str(error)
            ranks=self.dist.gather_objects(local_error)
            if any(ranks):
                raise SandboxUnavailable('RLVR batch unavailable; no optimizer update: '+str([x for x in ranks if x]))
            sequences.extend(seq)
            for key,value in metrics.items():summary[key]+=value
            local_targets=sum(sum(hi-lo for lo,hi in r['loss_spans']) for r in sequences)
            if self.dist.sum([local_targets],self.device)[0]>=65536:break
        rows=pack(sequences,self.a.pack_length)
        update=self.apply_update(rows,replay=bucket=='indic_retention')
        keys=sorted(summary);summary=dict(zip(keys,self.dist.sum([summary[k] for k in keys],self.device)))
        global_targets=int(update['tokens']);s['generated_tokens']+=int(summary.get('generated',0))
        # Checkpoint sequence counts complete collection attempts. The separate
        # optimizer counter never advances for a zero-signal batch. This also
        # makes newly consumed cursors durable when every group is flat.
        s['step']+=1
        if global_targets:
            s['rlvr_updates']+=1;s['empty_updates']=0
            s['targets'][bucket]+=global_targets;s['mode_targets'][bucket][mode]+=global_targets
            if bucket in ('agents','indic_retention','instructions'):s['subtargets'][bucket+'/'+mode][lang]+=global_targets
        else:s['empty_updates']+=1
        # Metadata counts parent exposure, including zero-signal groups. No
        # training/heldout text or tokens are written into these summaries.
        elapsed=time.monotonic()-begin
        return dict(event='rlvr_update',step=s['step'],rlvr_updates=s['rlvr_updates'],bucket=bucket,mode=mode,
            update=update,groups=dict(summary),seconds=elapsed,global_trained_targets=global_targets,
            unique_training_parents={b:len(parents) for b,parents in s['seen_parents'].items()},
            global_generated_tokens_per_second=summary.get('generated',0)/max(elapsed,1e-9),
            global_trained_targets_per_second=global_targets/max(elapsed,1e-9),allocation=copy.deepcopy(s['targets']))


def main(argv=None):
    parser=argparse.ArgumentParser();parser.add_argument('--config',required=True);parser.add_argument('--resume',action='store_true')
    args=parser.parse_args(argv);config=json.loads(Path(args.config).read_text());r=validate_recipe(config['recipe'])
    # Admission hashes are checked before importing/allocating model weights.
    for path,wanted in config['pinned_files'].items():
        if digest(path)!=wanted:raise ValueError('RLVR input changed: '+path)
    if not config.get('handoff') or not config.get('native_qualification',{}).get('passed'):
        raise ValueError('RLVR requires the completed handoff and native qualification receipts')
    if timestamp(r['finish'])<=time.time():raise ValueError('RLVR release window has ended')
    if int(os.environ.get('WORLD_SIZE','1'))!=2:raise ValueError('exactly two GPU ranks required')
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']));dist=Dist();device=torch.device('cuda',int(os.environ['LOCAL_RANK']))
    random.seed(314159+dist.rank);np.random.seed(314159+dist.rank);torch.manual_seed(314159+dist.rank)
    out=Path(config['output']);out.mkdir(parents=True,exist_ok=True)
    a=SimpleNamespace(init=config['init'],portable=False,precision='fp8',activation_checkpointing=False,
        output=str(out),pack_length=r['context'],microbatch=1,grad_clip=r['grad_clip'],
        prefill_tokens=r['prefill_tokens'],response_caps=r['response_caps'],rollout_rows=r['rollout_rows'])
    model,model_recipe=build_model(a,r['context']+8)
    sample_model,_=build_model(a,r['context']+8,path=a.init)
    reference,_=build_model(a,r['context']+8,path=a.init)
    source=config['handoff']['path'];loaded=torch.load(source,map_location='cpu',mmap=True,weights_only=False)
    for network in (model,sample_model,reference):network.load_state_dict(loaded['model'],strict=True)
    del loaded
    optimizer=build_optimizer(model,SimpleNamespace(train_rows_from=0,peak_lr=r['learning_rate'],weight_decay=0.))
    for group in optimizer.param_groups:group.setdefault('base_lr',group['lr'])
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(config['tokenizer']);template=Template(config['template'],config['tokenizer'])
    support=SharedSupport(tuple(range(65536)),tuple(range(65536)),digest(config['tokenizer']),identity('native-full-vocabulary'))
    sampler=supported_sampler(Sampler,support)(sample_model,eos_ids=(1,),pad_id=2,graph_loop=True,flash_prefill=True)
    def client(role):
        token=json.loads(Path(config['sandbox'][role+'_token']).read_text())[role]
        return SandboxClient(config['sandbox']['endpoint'],token,cafile=config['sandbox']['ca'],timeout=240)
    train_client,monitor_client=client('train'),client('monitor')
    if train_client.capabilities()['task_registry_digest']!=config['sandbox']['task_registry_digest']:
        raise ValueError('sandbox training registry changed')
    run=RLVRRun(a,model,sampler,tok,optimizer,dist,device,kl_reference=reference,
        config=r,train_rows=list(records(config['train'])),client=train_client,template=template)
    run.support=support;run.stop_at=timestamp(r['finish'])
    run.training_stop_at=timestamp(r['training_end'])
    manifest,selected=load_manifest(config['validation'],forbidden_families={x['family'] for rows in run.cells.values() for x in rows})
    contract_sha=identity(config)
    phase_contract=out/'rlvr-contract.json'
    if phase_contract.exists() and json.loads(phase_contract.read_text())['sha256']!=contract_sha:
        raise ValueError('existing RLVR phase contract differs')
    if dist.rank==0 and not phase_contract.exists():phase_contract.write_text(json.dumps(dict(sha256=contract_sha,config=config,model_recipe=model_recipe),indent=2))
    dist.barrier()
    ckpts=sorted(out.glob('ckpt-????????.pt'))
    if args.resume:
        if not ckpts:raise ValueError('no RLVR exact checkpoint to resume')
        restore_exact(run,ckpts[-1],contract_sha256=contract_sha)
    else:run.state['step']=config['handoff']['next_checkpoint_step']
    def log(row):
        if dist.rank!=0:return
        row=dict(time_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),phase='rlvr',**row)
        with (out/'events.jsonl').open('a') as target:target.write(json.dumps(row)+'\n')
        print(json.dumps(row),flush=True)
    run.event=log;stop=[]
    started=time.monotonic();prior_seconds=run.state.get('seconds',0.)
    for sig in (signal.SIGTERM,signal.SIGINT):signal.signal(sig,lambda *_:stop.append(True))
    writer=AsyncExactCheckpointer(run,contract_sha256=contract_sha,lock_path=out.parent/'.checkpoint.lock',
        reserve_bytes=r['reserve_gib']*2**30,buffer_bytes=r['buffer_gib']*2**30,log=log)
    writer.policy['retained_resume_points']=1
    def checkpoint(background=False):
        if writer.pending_step==run.state['step']:
            if not background:writer.poll(wait=True)
            return
        writer.poll(wait=True)
        if not (out/f'ckpt-{run.state["step"]:08d}.pt').exists():
            writer.submit()
            if not background:writer.poll(wait=True)
    def validate():
        report=evaluate(run,selected,manifest=manifest,protocol_sha256=digest(config['validation']),
            code_client=monitor_client,agent_client=monitor_client,heartbeat=log,temperature=manifest['inference_temperature'],
            score_fn=score_response)
        if not report['valid']:
            log(dict(event='rlvr_validation_unavailable',step=run.state['step'],report=report));return 'unavailable'
        s=run.state;verdict='keep'
        s['last_evaluated_optimizer_update']=s['rlvr_updates']
        if s['baseline'] is None:
            s['baseline']=report;s['best_report']=report;s['best']=dict(step=s['step']);verdict='best'
        else:
            anchor=dict(s['best_report'],indic_retention=s['baseline']['indic_retention']);comparison=compare(report,anchor)
            s['strikes']=s['strikes']+1 if comparison['bad'] else 0
            if comparison['can_select_best']:
                s['best_report']=report;s['best']=dict(step=s['step']);s['strikes']=0;verdict='best'
            if s['strikes']>=2:verdict='stop_regression'
            log(dict(event='rlvr_selection',step=s['step'],comparison=comparison))
        log(dict(event='rlvr_eval',step=s['step'],verdict=verdict,report=report))
        if verdict=='best':
            checkpoint()
            if dist.rank==0:link_best_checkpoint(out/f'ckpt-{s["step"]:08d}.pt',out/'rlvr-best-training-state.pt',lock_path=out.parent/'.checkpoint.lock')
            dist.barrier()
        return verdict
    log(dict(event='rlvr_start',step=run.state['step'],contract_sha256=contract_sha,handoff=config['handoff']))
    if run.state['baseline'] is None:
        if validate()=='unavailable':raise RuntimeError('RLVR baseline unavailable; training not admitted')
    last_monitor=time.monotonic();last_checkpoint=time.monotonic();unavailable=0
    try:
        while time.time()<timestamp(r['training_end']):
            writer.poll(wait=False)
            halt=dist.sum([bool(stop) or (out/'STOP').exists()],device)[0]>0
            if halt:break
            try:result=run.step_rlvr()
            except SandboxUnavailable as error:
                log(dict(event='rlvr_environment_unavailable',error=str(error),model_penalized=False));unavailable+=1
                if unavailable>=3:break
                time.sleep(5);continue
            unavailable=0;log(result)
            run.state['seconds']=prior_seconds+time.monotonic()-started
            if run.state['empty_updates']>=r['max_empty_updates']:
                log(dict(event='rlvr_no_learning_signal_stop',bucket=result['bucket'],mode=result['mode']));break
            if result['update'].get('correction_ess_fraction',1)<.2 or result['update'].get('kl',0)>.2:
                log(dict(event='rlvr_policy_drift_stop',step=run.state['step']));break
            if run.state['rlvr_updates']%r['checkpoint_updates']==0 or time.monotonic()-last_checkpoint>r['checkpoint_minutes']*60:
                checkpoint(background=True);last_checkpoint=time.monotonic()
            if time.monotonic()-last_monitor>r['monitor_minutes']*60:
                verdict=validate();last_monitor=time.monotonic()
                if verdict in ('stop_regression','unavailable'):break
        checkpoint()
        if (time.time()<run.stop_at and not stop and
                run.state.get('last_evaluated_optimizer_update')!=run.state['rlvr_updates']):validate()
        checkpoint();log(dict(event='rlvr_end',step=run.state['step'],best=run.state['best'],targets=run.state['targets']))
    finally:writer.close()
    if dist.on:dist.dist.destroy_process_group()
    if dist.rank==0 and config.get('export_output') and run.state.get('best'):
        # Conversion is local, CPU-only and never publishes to a model hub.
        from spark_cpt.rlvr_campaign import export
        export(SimpleNamespace(config=args.config,output=config['export_output']))


if __name__=='__main__':main()
