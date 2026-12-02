"""Opt-in native OPD execution with less padding and measurable GPU throughput.

Run with the existing opd_train arguments, for example::

    torchrun --standalone --nproc-per-node=2 -m spark_cpt.opd_runtime \
        --runtime-rollout-rows 128 --runtime-prefill-tokens 32768 \
        --init ... --weights ... --tokenizer ... --train ... --heldout ... \
        --output ... --mix ... --routes ... --teachers ... \
        --prompts-per-rank 64 --samples 2 --microbatch 2

The row limit includes every sample, per GPU. This is an execution profile,
not a verified launch manifest. It does not authorize or launch a GPU job.
Existing model, precision, optimizer, KL and global token normalization remain
unchanged. Sorting changes deterministic random draws, so use a fresh output
directory when adopting this profile. Native MI300X performance is unmeasured.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch


def training_batches(rows, microbatch, multiple=128):
    """Keep real rows and all targets; crop only the common unused right tail.

    Spark has per-token norms and segmented causal attention, so removing
    independent blank rows and right-padding does not change the objective.
    No input token, label lookahead, position or document boundary is rewritten.
    """
    if microbatch<1 or multiple<1:raise ValueError('positive batch/alignment required')
    for lo in range(0,len(rows),microbatch):
        batch=rows[lo:lo+microbatch]
        lengths={len(row['inputs']) for row in batch}
        if len(lengths)!=1:raise ValueError('inconsistent packed row lengths')
        capacity=lengths.pop();used=0
        for row in batch:
            positions=np.flatnonzero(row['segments']>=0)
            row_used=int(positions[-1])+1 if len(positions) else 0
            if np.any(row['mask'][row_used:]):raise ValueError('target outside occupied input slots')
            used=max(used,row_used)
        length=min(capacity,max(1,math.ceil(used/multiple))*multiple)
        yield [{key:(value[:length] if isinstance(value,np.ndarray) and value.ndim==1
                     and len(value)==capacity else value) for key,value in row.items()} for row in batch]


def install(*, rollout_rows=128, prefill_tokens=32768, packing_multiple=128):
    """Wrap the current OPD class, preserving previously installed integrations."""
    if min(rollout_rows,prefill_tokens,packing_multiple)<1:raise ValueError('positive runtime limits required')
    from spark_cpt import opd_train
    from spark_cpt.rl_select import prompt_ids
    from spark_cpt.rollout import rollout_attention
    original=opd_train.OPDRun
    if getattr(original,'_throughput_runtime',False):raise RuntimeError('OPD runtime already installed')
    profile={'name':'native_opd_throughput_v1','rollout_rows':rollout_rows,
             'prefill_tokens':prefill_tokens,'packing_multiple':packing_multiple,
             'runtime_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}

    class ThroughputOPDRun(original):
        _throughput_runtime=True

        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.state['execution_profile']=dict(profile)

        def _chunks(self,rows):
            yield from training_batches(rows,self.a.microbatch,packing_multiple)

        def rollouts(self,items,step,greedy=False,group=None):
            if greedy or step<0:return super().rollouts(items,step,greedy=greedy,group=group)
            group=group or self.a.group
            if not 1<=group<=rollout_rows:raise ValueError('sample group exceeds rollout row limit')
            self.sampler.load_from(self.model)
            # Keep every selected prompt and restore prompt-major sample order.
            # Adjacent waves have similar caps/prefix lengths, reducing left
            # padding and time spent decoding behind a much longer completion.
            from collections import defaultdict
            buckets=defaultdict(list)
            for i,item in enumerate(items):
                if item['cap']<1:raise ValueError('positive generation cap required')
                buckets[item.get('mode','off'),(item['cap']-1).bit_length()].append(i)
            per_wave=max(1,rollout_rows//group);results=[None]*(len(items)*group)
            wave_index=0
            with rollout_attention():
                for key in sorted(buckets):
                    ordered=sorted(buckets[key],key=lambda i:len(prompt_ids(items[i])))
                    for at in range(0,len(ordered),per_wave):
                        wave=ordered[at:at+per_wave]
                        seed=int(hashlib.sha256(f'{self.a.seed}/{step}/{self.dist.rank}/wave/{wave_index}'.encode()).hexdigest()[:12],16)
                        wave_index+=1
                        generated=self.sampler.generate([prompt_ids(items[i]) for i in wave],
                            [items[i]['cap'] for i in wave],group=group,temperature=self.a.temperature,
                            seed=seed,prefill_tokens=prefill_tokens)
                        if len(generated)!=len(wave)*group:raise RuntimeError('sampler result count changed')
                        for j,i in enumerate(wave):results[i*group:(i+1)*group]=generated[j*group:(j+1)*group]
            # OPD's training step never consumes decoded text. Leave tokenizer
            # decoding and scoring in the normal evaluation path. Preserve the
            # allocator and captured sampler buffers between training steps.
            return results,[None]*len(results)

        def _forward_hidden(self,row_batch,model=None,box=None):
            events=getattr(self,'_runtime_forward_events',None)
            pair=None
            if events is not None and self.device.type=='cuda':
                pair=(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True))
                pair[0].record()
            hidden=super()._forward_hidden(row_batch,model,box)
            if pair:
                pair[1].record();events.append(('teacher' if model is not None else 'student',pair))
            return hidden

        def update(self,packed,lr):
            self._runtime_forward_events=[]
            try:
                result=super().update(packed,lr)
                if self.device.type=='cuda':torch.cuda.synchronize(self.device)
                times={'teacher':0.,'student':0.}
                for name,(begin,end) in self._runtime_forward_events:times[name]+=begin.elapsed_time(end)/1000
                real=sum(int((row['segments']>=0).sum()) for rows in packed.values() for row in rows)
                slots=sum(len(row['inputs']) for rows in packed.values()
                          for batch in training_batches(rows,self.a.microbatch,packing_multiple) for row in batch)
                result['runtime']={'profile':'native_opd_throughput_v1','rollout_rows_per_gpu':rollout_rows,
                    'local_real_input_slots':real,'local_executed_input_slots':slots,
                    'teacher_forward_seconds':times['teacher'],'student_forward_seconds':times['student'],
                    'sampler_fast':bool(getattr(self.sampler,'fast',False)),
                    'sampler_graphs':bool(getattr(self.sampler,'graphs',False)),
                    'sampler_triton_kernels':bool(getattr(self.sampler,'kernels',False))}
                return result
            finally:self._runtime_forward_events=None

        def step(self):
            if self.state.get('execution_profile')!=profile:
                raise ValueError('resume runtime differs; use a separately declared execution fork')
            begin=time.perf_counter()
            if not hasattr(self,'_runtime_started'):
                self._runtime_started=begin;self._runtime_generated=0;self._runtime_distilled=0
            metrics,update,timing,generated=super().step()
            elapsed=time.perf_counter()-begin
            campaign_elapsed=time.perf_counter()-self._runtime_started
            global_generated=self.dist.sum([generated],self.device)[0]
            if self.dist.on:
                duration=torch.tensor([elapsed,campaign_elapsed],dtype=torch.float64,device=self.device)
                self.dist.dist.all_reduce(duration,op=self.dist.dist.ReduceOp.MAX)
                elapsed,campaign_elapsed=duration.tolist()
            self._runtime_generated+=global_generated;self._runtime_distilled+=update.get('tokens',0)
            update.setdefault('runtime',{}).update(
                world_size=self.dist.world,global_generated_tokens=int(global_generated),
                training_step_seconds=elapsed,global_generated_tokens_per_second=global_generated/max(elapsed,1e-9),
                global_distilled_tokens_per_second=update.get('tokens',0)/max(elapsed,1e-9),
                observed_campaign_seconds=campaign_elapsed,
                observed_campaign_generated_tokens=int(self._runtime_generated),
                observed_campaign_distilled_tokens=int(self._runtime_distilled),
                observed_campaign_generated_tokens_per_second=self._runtime_generated/max(campaign_elapsed,1e-9),
                observed_campaign_distilled_tokens_per_second=self._runtime_distilled/max(campaign_elapsed,1e-9))
            return metrics,update,timing,generated

    opd_train.OPDRun=ThroughputOPDRun
    return ThroughputOPDRun


def main(argv=None):
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument('--runtime-rollout-rows',type=int,default=128)
    parser.add_argument('--runtime-prefill-tokens',type=int,default=32768)
    parser.add_argument('--runtime-packing-multiple',type=int,default=128)
    args,remaining=parser.parse_known_args(argv)
    from spark_cpt import opd_train
    native=opd_train.arguments(remaining)
    profile={'name':'native_opd_throughput_v1','rollout_rows':args.runtime_rollout_rows,
             'prefill_tokens':args.runtime_prefill_tokens,'packing_multiple':args.runtime_packing_multiple,
             'runtime_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    if min(args.runtime_rollout_rows,args.runtime_prefill_tokens,args.runtime_packing_multiple)<1:
        raise ValueError('positive runtime limits required')
    out=Path(native.output);receipt=out/'runtime-profile.json'
    if receipt.exists():
        if json.loads(receipt.read_text())!=profile:raise ValueError('output runtime profile differs')
    elif native.resume:
        raise ValueError('resume requires its original runtime-profile.json')
    elif int(os.environ.get('RANK','0'))==0:
        out.mkdir(parents=True,exist_ok=True)
        temporary=receipt.with_suffix('.tmp');temporary.write_text(json.dumps(profile,indent=2)+'\n')
        temporary.replace(receipt)
    install(rollout_rows=args.runtime_rollout_rows,prefill_tokens=args.runtime_prefill_tokens,
            packing_multiple=args.runtime_packing_multiple)
    return opd_train.main(remaining)


if __name__=='__main__':raise SystemExit(main())
