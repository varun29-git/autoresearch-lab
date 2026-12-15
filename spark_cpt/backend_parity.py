"""Compare a real released Spark checkpoint across HF and native backends.

Two MI300X ranks run the same immutable prefixes, one backend per rank. This
is inference qualification, never an optimizer update or a benchmark claim.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import time


def compare_logits(reference, candidate, *, kl_limit, confident_margin=.5):
    import torch
    a, b = reference.float(), candidate.float()
    if a.shape != b.shape or a.ndim != 2:
        raise ValueError('parity requires matching [positions, vocabulary] logits')
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise ValueError('nonfinite parity logits')
    al, bl = a.log_softmax(-1), b.log_softmax(-1)
    kl = (al.exp() * (al - bl)).sum(-1)
    top = a.topk(2, dim=-1).values
    confident = top[:, 0] - top[:, 1] >= confident_margin
    same = a.argmax(-1) == b.argmax(-1)
    return dict(max_kl=float(kl.max()), mean_kl=float(kl.mean()),
                max_abs_logit_error=float((a-b).abs().max()),
                mean_abs_logit_error=float((a-b).abs().mean()),
                argmax_matches=int(same.sum()), positions=len(same),
                confident_positions=int(confident.sum()),
                confident_mismatches=int((confident & ~same).sum()),
                passed=bool(kl.max() <= kl_limit and not (confident & ~same).any()))


def main():
    import numpy as np
    import torch
    from spark_cpt.rl_train import Dist
    from spark_rl.posttraining_contract import require_mi300x
    from spark_rl.data import SparkPromptRenderer
    from spark_rl.engine import build_spark_model
    from spark_rl.sampler import build_spark_sampler, rollout_attention
    from spark_cpt.model_contract import output_weight_of
    from terminus.document_attention import DocumentLayout
    from transformers import AutoModelForCausalLM

    p=argparse.ArgumentParser()
    p.add_argument('--model',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--cache-only',action='store_true',help='qualify teacher-forced cached decode at window boundaries')
    a=p.parse_args();model_dir=Path(a.model);out=Path(a.output)
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']));dist=Dist()
    require_mi300x(torch,torch.cuda.current_device(),dist.world)
    if dist.world!=2:raise ValueError('one HF and one native rank required')
    if dist.rank==0:out.mkdir(parents=True,exist_ok=False)
    dist.barrier()
    render=SparkPromptRenderer(model_dir/'chat_template.jinja',model_dir/'tokenizer.json')
    prose='A program should compute the result, return a complete answer, and then stop.\n'
    code='def total(values):\n    return sum(value for value in values if value > 0)\n'
    indic='एक प्रोग्राम सूची में धनात्मक संख्याओं का योग लौटाता है।\n'
    material=render.tokenizer.encode((prose+code+indic)*3000,add_special_tokens=False).ids
    fixtures=[]
    for n in [128,2048,8192,16384]:
        prefix=render.render_ids([dict(role='user',content='Review the following code and explain its output:\n')],mode='low')
        ids=(prefix+material)[:n]
        fixtures.append(dict(length=n,ids=ids,sha256=hashlib.sha256(np.asarray(ids,dtype='<u4').tobytes()).hexdigest()))
    all_reports=[];cached_reports=[]
    schedule=[('bfloat16',[],.02)] if a.cache_only else [('float32',[128],1e-5),('bfloat16',[128,2048,8192,16384],.02)]
    for precision,lengths,limit in schedule:
        dtype=getattr(torch,precision)
        if dist.rank==0:
            model=AutoModelForCausalLM.from_pretrained(model_dir,trust_remote_code=True,dtype=dtype).cuda().eval()
            box=None
        elif precision=='float32':
            from terminus.spark import load_spark_x26
            from spark_cpt.train import spark_dims,final_hidden
            model=load_spark_x26(model_dir,device='cuda',dtype=dtype,max_seq_len=32776,vocab_size=65536,
                **spark_dims(model_dir),linear_backend='torch',quantize_activations=False,
                fp8_backward='bf16',fp8_quantizer='torch',fp8_cache_weights=False,
                fused_pointwise=False,fused_qkv=False,loss_backend='checkpoint',attention_backend='sdpa_reference')
            model.eval();box=final_hidden(model)
        else:
            model,box,_=build_spark_model(model_dir,length=32776,precision='bf16',frozen_copy=True)
        model.requires_grad_(False)
        for fixture in fixtures:
            n=fixture['length']
            if n not in lengths:continue
            ids=torch.tensor([fixture['ids']],device='cuda');started=time.monotonic()
            # Save a few positions spread across the actual prefix, including
            # the final next-token decision. No full vocabulary activation dump.
            positions=sorted(set([0,min(31,n-1),min(511,n-1),min(1023,n-1),n-1]))
            with torch.inference_mode():
                if dist.rank==0:
                    indices=torch.tensor(positions,device='cuda')
                    logits=model(input_ids=ids,use_cache=False,logits_to_keep=indices).logits[0].float().cpu()
                else:
                    layout=DocumentLayout.from_cpu(np.arange(n)[None,:],np.zeros((1,n),dtype=np.int64)).to('cuda')
                    box.clear()
                    model(ids,None,return_logits=False,document_layout=layout)
                    logits=torch.nn.functional.linear(box[0][0,positions],output_weight_of(model)).float().cpu()
                    box.clear()
            torch.cuda.synchronize()
            gathered=dist.gather_objects(dict(logits=logits,seconds=time.monotonic()-started))
            if dist.rank==0:
                result=compare_logits(gathered[0]['logits'],gathered[1]['logits'],kl_limit=limit)
                row=dict(precision=precision,length=n,prefix_sha256=fixture['sha256'],sampled_positions=positions,
                         hf_seconds=gathered[0]['seconds'],native_seconds=gathered[1]['seconds'],**result)
                all_reports.append(row)
                with (out/'events.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
                print(json.dumps(row),flush=True)
            dist.barrier()
        # Cache/decode comparison uses the same natural prompt and ordinary EOS.
        if precision=='bfloat16' and not a.cache_only:
            prompt=render.render_ids([dict(role='user',content='Write a Python function that returns the sum of a list. Return only the function.')],mode='off')
            with torch.inference_mode():
                if dist.rank==0:
                    t=torch.tensor([prompt],device='cuda')
                    answer=model.generate(input_ids=t,attention_mask=torch.ones_like(t),do_sample=False,
                        max_new_tokens=32,eos_token_id=1,pad_token_id=2)[0,len(prompt):].tolist()
                else:
                    sampler=build_spark_sampler(model)
                    with rollout_attention():answer=sampler.generate([prompt],[32],group=1,temperature=0.,seed=1215)[0]['ids']
            generated=dist.gather_objects(answer)
            if dist.rank==0:
                (out/'decode.json').write_text(json.dumps(dict(hf=generated[0],native=generated[1],exact=generated[0]==generated[1]),indent=2))
            dist.barrier()
        if precision=='bfloat16' and a.cache_only:
            # Fixed continuation tokens keep both policies on identical states,
            # so greedy near-ties cannot masquerade as a cache implementation bug.
            for n in [511,2048,8192,16384]:
                stream=([0]+material)[:n+16]
                prefix=torch.tensor([stream[:n]],device='cuda')
                collected=[]
                with torch.inference_mode(),rollout_attention():
                    if dist.rank==0:
                        result=model(input_ids=prefix,use_cache=True,logits_to_keep=1)
                        cache=result.past_key_values
                        collected.append(result.logits[0,-1].float().cpu())
                        for step,token in enumerate(stream[n:]):
                            result=model(input_ids=torch.tensor([[token]],device='cuda'),past_key_values=cache,
                                cache_position=torch.tensor([n+step],device='cuda'),position_ids=torch.tensor([[n+step]],device='cuda'),use_cache=True,logits_to_keep=1)
                            cache=result.past_key_values;collected.append(result.logits[0,-1].float().cpu())
                        del cache,result
                    else:
                        sampler=build_spark_sampler(model);pads=torch.zeros(1,device='cuda',dtype=torch.long)
                        if sampler.fast:sampler._bind(1,n+32,torch.device('cuda'),torch.bfloat16)
                        else:sampler._reset(1,n+32,torch.device('cuda'),torch.bfloat16)
                        collected.append(sampler._prefill(prefix,pads)[0].float().cpu())
                        for token in stream[n:]:
                            tokens=torch.tensor([token],device='cuda')
                            logits=sampler._decode_fast(tokens,pads,1,sampler._row_bucket(1)) if sampler.fast else sampler._decode(tokens,pads)
                            collected.append(logits[0].float().cpu())
                        del sampler
                gathered=dist.gather_objects(torch.stack(collected))
                if dist.rank==0:
                    row=dict(prefix_length=n,teacher_forced_decode_steps=16,**compare_logits(gathered[0],gathered[1],kl_limit=.02))
                    cached_reports.append(row);print(json.dumps(dict(event='cached_decode_parity',**row)),flush=True)
                    (out/'cached-decode.json').write_text(json.dumps(cached_reports,indent=2))
                dist.barrier();gc.collect();torch.cuda.empty_cache()
        del model,box;gc.collect();torch.cuda.empty_cache();dist.barrier()
    if dist.rank==0:
        decode=json.loads((out/'decode.json').read_text()) if not a.cache_only else dict(exact=None)
        report=dict(schema='spark_full_checkpoint_backend_parity_v1',model=str(model_dir),
            passed=(len(cached_reports)==4 and all(r['passed'] for r in cached_reports)) if a.cache_only else (len(all_reports)==5 and all(r['passed'] for r in all_reports) and decode['exact']),
            rows=all_reports,ordinary_decode_exact=decode['exact'],optimizer_updates=0,
            cached_decode=cached_reports,
            interpretation='backend qualification only; does not establish model quality')
        (out/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
    dist.barrier()


if __name__=='__main__':main()
