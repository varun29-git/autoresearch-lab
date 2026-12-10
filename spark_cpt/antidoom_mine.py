"""Parallel, resumable AntiDoom mining with bounded chunked generation.

Liquid4All/antidoom's detector and token-boundary refinement are reused. Tokens
after a detected loop are never generated just to reach an arbitrary cap.
Alternative logits are requested only at the exact training position.
"""
from __future__ import annotations

import argparse
from collections import Counter
from fractions import Fraction
import gc
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import socket
import time

from spark_cpt.antidoom_repair import BASE_SHA, alternatives, fingerprint, partition, sha, write, reasoning_loop_pair, load_rows, jsonl_snapshot


def append(path, row):
    with Path(path).open('a') as f:
        f.write(json.dumps(row, ensure_ascii=False, separators=(',', ':'))+'\n');f.flush()


def read_complete(path):
    if not Path(path).exists():return []
    data=Path(path).read_bytes()
    # Trim before decoding: a writer can be halfway through a multi-byte UTF-8
    # character as well as halfway through a JSON record.
    if not data.endswith(b'\n'):data=data[:data.rfind(b'\n')+1]
    return jsonl_snapshot(data)


def isolate_rocm_worker(worker_id: int = 0) -> dict[str, str]:
    """Isolate ROCm/Triton caches and vLLM port per local GPU worker to avoid races."""
    cache_root = f"/tmp/antidoom_v3_cache/w{worker_id}_p{os.getpid()}"
    updates = {
        "VLLM_CACHE_ROOT": f"{cache_root}/vllm",
        "TORCHINDUCTOR_CACHE_DIR": f"{cache_root}/inductor",
        "TRITON_CACHE_DIR": f"{cache_root}/triton",
    }
    for key, val in updates.items():
        os.environ.setdefault(key, val)
        Path(os.environ[key]).mkdir(parents=True, exist_ok=True)
    if "VLLM_PORT" not in os.environ:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            sock.bind(("", 0))
            port = str(sock.getsockname()[1])
        finally:
            sock.close()
        os.environ["VLLM_PORT"] = port
        updates["VLLM_PORT"] = port
    return updates


def vllm_engine_kwargs(
    model: str,
    *,
    seqs: int = 64,
    gpu_mem: float = 0.85,
    is_rocm: bool = False,
    supported_args: set[str] | None = None,
    max_model_len: int = 32768,
) -> dict:
    """Build vLLM LLM kwargs tailored for either AMD ROCm (TRITON_ATTN) or NVIDIA CUDA."""
    max_batched = max(8192, min(65536, int(seqs) * 256))
    kwargs = {
        "model": model,
        "dtype": "bfloat16",
        "trust_remote_code": True,
        "max_model_len": int(max_model_len),
        "gpu_memory_utilization": gpu_mem,
        "enable_prefix_caching": True,
        "max_num_seqs": seqs,
        "max_num_batched_tokens": max_batched,
        "max_logprobs": 64,
        "generation_config": "vllm",
    }
    if os.environ.get("ANTIDOOM_VLLM_LANGUAGE_MODEL_ONLY", "").strip().lower() in ("1", "true", "yes", "on"):
        if supported_args is None or "language_model_only" in supported_args:
            kwargs["language_model_only"] = True
    if is_rocm:
        eager_env = os.environ.get("ANTIDOOM_VLLM_EAGER", "1").strip().lower()
        enforce_eager = eager_env not in ("0", "false", "no", "off")
        attn_backend = os.environ.get("ANTIDOOM_VLLM_ATTN_BACKEND", "TRITON_ATTN").strip()
        kwargs["enforce_eager"] = enforce_eager
        if attn_backend:
            os.environ.setdefault("VLLM_ATTENTION_BACKEND", attn_backend)
            if supported_args is None or "attention_backend" in supported_args:
                kwargs["attention_backend"] = attn_backend
            elif "attention_config" in supported_args:
                kwargs["attention_config"] = {"backend": attn_backend}
    else:
        kwargs["compilation_config"] = {
            "mode": 0,
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "cudagraph_capture_sizes": [1, 2, 4, 8, 16, 32, seqs],
            "max_cudagraph_capture_size": seqs,
        }
    return kwargs


def engine(model, seqs=64, gpu_mem=0.82, worker_id=0, max_model_len=32768):
    import torch
    is_rocm = getattr(torch.version, "hip", None) is not None
    if is_rocm:
        isolate_rocm_worker(worker_id)
    else:
        prefixes = [p for p in ("/opt/ad/bin", "/usr/local/cuda-13.0/bin") if Path(p).is_dir()]
        if prefixes:
            os.environ["PATH"] = ":".join(prefixes) + ":" + os.environ.get("PATH", "")
        if Path("/usr/local/cuda-13.0/bin/nvcc").exists():
            os.environ["CUDA_HOME"] = "/usr/local/cuda-13.0"
    # Some custom MoE models (e.g. Dhir-5B) implement their own expert loop and
    # break when vLLM fuses `self.experts` into a TransformersMoERunner. Force
    # the dense Transformers backend for those models.
    if os.environ.get("VLLM_DISABLE_MOE_FUSION", "").strip().lower() in ("1", "true", "yes", "on"):
        try:
            from vllm.config.model import ModelConfig as _MC
            _orig_backend = _MC._get_transformers_backend_cls

            def _no_moe_backend(self):
                return _orig_backend(self).replace("MoE", "")

            _MC._get_transformers_backend_cls = _no_moe_backend
        except Exception:
            pass
    from vllm import LLM
    supported = None
    try:
        from vllm.engine.arg_utils import EngineArgs
        supported = set(inspect.signature(EngineArgs.__init__).parameters)
    except Exception:
        supported = None
    return LLM(**vllm_engine_kwargs(model, seqs=seqs, gpu_mem=gpu_mem, is_rocm=is_rocm, supported_args=supported, max_model_len=max_model_len))


def close_engine(llm):
    core=getattr(getattr(llm,'llm_engine',None),'engine_core',None)
    if core is not None:core.shutdown()
    del llm;gc.collect()
    try:
        import torch
        if torch.cuda.is_available():torch.cuda.empty_cache()
    except Exception:
        pass


def score(llm, tok, candidates):
    from vllm import SamplingParams
    from antidoom.sampling import select_chosen_tokens
    if not candidates:return []
    params=SamplingParams(temperature=0,max_tokens=1,logprobs=50,skip_special_tokens=False)
    outputs=llm.generate([dict(prompt_token_ids=x['context_token_ids']) for x in candidates],params,use_tqdm=False)
    rows=[];special=set(tok.all_special_ids)
    for item,out in zip(candidates,outputs):
        piece=out.outputs[0]
        lp={int(i):float(x.logprob) for i,x in piece.logprobs[0].items()}
        bad=item['rejected_token_id']
        if bad not in lp or lp[bad]<max(lp.values())-5:continue
        context=tok.decode(item['context_token_ids'],skip_special_tokens=False)
        if not reasoning_loop_pair(dict(item,context_with_chat_template=context)):continue
        if '\ufffd' in context[-32:] or '\ufffd' in tok.decode([bad]):continue
        # Reuse Liquid's rare-alternative selector, not a highest-probability
        # word-only substitute. Remove the loser first and shift in log space
        # to keep upstream exponentiation stable at temperature 1. Punctuation
        # and </think> remain eligible; conversation-boundary IDs do not.
        allowed=[i for i in lp if i!=bad and math.isfinite(lp[i]) and i not in special and '\ufffd' not in tok.decode([i])
                 and tok.decode([i]).strip()
                 and (not (tok.convert_ids_to_tokens(i).startswith('<') and tok.convert_ids_to_tokens(i).endswith('>'))
                      or tok.convert_ids_to_tokens(i)=='</think>')
                 and tok.decode([i]).strip().casefold()!=tok.decode([bad]).strip().casefold()]
        if not allowed:continue
        best=max(lp[i] for i in allowed)
        raw_to_id={tok.convert_ids_to_tokens(i):i for i in allowed}
        raw,_=select_chosen_tokens([(t,lp[i]-best) for t,i in raw_to_id.items()],
            rejected_token=tok.convert_ids_to_tokens(bad),temperature=1.,min_p=None,top_k=50,
            max_tokens=20,min_decoded_chars=1,require_alnum=False)
        good=[raw_to_id[t] for t in raw]
        if not good:continue
        rows.append(dict(item,chosen_token_ids=good,
            multi_chosen_decoded=[tok.decode([i],skip_special_tokens=False) for i in good],
            rejected_decoded=tok.decode([bad],skip_special_tokens=False),
            context_with_chat_template=context,
            rejected_logprob=lp[bad],chosen_logprobs=[lp[i] for i in good],
            alternative_temperature=1.,candidate_selection='liquid-rare-alternatives-stable-t1-v1',
            raw_top_logprobs=lp,base_sha256=BASE_SHA))
    return rows


def candidate(state, tok):
    from antidoom.tokens import TokenState
    from antidoom.repetition import find_inner_repetition
    from antidoom.generate import select_rejected_token_index_token_aware
    tokens=state.setdefault('_token_state',TokenState(''))
    tokens.append(tok.convert_ids_to_tokens(state['ids'][len(tokens.token_strings):]),{})
    detected,hit=find_inner_repetition(tokens.text,min_repeats=4,max_period=4096,
        min_period=1,min_total_repeated=60,sample_len=16,sample_interval=128)
    if not detected:return None
    index=select_rejected_token_index_token_aware(tokens,hit.start,hit.repeat_start,hit.end,state['ids'])
    if index is None:return None
    return dict(context_token_ids=state['prompt_ids']+state['ids'][:index],
        rejected_token_id=state['ids'][index],source_task=state['source'],
        source_sample_id=state['sample_id'],source_prompt=state['raw_prompt'],
        prompt_fingerprint=state['fingerprint'],partition='train',mode=state['mode'],
        kind='repetition',repetition=dict(start=hit.start,repeat_start=hit.repeat_start,
            period=hit.period,repeats=hit.repeats,rejected_token_index=index),
        generated_tokens_at_detection=len(state['ids']))


def numeric_answer(text):
    import re
    final=text.rsplit('</think>',1)[-1]
    boxed=re.findall(r'\\boxed\{([^{}]+)\}',final)
    if boxed:final=boxed[-1]
    values=re.findall(r'[-+]?\d[\d,]*(?:\.\d+)?(?:/\d+)?',final)
    if not values:return None
    try:return Fraction(values[-1].replace(',',''))
    except (ValueError,ZeroDivisionError):return None


def gold_lookup():
    from datasets import load_dataset
    rows=load_dataset('openai/gsm8k','main',split='train')
    return {fingerprint(prefix+r['question']):numeric_answer(r['answer'].split('####')[-1])
            for r in rows for prefix in ['', 'Question: ']}


def reference_anchors(llm,tok,path,limit=512):
    """Reference retention on naturally finished training trajectories.

    Use the unchanged FTPO loss: choose the current base winner and a
    low-probability alternative at least six logits below it. Its preference
    term is inactive initially; the reference MSE discourages collateral drift.
    These are preservation anchors, not claims that the base answer is true.
    """
    from vllm import SamplingParams
    candidates=[];seen=set();close=tok.convert_tokens_to_ids('</think>')
    suffix='\n\nThink through the problem step by step, then respond with your final answer as "Answer: <your answer>".'
    groups={}
    for row in read_complete(path):
        if row.get('finish_reason')!='stop' or row.get('status')!='no_loop':continue
        users=[m['content'] for m in row.get('messages',[]) if m.get('role')=='user']
        if not users:continue
        raw=users[-1].removesuffix(suffix)
        if partition(raw)!='train' or fingerprint(raw) in seen:continue
        seen.add(fingerprint(raw));groups.setdefault(row.get('source_task','unknown'),[]).append((row,raw))
    # Round robin across sources; one large corpus cannot supply all anchors.
    cohort=[]
    while groups and len(cohort)<limit:
        for source in list(groups):
            cohort.append(groups[source].pop(0))
            if not groups[source]:del groups[source]
            if len(cohort)>=limit:break
    for row,raw in cohort:
        prompt=tok.encode(row['prompt'],add_special_tokens=False)
        generated=tok.encode(row['generation'],add_special_tokens=False)
        end=len(generated)-int(bool(generated) and generated[-1]==tok.eos_token_id)
        positions={end}
        if close in generated:positions.add(generated.index(close))
        else:positions.add(end//2)
        for pos in sorted(positions):
            ids=prompt+generated[:pos]
            if len(ids)>24576 or pos<1:continue
            candidates.append(dict(context_token_ids=ids,raw=raw,source=row.get('source_task','unknown'),sample=row.get('source_sample_id')))
    result=[]
    for start in range(0,len(candidates),64):
        batch=candidates[start:start+64]
        outputs=llm.generate([dict(prompt_token_ids=r['context_token_ids']) for r in batch],
            SamplingParams(temperature=0,max_tokens=1,logprobs=50,skip_special_tokens=False),use_tqdm=False)
        for item,out in zip(batch,outputs):
            lp={int(i):float(v.logprob) for i,v in out.outputs[0].logprobs[0].items()}
            good=max(lp,key=lp.get);bad=min(lp,key=lp.get);gap=lp[good]-lp[bad]
            if gap<6 or tok.decode([good]).strip().casefold()==tok.decode([bad]).strip().casefold():continue
            result.append(dict(context_token_ids=item['context_token_ids'],rejected_token_id=bad,
                chosen_token_ids=[good],multi_chosen_decoded=[tok.decode([good])],rejected_decoded=tok.decode([bad]),
                base_sha256=BASE_SHA,source_task=item['source'],source_sample_id=item['sample'],source_prompt=item['raw'],
                prompt_fingerprint=fingerprint(item['raw']),partition='train',mode='high',kind='reference_anchor',
                initial_preference_margin=gap,reference_preservation_only=True))
    return result


def verified_closures(llm,tok,states,golds):
    """FTPO closure labels only after a deployment-cap failure AND verified answer.

    The close token is a counterfactual data-collection intervention. Release
    evaluation never supplies or forces it. No evaluation answers are used.
    """
    from vllm import SamplingParams
    close=tok.convert_tokens_to_ids('</think>');work=[]
    for s in states:
        gold=golds.get(s['fingerprint'])
        if gold is None or len(s['ids'])<16384:continue
        cut=min(2048,len(s['ids'])-1)
        if close in s['ids'][:cut] or s['ids'][cut]==close:continue
        work.append((s,cut,gold))
    if not work:return []
    prompts=[dict(prompt_token_ids=s['prompt_ids']+s['ids'][:cut]+[close]) for s,cut,_ in work]
    outputs=llm.generate(prompts,SamplingParams(temperature=0,max_tokens=1024,skip_special_tokens=False),use_tqdm=False)
    result=[]
    for (s,cut,gold),out in zip(work,outputs):
        x=out.outputs[0]
        if x.finish_reason!='stop' or not x.token_ids or x.token_ids[-1]!=tok.eos_token_id:continue
        if numeric_answer(x.text)!=gold:continue
        result.append(dict(context_token_ids=s['prompt_ids']+s['ids'][:cut],rejected_token_id=s['ids'][cut],
            chosen_token_ids=[close],multi_chosen_decoded=['</think>'],rejected_decoded=tok.decode([s['ids'][cut]]),
            context_with_chat_template=tok.decode(s['prompt_ids']+s['ids'][:cut],skip_special_tokens=False),
            base_sha256=BASE_SHA,source_task='verified_gsm8k_train_closure',source_sample_id=s['sample_id'],
            source_prompt=s['raw_prompt'],prompt_fingerprint=s['fingerprint'],partition='train',mode=s['mode'],
            kind='verified_closure',verification=dict(train_only=True,answer=str(gold),natural_answer_eos=True,
                original_cap_tokens=len(s['ids']),counterfactual_answer=x.text)))
    return result


def rescore(args):
    from transformers import AutoTokenizer
    if sha(Path(args.model)/'model.safetensors')!=BASE_SHA:raise ValueError('wrong base weights')
    tok=AutoTokenizer.from_pretrained(args.model,trust_remote_code=True)
    output=Path(args.output);output.mkdir(parents=True,exist_ok=True)
    done={x['prompt_fingerprint'] for x in read_complete(output/'pairs.jsonl')}
    candidates=[]
    for row in read_complete(args.input):
        raw=row.get('source_prompt') or row.get('source_task','')+':'+str(row.get('prompt_id'))
        fp=fingerprint(raw)
        if fp in done or partition(raw)!='train':continue
        ids=tok.encode(row['context_with_chat_template'],add_special_tokens=False)
        bad=tok.convert_tokens_to_ids(row['rejected_raw'])
        if len(ids)+1>32768 or not isinstance(bad,int):continue
        candidates.append(dict(context_token_ids=ids,rejected_token_id=bad,source_task=row.get('source_task','legacy'),
            source_sample_id=row.get('source_sample_id'),source_prompt=raw,prompt_fingerprint=fp,partition='train',
            mode='high',kind='repetition',legacy_rescored=True))
    llm=engine(args.model);count=0
    try:
        for start in range(0,len(candidates),64):
            for row in score(llm,tok,candidates[start:start+64]):append(output/'pairs.jsonl',row);count+=1
            write(output/'PROGRESS.json',dict(scored=min(start+64,len(candidates)),candidates=len(candidates),pairs=count,complete=False))
        write(output/'DONE.json',dict(complete=True,pairs=count,base_sha256=BASE_SHA))
    finally:close_engine(llm)


def mine(args):
    from transformers import AutoTokenizer
    from vllm import SamplingParams
    from antidoom.config import GenerationConfig
    from antidoom.prompts import iter_raw_prompts
    if sha(Path(args.model)/'model.safetensors')!=BASE_SHA:raise ValueError('wrong base weights')
    tok=AutoTokenizer.from_pretrained(args.model,trust_remote_code=True)
    root=Path(args.output);root.mkdir(parents=True,exist_ok=True)
    previous=read_complete(root/'generations.jsonl');done={x['prompt_fingerprint'] for x in previous}
    counts=Counter(x['status'] for x in previous);pairs=len(read_complete(root/'pairs.jsonl'))
    try:golds=gold_lookup()
    except Exception as e:golds={};write(root/'CLOSURE-LOOKUP.json',dict(available=False,error=type(e).__name__))
    cfg=GenerationConfig(model_name=args.model,tokenizer_name=args.model,hf_dataset='LiquidAI/antidoom-mix-v1.0',
        prompt_field='conversations',hf_source_field='source')
    llm=engine(args.model);start=time.monotonic();chunk=512
    def batches():
        batch=[]
        if args.input:
            suffix='\n\nThink through the problem step by step, then respond with your final answer as "Answer: <your answer>".'
            # Prioritize training-GSM failures so answer-verified closure
            # labels are available early, before harder ungraded tasks.
            for row in sorted(read_complete(args.input),key=lambda r:'gsm' not in str(r.get('source_task','')).lower()):
                if row.get('finish_reason')!='length' or row.get('status')!='no_loop':continue
                users=[m['content'] for m in row.get('messages',[]) if m.get('role')=='user']
                if not users:continue
                raw=users[-1].removesuffix(suffix);fp=fingerprint(raw)
                if fp in done or partition(raw)!='train':continue
                ids=tok.encode(row['prompt'],add_special_tokens=False)
                generated=tok.encode(row['generation'],add_special_tokens=False)
                if len(ids)+args.cap>32768 or len(generated)>=args.cap:continue
                batch.append(dict(prompt_ids=ids,ids=generated,raw_prompt=raw,fingerprint=fp,mode='high',
                    source=row.get('source_task','legacy_late'),sample_id=row.get('source_sample_id')))
                if len(batch)>=128:yield batch;batch=[]
            if batch:yield batch
            return
        for record in iter_raw_prompts(cfg):
            raw=record.raw_prompt;fp=fingerprint(raw)
            if int(fp[8:16],16)%args.workers!=args.worker or fp in done or partition(raw)!='train':continue
            mode='low' if int(fp[16:20],16)%8==0 else 'high'
            prompt=tok.apply_chat_template(record.messages,tokenize=False,add_generation_prompt=True,
                enable_thinking=True,reasoning_effort=mode)
            ids=tok.encode(prompt,add_special_tokens=False)
            if len(ids)>8192:continue
            batch.append(dict(prompt_ids=ids,ids=[],raw_prompt=raw,fingerprint=fp,mode=mode,
                source=record.metadata.get('source_task','unknown'),sample_id=record.metadata.get('sample_id')))
            if len(batch)>=128:yield batch;batch=[]
        if batch:yield batch
    try:
        if args.input and not (root/'ANCHORS-DONE.json').exists():
            anchors=reference_anchors(llm,tok,args.input)
            for row in anchors:append(root/'pairs.jsonl',row);pairs+=1
            write(root/'ANCHORS-DONE.json',dict(pairs=len(anchors),preservation_only=True))
        for batch in batches():
            if (root/'STOP').exists():break
            active=batch;pending=[];capped=[]
            while active:
                prompts=[dict(prompt_token_ids=s['prompt_ids']+s['ids']) for s in active]
                left=min(args.cap-len(s['ids']) for s in active)
                outputs=llm.generate(prompts,SamplingParams(temperature=.01,top_p=1.,top_k=50,
                    max_tokens=min(chunk,left),skip_special_tokens=False),use_tqdm=False)
                again=[]
                for s,out in zip(active,outputs):
                    x=out.outputs[0];s['ids'].extend(x.token_ids)
                    found=candidate(s,tok)
                    if found:
                        pending.append(found);status='loop_detected'
                    elif x.finish_reason=='stop':status='natural_stop'
                    elif len(s['ids'])>=args.cap:status='capped_undetected';capped.append(s)
                    else:again.append(s);continue
                    done.add(s['fingerprint']);counts[status]+=1
                    append(root/'generations.jsonl',dict(prompt_fingerprint=s['fingerprint'],source_task=s['source'],
                        source_sample_id=s['sample_id'],source_prompt=s['raw_prompt'],mode=s['mode'],
                        prompt_token_ids=s['prompt_ids'],generated_token_ids=s['ids'],status=status,
                        generated_tokens=len(s['ids']),natural_eos=bool(s['ids'] and s['ids'][-1]==tok.eos_token_id),
                        base_sha256=BASE_SHA))
                for row in score(llm,tok,pending):append(root/'pairs.jsonl',row);pairs+=1
                pending=[]
                write(root/'PROGRESS.json',dict(worker=args.worker,workers=args.workers,pairs=pairs,
                    statuses=dict(counts),active=len(again),elapsed_seconds=time.monotonic()-start,
                    cap=args.cap,chunk_tokens=chunk,base_sha256=BASE_SHA,updated_utc=time.time()))
                active=again
                # Finish the current chunk, preserving unfinished requests for
                # future replay, before yielding the GPU to training.
                if (root/'STOP').exists():
                    write(root/'UNFINISHED.json',[{k:v for k,v in s.items() if not k.startswith('_')} for s in active]);active=[]
            for row in verified_closures(llm,tok,capped,golds):append(root/'pairs.jsonl',row);pairs+=1
            if pairs>=args.target:break
        write(root/'DONE.json',dict(complete=True,pairs=pairs,statuses=dict(counts),stopped=(root/'STOP').exists()))
    finally:close_engine(llm)


def anchors(args):
    from transformers import AutoTokenizer
    if sha(Path(args.model)/'model.safetensors')!=BASE_SHA:raise ValueError('wrong base weights')
    tok=AutoTokenizer.from_pretrained(args.model,trust_remote_code=True)
    root=Path(args.output);root.mkdir(parents=True,exist_ok=True)
    llm=engine(args.model)
    try:
        rows=reference_anchors(llm,tok,args.input)
        for row in rows:append(root/'pairs.jsonl',row)
        write(root/'ANCHORS-DONE.json',dict(pairs=len(rows),preservation_only=True))
    finally:close_engine(llm)


def relabel(args):
    """Recompute all loop positives under the frozen, checksum-bound base."""
    from transformers import AutoTokenizer
    if sha(Path(args.model)/'model.safetensors')!=BASE_SHA:raise ValueError('wrong base weights')
    root=Path(args.output);root.mkdir(parents=True,exist_ok=True)
    if (root/'DONE.json').exists():
        done=json.loads((root/'DONE.json').read_text())
        if done.get('input_sha256')!=sha(args.input):raise ValueError('relabel input changed')
        return
    if (root/'pairs.jsonl').exists():raise ValueError('partial relabel output exists; preserve it and use a fresh output path')
    rows=load_rows(args.input);tok=AutoTokenizer.from_pretrained(args.model,trust_remote_code=True)
    llm=engine(args.model);count=0
    try:
        for start in range(0,len(rows),64):
            batch=[]
            for row in rows[start:start+64]:
                if row.get('base_sha256')!=BASE_SHA:raise ValueError('relabel base mismatch')
                if row.get('kind')=='repetition':
                    if reasoning_loop_pair(row):batch.append(row)
                else:append(root/'pairs.jsonl',row);count+=1
            for row in score(llm,tok,batch):append(root/'pairs.jsonl',row);count+=1
            write(root/'PROGRESS.json',dict(scored=min(start+64,len(rows)),input_rows=len(rows),pairs=count))
        write(root/'DONE.json',dict(complete=True,pairs=count,input_sha256=sha(args.input),
            selection='liquid-rare-alternatives-stable-t1-v1',base_sha256=BASE_SHA))
    finally:close_engine(llm)


def main():
    p=argparse.ArgumentParser();s=p.add_subparsers(dest='command',required=True)
    for name in ['mine','rescore','anchors','relabel']:
        q=s.add_parser(name);q.add_argument('--model',required=True);q.add_argument('--output',required=True)
        q.add_argument('--model-sha256',required=True)
        if name in ['rescore','anchors','relabel']:q.add_argument('--input',required=True)
        else:
            q.add_argument('--worker',type=int,required=True);q.add_argument('--workers',type=int,required=True)
            q.add_argument('--target',type=int,default=6000);q.add_argument('--cap',type=int,default=16384)
            q.add_argument('--input',help='Continue checkpoint-matched capped legacy generations instead of regenerating their prefixes')
    args=p.parse_args();global BASE_SHA;BASE_SHA=args.model_sha256;globals()[args.command](args)


if __name__=='__main__':main()
