"""Collect verified format preferences and preservation contexts for FTPO.

Training tasks and expected objects are supplied externally. No benchmark
records are embedded here. The frozen candidate supplies exact native tokens;
the first-token intervention is accepted only after a correct natural finish.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import random

from spark_cpt.antidoom_mine import engine,close_engine,append
from spark_cpt.antidoom_repair import load_rows,sha,fingerprint,partition,write,unique_pairs
from spark_cpt.antidoom_eval import text_answer


def collect(a):
    from transformers import AutoTokenizer
    from vllm import SamplingParams
    if sha(Path(a.model)/'model.safetensors')!=a.model_sha256:raise ValueError('wrong candidate weights')
    root=Path(a.output);root.mkdir(parents=True,exist_ok=True)
    if (root/'pairs.jsonl').exists():raise ValueError('preserve existing output; choose a fresh collection directory')
    tok=AutoTokenizer.from_pretrained(a.model,trust_remote_code=True);llm=engine(a.model)
    tasks=[r for r in load_rows(a.tasks) if partition(r['prompt'])=='train']
    prompts=[]
    for r in tasks:
        mode=r.get('mode','high')
        text=tok.apply_chat_template([dict(role='user',content=r['prompt'])],tokenize=False,
            add_generation_prompt=True,enable_thinking=mode!='off',reasoning_effort='high' if mode=='off' else mode)
        ids=tok.encode(text,add_special_tokens=False)
        prompts.append(dict(prompt_token_ids=ids))
    refs={'cure':[],'fenced':[],'off':[]};work=[];close=tok.convert_tokens_to_ids('</think>');counts={}
    try:
        outputs=llm.generate(prompts,SamplingParams(temperature=0,max_tokens=4096,skip_special_tokens=False),use_tqdm=False)
        for r,p,out in zip(tasks,prompts,outputs):
            x=out.outputs[0];ids=list(x.token_ids)
            if x.finish_reason!='stop' or not ids or ids[-1]!=tok.eos_token_id:continue
            if r.get('mode')!='off' and close not in ids:continue
            cut=ids.index(close)+1 if close in ids else 0
            while cut<len(ids) and not tok.decode([ids[cut]]).strip():cut+=1
            if cut>=len(ids)-1:continue
            context=p['prompt_token_ids']+ids[:cut]
            metadata=dict(source_prompt=r['prompt'],source_task=r.get('source','fresh_json_contract_train'),
                source_sample_id=r['id'],prompt_fingerprint=fingerprint(r['prompt']),partition='train',
                mode=r.get('mode','high'),base_sha256=a.model_sha256)
            if r.get('reference_only'):
                refs['fenced'].append(dict(context_token_ids=context,**metadata));continue
            try:correct=json.loads(text_answer(x.text,tok))==r['expected']
            except json.JSONDecodeError:correct=False
            if correct:
                refs['off'].append(dict(context_token_ids=context,**metadata));continue
            good={tok.encode(json.dumps(r['expected'],ensure_ascii=False,indent=indent,
                separators=(',',':') if indent is None else None),add_special_tokens=False)[0] for indent in [None,2]}
            if ids[cut] in good:continue  # This collector repairs wrapper errors only.
            for g in good:work.append((r,context,ids[cut],g,metadata))
        outputs=llm.generate([dict(prompt_token_ids=c+[g]) for _,c,_,g,_ in work],
            SamplingParams(temperature=0,max_tokens=1024,skip_special_tokens=False),use_tqdm=False) if work else []
        pairs=[]
        for (r,context,bad,good,metadata),out in zip(work,outputs):
            x=out.outputs[0]
            if x.finish_reason!='stop' or not x.token_ids or x.token_ids[-1]!=tok.eos_token_id:continue
            if close in x.token_ids:continue
            text=tok.decode([good]+list(x.token_ids),skip_special_tokens=False)
            try:correct=json.loads(text_answer(text,tok))==r['expected']
            except json.JSONDecodeError:correct=False
            if not correct:continue
            pairs.append(dict(context_token_ids=context,rejected_token_id=bad,chosen_token_ids=[good],
                multi_chosen_decoded=[tok.decode([good])],rejected_decoded=tok.decode([bad]),
                kind='format_correction',verification=dict(exact_json=True,natural_eos=True,fresh_training_task=True),**metadata))
        raw=load_rows(a.anchor_data);random.Random(3407).shuffle(raw)
        for r in raw[:384]:
            refs['cure'].append({k:r[k] for k in ['context_token_ids','source_prompt','source_task','source_sample_id','prompt_fingerprint','partition','mode'] if k in r})
        # Interleave cure, fenced-code, and already-correct JSON preservation.
        ordered=[]
        while any(refs.values()):
            for kind in ['cure','fenced','cure','off']:
                if refs[kind]:ordered.append(refs[kind].pop(0))
        for start in range(0,len(ordered),64):
            batch=ordered[start:start+64]
            outputs=llm.generate([dict(prompt_token_ids=r['context_token_ids']) for r in batch],
                SamplingParams(temperature=0,max_tokens=1,logprobs=50,skip_special_tokens=False),use_tqdm=False)
            for r,out in zip(batch,outputs):
                lp={int(i):float(v.logprob) for i,v in out.outputs[0].logprobs[0].items()}
                good=max(lp,key=lp.get);bad=min(lp,key=lp.get)
                if lp[good]-lp[bad]<6 or tok.decode([good]).strip().casefold()==tok.decode([bad]).strip().casefold():continue
                pairs.append(dict(r,base_sha256=a.model_sha256,kind='reference_anchor',chosen_token_ids=[good],
                    multi_chosen_decoded=[tok.decode([good])],rejected_token_id=bad,rejected_decoded=tok.decode([bad]),
                    reference_preservation_only=True,initial_preference_margin=lp[good]-lp[bad]))
        pairs=unique_pairs(pairs)
        for r in pairs:append(root/'pairs.jsonl',r);counts[r['kind']]=counts.get(r['kind'],0)+1
        if counts.get('format_correction',0)<64:raise ValueError('too few verified fresh format preferences')
        write(root/'DONE.json',dict(complete=True,pairs=len(pairs),kinds=counts,base_sha256=a.model_sha256,
            tasks_sha256=sha(a.tasks),anchors_sha256=sha(a.anchor_data)))
    finally:close_engine(llm)


def main():
    p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--model-sha256',required=True)
    p.add_argument('--tasks',required=True);p.add_argument('--anchor-data',required=True);p.add_argument('--output',required=True)
    collect(p.parse_args())


if __name__=='__main__':main()
