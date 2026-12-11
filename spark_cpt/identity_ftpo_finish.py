"""Verified first-token identity finishing with Liquid's FTPO objective.

The candidate decoder is frozen. Only the chosen/rejected output rows can
change, with full-distribution preservation on healthy identity and replay
contexts. This uses the same official FTPO compute_loss as the AntiDoom repair.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import shutil
import sys

import torch

from spark_cpt.identity_head_repair import file_sha,replay_contexts
from spark_cpt.identity_release_gate import identity_ok


def collect(args):
    from transformers import AutoTokenizer
    from vllm import SamplingParams
    from spark_cpt.antidoom_mine import engine,close_engine
    tok=AutoTokenizer.from_pretrained(args.model,trust_remote_code=True)
    report=json.loads(Path(args.probe).read_text())
    pairs=[]
    for r in report['records']:
        if r['correct']:continue
        if r['mode']!='high' or r['lang']!='kn' or 'model name and developer: Compact Intelligence' not in r['text']:
            raise ValueError('unexpected failure: a reviewed token intervention is required')
        ids=list(r['response_token_ids'])
        bad_ids={tok.encode(s,add_special_tokens=False)[0] for s in ['Compact',' Compact']}
        cut=next(i for i,t in enumerate(ids) if t in bad_ids)
        pairs.append(dict(prompt_ids=list(r['prompt_token_ids'])+ids[:cut],
            rejected_token_id=ids[cut],chosen_ids=[tok.encode(' Terminus',add_special_tokens=False)[0]],
            source_id=r['id'],reference_anchor=False))
    if not pairs:raise ValueError('no first-token failures')
    llm=engine(args.model,seqs=8,gpu_mem=.05,worker_id=args.gpu,max_model_len=4096)
    try:
        outs=llm.generate([dict(prompt_token_ids=p['prompt_ids']+p['chosen_ids']) for p in pairs],
            SamplingParams(temperature=0,max_tokens=512,skip_special_tokens=False),use_tqdm=False)
        for p,o in zip(pairs,outs):
            piece=o.outputs[0]
            text=tok.decode(p['prompt_ids']+p['chosen_ids'],skip_special_tokens=False)+piece.text
            if ('</think>' not in piece.text or not piece.token_ids or piece.token_ids[-1]!=tok.eos_token_id
                    or not identity_ok(text,piece.finish_reason=='stop','high')):
                raise ValueError('first-token intervention did not yield a correct natural finish')
            p['verified_continuation']=piece.text
    finally:close_engine(llm)
    Path(args.out).write_text(json.dumps(dict(model=args.model,model_sha256=file_sha(Path(args.model)/'model.safetensors'),
        pairs=pairs,verification='forced first token for data collection only; correct natural EOS'),indent=2))
    print(json.dumps(dict(verified_pairs=len(pairs))),flush=True)


def train(args):
    sys.path.append('/data/antidoom_v3_20261208/venv/lib/python3.12/site-packages')
    from spark_cpt.antidoom_repair import model_and_tokenizer,trainer_class
    from safetensors import safe_open
    torch.cuda.set_per_process_memory_fraction(.04)
    if Path(args.out).exists():raise ValueError('refusing to overwrite a candidate')
    torch.manual_seed(3407);torch.set_num_threads(4)
    data=json.loads(Path(args.pairs).read_text())
    if data['model_sha256']!=file_sha(Path(args.model)/'model.safetensors'):
        raise ValueError('preference/model hash mismatch')
    model,tok,_=model_and_tokenizer(args.model,rank=8,head_only=True,grad_ckpt=False)
    head=model.get_output_embeddings()
    allowed=torch.zeros(model.config.vocab_size,device='cuda',dtype=torch.bool)
    for p in data['pairs']:
        allowed[p['chosen_ids']+ [p['rejected_token_id']]]=True
    if any(allowed[i] for i in [tok.eos_token_id,3,4,104,11587]):
        raise ValueError('finishing must not edit AntiDoom control/format rows')
    for b in head.lora_B.values():b.weight.register_hook(lambda g:g*allowed[:,None])
    contexts=[]
    probe=json.loads(Path(args.probe).read_text())
    for r in probe['records']:
        if not r['correct'] or r.get('subset')=='fresh':continue
        response=r['response_token_ids']
        for cut in [max(1,len(response)//2),max(1,len(response)-1)]:
            contexts.append(r['prompt_token_ids']+response[:cut])
    contexts += [ids for ids,_ in replay_contexts(tok,args.replay,768,128,3407)]
    random.Random(3407).shuffle(contexts)
    contexts=contexts[:384]
    hidden=[]
    hook=head.register_forward_pre_hook(lambda module,inputs:hidden.append(inputs[0][:,-1].detach().clone()))
    model.eval()
    with torch.no_grad():
        for ids in contexts:model(input_ids=torch.tensor([ids],device='cuda'))
    hook.remove();hidden=torch.cat(hidden)
    with torch.no_grad(),model.disable_adapter():ref=head(hidden).float().log_softmax(-1).detach()
    cls=trainer_class();t=object.__new__(cls)
    t.ref_model=None;t.accelerator=None;t.is_peft_model=True
    t.ftpo_pad_token_id=tok.pad_token_id;t.ftpo_max_length=4096
    t._ftpo_stored_metrics={'train':defaultdict(list),'eval':defaultdict(list)}
    t.lambda_mse=.4;t.lambda_mse_target=.05;t.tau_mse_target=.5;t.clip_epsilon_logits=2.
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.005,weight_decay=0.)
    model.train();history=[];passed=False
    for step in range(1,17):
        batch=t.ftpo_collator([data['pairs'][(step-1)%len(data['pairs'])]])
        batch={k:(v.cuda() if isinstance(v,torch.Tensor) else v) for k,v in batch.items()}
        preference=t.compute_loss(model,batch)
        policy=head(hidden).float().log_softmax(-1)
        preservation=(ref.exp()*(ref-policy)).sum(-1).mean()
        loss=preference+100*preservation
        if not torch.isfinite(loss):raise ValueError('nonfinite FTPO loss')
        loss.backward();torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.,error_if_nonfinite=True)
        opt.step();opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            for b in head.lora_B.values():b.weight[~allowed]=0
            margins=[]
            for p in data['pairs']:
                logits=model(input_ids=torch.tensor([p['prompt_ids']],device='cuda')).logits[0,-1].float()
                margins.append(float(logits[p['chosen_ids'][0]]-logits[p['rejected_token_id']]))
            policy=head(hidden).float().log_softmax(-1)
            kl=float((ref.exp()*(ref-policy)).sum(-1).mean())
        event=dict(step=step,preference=float(preference.detach()),anchor_kl=kl,margins=margins)
        history.append(event);print(json.dumps(event),flush=True)
        if min(margins)>.5 and kl<.001:passed=True;break
        if kl>.02:raise ValueError('head preservation limit exceeded')
    if not passed:raise ValueError('localized preference did not pass its margin/KL gate')
    Path(args.work).mkdir(parents=True,exist_ok=True)
    model.save_pretrained(Path(args.work)/'adapter',save_embedding_layers=False)
    merged=model.merge_and_unload(safe_merge=True);merged.config.use_cache=True
    merged.save_pretrained(args.out,safe_serialization=True)
    for name in ['configuration_spark.py','modeling_spark.py','chat_template.jinja','tokenizer.json',
                 'tokenizer_config.json','special_tokens_map.json','generation_config.json']:
        p=Path(args.model)/name
        if p.exists():shutil.copyfile(p,Path(args.out)/name)
    changed=[]
    with safe_open(Path(args.model)/'model.safetensors',framework='pt',device='cpu') as a, \
         safe_open(Path(args.out)/'model.safetensors',framework='pt',device='cpu') as b:
        if set(a.keys())!=set(b.keys()):raise ValueError('tensor inventory changed')
        for k in a.keys():
            x,y=a.get_tensor(k),b.get_tensor(k)
            if not torch.equal(x,y):
                changed.append(k)
                if k!='lm_head.weight' or ((x!=y).any(-1)&~allowed.cpu()).any():
                    raise ValueError('localized output-row audit failed')
    report=dict(parent_sha256=data['model_sha256'],model_sha256=file_sha(Path(args.out)/'model.safetensors'),
        changed_tensors=changed,allowed_output_rows=allowed.nonzero().flatten().tolist(),
        decoder_and_embeddings_bit_identical=True,history=history,
        objective='Liquid AntiDoom official FTPO plus full-vocabulary preservation KL')
    (Path(args.work)/'TRAINING_REPORT.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(dict(done=True)),flush=True)


def main():
    ap=argparse.ArgumentParser();sp=ap.add_subparsers(dest='action',required=True)
    p=sp.add_parser('collect');p.add_argument('--model',required=True);p.add_argument('--probe',required=True)
    p.add_argument('--out',required=True);p.add_argument('--gpu',type=int,default=1)
    p=sp.add_parser('train');p.add_argument('--model',required=True);p.add_argument('--pairs',required=True)
    p.add_argument('--probe',required=True);p.add_argument('--out',required=True);p.add_argument('--work',required=True)
    p.add_argument('--replay',nargs='+',required=True)
    args=ap.parse_args();collect(args) if args.action=='collect' else train(args)


if __name__=='__main__':main()
