"""Spark integration for Liquid4All/antidoom (Apache-2.0).

The upstream repetition detector, token-boundary refinement, FTPO objective,
reference tether and frequency regularizers are reused. This module repairs
low-temperature alternative selection, carries exact token IDs, and supplies
an unpadded FlashAttention training path with an explicitly untied output head.
Run artifacts and configuration belong outside this repository.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

BASE_SHA = None  # Supplied by the external run manifest, never inferred from a path.
TARGETS = ['q_k_v_proj', 'g_proj', 'out_proj', 'gate_proj', 'up_proj', 'down_proj', 'lm_head']
FLASH_REVISION = 'cd764f5ad1b4f77d38035319aa7a743442df5c58'


def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    with tmp.open('w') as f:
        json.dump(value, f, ensure_ascii=False, indent=2); f.write('\n'); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''): h.update(b)
    return h.hexdigest()


def fingerprint(text):
    return hashlib.sha256(' '.join(text.split()).encode()).hexdigest()


def task_fingerprint(text):
    text=' '.join(text.casefold().split()).removeprefix('question: ')
    return hashlib.sha256(text.encode()).hexdigest()


def exclude_prompts(rows,path):
    manifest=json.loads(Path(path).read_text())
    if manifest.get('normalization')!='casefold-whitespace-question-prefix-v1':
        raise ValueError('unknown prompt exclusion normalization')
    blocked=set(manifest['fingerprints'])
    return [r for r in rows if task_fingerprint(r['source_prompt']) not in blocked]


def alternatives(logprobs, rejected, *, temperature=1.0, min_p=.01, limit=20):
    """Conditional probabilities: remove the loser BEFORE stable exponentiation."""
    if temperature <= 0: raise ValueError('alternative temperature must be positive')
    items = [(int(i), float(lp)) for i, lp in logprobs.items()
             if int(i) != rejected and math.isfinite(float(lp))]
    if not items: return []
    best = max(lp for _, lp in items)
    threshold = math.log(min_p) if min_p > 0 else -math.inf
    items = [(i, lp) for i, lp in items if (lp - best) / temperature >= threshold]
    return [i for i, _ in sorted(items, key=lambda x: (-x[1], x[0]))[:limit]]


def partition(prompt):
    """Reserve a stable prompt-level holdout, shared by legacy and fresh rows."""
    return 'holdout' if int(fingerprint(prompt)[:8], 16) % 20 == 0 else 'train'


def valid_pair(row, *, vocab_size, max_length=32768):
    ids = row.get('context_token_ids', [])
    bad = row.get('rejected_token_id')
    good = row.get('chosen_token_ids', [])
    if row.get('partition') != 'train' or not ids or len(ids) + 1 > max_length: return False
    if not isinstance(bad, int) or not good or bad in good: return False
    return all(isinstance(i, int) and 0 <= i < vocab_size for i in ids + good + [bad])


def distinct_alternatives(row):
    """Do not reward a spelling/case/whitespace variant of the loop token."""
    ids=row.get('chosen_token_ids',[]);texts=row.get('multi_chosen_decoded',[])
    if len(ids)!=len(texts):raise ValueError('positive token IDs and decoded labels disagree')
    bad=row.get('rejected_decoded','').strip().casefold()
    keep=[(i,t) for i,t in zip(ids,texts) if t.strip().casefold()!=bad]
    if not keep:return None
    result=dict(row,chosen_token_ids=[i for i,_ in keep],multi_chosen_decoded=[t for _,t in keep])
    if 'chosen_logprobs' in row:
        if len(row['chosen_logprobs'])!=len(ids):raise ValueError('positive log probabilities disagree')
        result['chosen_logprobs']=[p for t,p in zip(texts,row['chosen_logprobs']) if t.strip().casefold()!=bad]
    return result


def reasoning_loop_pair(row):
    """Protect final answers and ambiguous structured/code repetitions."""
    if row.get('kind')!='repetition':return True
    context=row.get('context_with_chat_template','')
    if '<think>' not in context:return False
    thinking=context.rsplit('<think>',1)[-1]
    return '</think>' not in thinking and thinking.count('```')%2==0


def limit_closures(rows):
    budget=sum(r.get('kind')!='verified_closure' for r in rows)//4
    result=[]
    for row in rows:
        if row.get('kind')=='verified_closure':
            if budget==0:continue
            budget-=1
        result.append(row)
    return result


def limit_anchors(rows):
    budget=sum(r.get('kind')!='reference_anchor' for r in rows)//4
    result=[]
    for row in rows:
        if row.get('kind')=='reference_anchor':
            if budget==0:continue
            budget-=1
        result.append(row)
    return result


def unique_pairs(rows):
    seen = set(); prompt_count = Counter(); result = []
    for row in rows:
        key = hashlib.sha256(json.dumps([row['context_token_ids'], row['rejected_token_id']], separators=(',', ':')).encode()).hexdigest()
        prompt = row['prompt_fingerprint']
        if key in seen or prompt_count[prompt] >= 2: continue
        seen.add(key); prompt_count[prompt] += 1; result.append(row)
    return result


def load_rows(path):
    result = []
    with Path(path).open() as f:
        for line in f:
            try: result.append(json.loads(line))
            except json.JSONDecodeError: raise ValueError('training snapshot contains an incomplete JSON record')
    return result


def jsonl_snapshot(data):
    # str.splitlines() also splits U+0085/U+2028/U+2029 inside valid JSON
    # strings. JSONL records are framed by literal LF bytes only.
    return [json.loads(line) for line in data.decode('utf-8').split('\n') if line.strip()]


def untie_head(model):
    """Clone equal starting weights; the forward then actually uses lm_head."""
    import torch
    if not model.config.tie_word_embeddings: return
    source = model.get_input_embeddings().weight
    model.get_output_embeddings().weight = torch.nn.Parameter(source.detach().clone())
    model.config.tie_word_embeddings = False
    if model.get_output_embeddings().weight.data_ptr() == source.data_ptr():
        raise ValueError('output head still aliases input embedding')


def flash_attention(model):
    import sys
    import types
    from kernels import get_kernel
    module = sys.modules[type(model).__module__]
    original_attention = module.eager_attention_forward
    kernel = get_kernel('kernels-community/flash-attn2', revision=FLASH_REVISION)

    def attention(layer, query, key, value, attention_mask=None, scaling=None, dropout=0., **kwargs):
        if attention_mask is not None or query.shape[0] != 1 or query.shape[-2] != key.shape[-2]:
            raise ValueError('Flash FTPO requires a single unpadded causal sequence')
        key = module.repeat_kv(key, layer.num_key_value_groups)
        value = module.repeat_kv(value, layer.num_key_value_groups)
        window = (-1, -1) if layer.sliding_window is None else (layer.sliding_window - 1, 0)
        output = kernel.flash_attn_func(query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2),
            dropout_p=dropout, softmax_scale=scaling, causal=True, window_size=window)
        return output.transpose(1, 2), None

    module.eager_attention_forward = attention
    original_forward = model.forward

    def forward(self, *args, **kwargs):
        ids = kwargs.get('input_ids', args[0] if args else None)
        mask = kwargs.get('attention_mask')
        if ids is None or ids.shape[0] != 1: raise ValueError('unpadded microbatch must be one')
        if mask is not None and (mask.shape != ids.shape or not bool(mask.all())):
            raise ValueError('padding must be removed before the Flash forward')
        kwargs['attention_mask'] = {'full_attention': None, 'sliding_attention': None}
        kwargs['logits_to_keep'] = 1
        kwargs['use_cache'] = False
        return original_forward(*args, **kwargs)

    model.forward = types.MethodType(forward, model)
    return original_attention


def attention_contract(model):
    """Check fused full/sliding attention against an independent FP32 formula."""
    import torch
    import sys
    from types import SimpleNamespace
    module=sys.modules[type(model).__module__]
    q=torch.randn(1,8,640,256,device='cuda',dtype=torch.bfloat16)
    k=torch.randn(1,2,640,256,device='cuda',dtype=torch.bfloat16)
    v=torch.randn_like(k);pos=torch.arange(640,device='cuda')
    reports=[]
    for window in [None,512]:
        layer=SimpleNamespace(num_key_value_groups=4,sliding_window=window)
        kk=module.repeat_kv(k,4);vv=module.repeat_kv(v,4)
        allowed=pos[:,None]>=pos[None,:]
        if window:allowed &= (pos[:,None]-pos[None,:])<window
        scores=(q.float()@kk.float().transpose(-2,-1))*.0625
        scores=scores.masked_fill(~allowed,float('-inf'))
        expected=(scores.softmax(-1)@vv.float()).to(q.dtype)
        actual,_=module.eager_attention_forward(layer,q,k,v,scaling=.0625,dropout=0.)
        error=float((expected-actual).abs().max())
        if not torch.allclose(actual,expected,atol=.015625,rtol=.02):
            raise ValueError(f'FP32 attention formula mismatch, window={window}: {error}')
        reports.append(dict(window=window,max_error=error))
    return reports


def model_and_tokenizer(path, *, rank=256, qualify=False, head_only=False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model
    device = int(os.environ.get('LOCAL_RANK', '0')); torch.cuda.set_device(device)
    model = AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True, dtype=torch.bfloat16).to(device)
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    if (tok.bos_token_id, tok.eos_token_id, tok.pad_token_id) != (0, 1, 2):
        raise ValueError('Spark token contract changed')
    model.eval(); ids = (torch.arange(640, device=device)[None] % 5000) + 20
    with torch.no_grad():
        tied = model(ids, use_cache=False, logits_to_keep=1).logits.float() if qualify else None
        untie_head(model)
        untied = model(ids, use_cache=False, logits_to_keep=1).logits.float() if qualify else None
    if qualify and not torch.equal(tied, untied): raise ValueError('untying changed initial logits')
    flash_attention(model)
    if qualify:
        with torch.no_grad(): fast = model(ids).logits.float()
        kl=float((fast.softmax(-1)*(fast.log_softmax(-1)-untied.log_softmax(-1))).sum(-1).mean())
        # BF16 eager materializes rounded attention scores; Flash computes
        # their softmax in a fused kernel. Absolute final-logit tolerance is
        # not a sufficient attention contract after 28 layers.
        primitives=attention_contract(model)
        if kl>.01 or not torch.equal(fast.argmax(-1),untied.argmax(-1)):
            raise ValueError(f'base attention distribution changed: KL={kl}')
        error=dict(eager_bf16_max_logit_error=float((fast-untied).abs().max()),
                   eager_bf16_kl=kl,greedy_token_equal=True,fp32_primitive_checks=primitives)
    else: error = None
    torch.manual_seed(3407)
    model = get_peft_model(model, LoraConfig(r=rank, lora_alpha=rank//2, lora_dropout=0., bias='none',
        target_modules=['lm_head'] if head_only else TARGETS, task_type='CAUSAL_LM'))
    model.config.use_cache = False
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    if any(p.requires_grad and 'lora_' not in n for n, p in model.named_parameters()):
        raise ValueError('a base parameter became trainable')
    return model, tok, error


def trainer_class():
    from antidoom.reference_ftpo_trainer import FTPOTrainer
    from transformers import Trainer
    class FastFTPO(Trainer):
        # Recent TRL DPOTrainer assumes direct lm_head.weight projection and
        # rejects head adapters. FTPO uses the real model forward instead.
        # Keep the published objective/reference logic, using the general HF
        # driver rather than DPO's incompatible fused-logprob initialization.
        def compute_loss(self,model,inputs,return_outputs=False,**kwargs):
            self._metric_anchor=bool(inputs.pop('reference_anchor',False))
            try:return FTPOTrainer.compute_loss(self,model,inputs,return_outputs=return_outputs,**kwargs)
            finally:self._metric_anchor=False
        @contextmanager
        def _ftpo_null_ref_context(self,model):
            # Equivalent to the published no-reference-adapter branch. Its
            # original helper uses zero-argument super() tied to DPOTrainer.
            accelerator=getattr(self,'accelerator',None)
            base=accelerator.unwrap_model(model) if accelerator is not None else model
            with base.disable_adapter():yield

        def _store_ftpo_metrics(self,metrics,train_eval='train'):
            for key,value in metrics.items():
                # Healthy base anchors win by construction, so they must
                # never inflate the repair chosen-win stopping criterion.
                label='reference_'+key if getattr(self,'_metric_anchor',False) else key
                self._ftpo_stored_metrics[train_eval][label].append(float(value.detach().float().mean()))

        def __init__(self,model,ref_model,train_dataset,processing_class,args):
            self.ref_model=ref_model;self.is_peft_model=True
            self.ftpo_max_length=train_dataset.max_seq_length
            self.ftpo_pad_token_id=processing_class.pad_token_id
            self._ftpo_stored_metrics={'train':defaultdict(list),'eval':defaultdict(list)}
            super().__init__(model=model,train_dataset=train_dataset,processing_class=processing_class,
                args=args,data_collator=self.ftpo_collator)

        def log(self,logs,*args,**kwargs):
            split='train' if self.model.training else 'eval'
            stored=self._ftpo_stored_metrics[split]
            for key,values in stored.items():
                if values:logs[key]=sum(values)/len(values)
            stored.clear()
            return super().log(logs,*args,**kwargs)

        def ftpo_collator(self, features):
            import torch
            if len(features) != 1: raise ValueError('microbatch=1 preserves exact unpadded attention')
            f = features[0]; ids = torch.tensor([f['prompt_ids']], dtype=torch.long)
            if ids.shape[1] + 1 > self.ftpo_max_length: raise ValueError('overlength pair; no truncation allowed')
            chosen = torch.tensor([f['chosen_ids']], dtype=torch.long)
            return dict(prompt_ids=ids, attention_mask=torch.ones_like(ids, dtype=torch.bool),
                rejected_token_id=torch.tensor([f['rejected_token_id']]), chosen_ids=chosen,
                chosen_mask=torch.ones_like(chosen, dtype=torch.bool),reference_anchor=f.get('reference_anchor',False))
    return FastFTPO


def dataset(rows, tok, max_examples, max_length):
    from datasets import Dataset
    from antidoom.ftpo_data import sample_rows, _regularise_chosen_examples, normalise_chosen_key
    ambiguous=sum(not reasoning_loop_pair(r) for r in rows)
    cleaned=[distinct_alternatives(r) for r in rows if reasoning_loop_pair(r)]
    rows = unique_pairs([r for r in cleaned if r is not None and valid_pair(r, vocab_size=len(tok), max_length=max_length)])
    # A global preference for closing must not dominate localized loop repair.
    rows=limit_anchors(limit_closures(rows))
    if len(rows) < 64: raise ValueError('too few valid unique training pairs')
    pool_count=len(rows)
    anchors=[r for r in rows if r.get('kind')=='reference_anchor']
    rows=[r for r in rows if r.get('kind')!='reference_anchor']
    # Upstream rejected-token normalization needs selection slack: asking
    # for every row makes its fallback return the original frequencies.
    # Keep 80% before source balancing; this is selection, not duplication.
    policy_budget=int(max_examples*.8) if anchors else max_examples
    keep = min(policy_budget, max(64,int(len(rows)*.8)))
    rows = sample_rows(rows, max_train_examples=keep, rejected_strength=.3, min_chosen_tokens=1,
                       seed=3407, source_balance_mode='sqrt')
    # Source/loser downsampling can change the mixture, so enforce the same
    # safety bound again on the actual optimizer examples.
    rows=limit_closures(rows)
    examples = [dict(prompt_ids=r['context_token_ids'], rejected_token_id=r['rejected_token_id'],
        chosen_ids=r['chosen_token_ids'], chosen_keys=[normalise_chosen_key(s) for s in r['multi_chosen_decoded']]) for r in rows]
    metadata={(tuple(r['context_token_ids']),r['rejected_token_id']):r for r in rows}
    examples = _regularise_chosen_examples(examples, .5, Counter())
    rows=[metadata[(tuple(e['prompt_ids']),e['rejected_token_id'])] for e in examples]
    rows=limit_closures(rows)
    allowed={(tuple(r['context_token_ids']),r['rejected_token_id']) for r in rows}
    examples=[dict(e,reference_anchor=False) for e in examples if (tuple(e['prompt_ids']),e['rejected_token_id']) in allowed]
    # Preservation anchors are not new positive-token training targets and
    # must not be stripped just because many naturally finished with EOS.
    # Their preference term starts inactive; reference metrics are separate.
    anchors=anchors[:min(len(rows)//4,max_examples-len(examples))]
    for row in anchors:
        examples.append(dict(prompt_ids=row['context_token_ids'],rejected_token_id=row['rejected_token_id'],
            chosen_ids=row['chosen_token_ids'],reference_anchor=True))
    rows+=anchors
    data=Dataset.from_list(examples)
    data.max_seq_length=max_length
    return data, dict(valid_pool=pool_count, sampled_rows=len(rows), train_examples=len(examples), max_length=max_length,
                           excluded_ambiguous_loop_rows=ambiguous,
                           train_kinds=dict(Counter(r.get('kind','unknown') for r in rows)),
                           train_sources=dict(Counter(r.get('source_task','unknown') for r in rows)),
                           mean_prefix_tokens=sum(len(x['prompt_ids']) for x in examples)/max(1,len(examples)))


def qualify(args):
    import torch
    if sha(Path(args.model)/'model.safetensors')!=BASE_SHA:raise ValueError('wrong base weights')
    cls = trainer_class(); model, tok, error = model_and_tokenizer(args.model, qualify=True,rank=args.rank,head_only=args.head_only)
    ids = (torch.arange(args.length, device='cuda')[None] % 5000) + 20
    model.eval()
    with torch.no_grad(): scores = model(input_ids=ids).logits[0, -1].float(); top = scores.topk(3).indices.tolist()
    model.train(); model.zero_grad(set_to_none=True)
    t = object.__new__(cls); t.ref_model=None; t.accelerator=None; t.is_peft_model=True
    t.ftpo_pad_token_id=tok.pad_token_id; t.ftpo_max_length=32768
    t._ftpo_stored_metrics={'train':defaultdict(list), 'eval':defaultdict(list)}
    batch=t.ftpo_collator([dict(prompt_ids=ids[0].tolist(), rejected_token_id=top[0], chosen_ids=top[1:])])
    torch.cuda.reset_peak_memory_stats(); start=time.monotonic()
    loss=t.compute_loss(model,batch); loss.backward(); torch.cuda.synchronize()
    head=[p.grad for n,p in model.named_parameters() if 'lm_head.lora_B' in n]
    if not head or not all(g is not None and bool(g.abs().sum()>0) for g in head):
        raise ValueError('head adapter did not receive gradients')
    if not bool(torch.isfinite(loss)) or not all(bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.grad is not None):
        raise ValueError('nonfinite full-length loss/gradient')
    model.zero_grad(set_to_none=True)
    t._ftpo_stored_metrics={'train':defaultdict(list),'eval':defaultdict(list)}
    anchor=t.ftpo_collator([dict(prompt_ids=ids[0].tolist(),rejected_token_id=int(scores.argmin()),
        chosen_ids=[int(scores.argmax())],reference_anchor=True)])
    anchor_loss=t.compute_loss(model,anchor)
    if float(anchor_loss.detach())!=0. or 'chosen_win' in t._ftpo_stored_metrics['train']:
        raise ValueError('preservation anchor changes initial preference or inflates chosen-win')
    report=dict(qualified=True, prefix_tokens=args.length, loss=float(loss.detach()), head_gradients_nonzero=True,
        initial_reference_anchor_loss=float(anchor_loss.detach()),reference_anchor_excluded_from_stopping=True,
        initial_untying_logit_error=0., attention_evidence=error, seconds=time.monotonic()-start,
        peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30, reference='adapter disabled',
        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
    write(args.output,report); print(json.dumps(report),flush=True)


def train(args):
    import torch
    from transformers import TrainingArguments
    from antidoom.reference_ftpo_trainer import ThresholdStop
    rows=load_rows(args.data)
    exclusion=Path(args.exclusion_hashes) if args.exclusion_hashes else Path(args.data).with_suffix('.exclude.json')
    excluded=0
    if exclusion.exists():
        count=len(rows);rows=exclude_prompts(rows,exclusion);excluded=count-len(rows)
    if sha(Path(args.model)/'model.safetensors')!=BASE_SHA:raise ValueError('wrong base weights')
    if any(r.get('base_sha256')!=BASE_SHA for r in rows): raise ValueError('pair/model identity mismatch')
    model,tok,_=model_and_tokenizer(args.model,rank=args.rank,head_only=args.head_only)
    data,info=dataset(rows,tok,args.examples,args.length)
    world=int(os.environ.get('WORLD_SIZE','1'))
    accumulation=max(1,16//world)
    config=TrainingArguments(output_dir=str(Path(args.output)/'checkpoints'),
        per_device_train_batch_size=1,gradient_accumulation_steps=accumulation,
        num_train_epochs=1,learning_rate=args.lr,warmup_steps=max(1,math.ceil(math.ceil(len(data)/(world*accumulation))*.1)),bf16=True,optim='adamw_torch',
        weight_decay=.01,logging_steps=1,save_steps=25,save_total_limit=2,report_to=[],
        ddp_find_unused_parameters=False,gradient_checkpointing=True,
        gradient_checkpointing_kwargs={'use_reentrant':False},remove_unused_columns=False,
        max_grad_norm=2.5,lr_scheduler_type='linear',seed=3407)
    trainer=trainer_class()(model=model,ref_model=None,train_dataset=data,processing_class=tok,args=config)
    trainer.model_accepts_loss_kwargs=False
    trainer.lambda_mse=.4;trainer.lambda_mse_target=.05;trainer.tau_mse_target=.5;trainer.clip_epsilon_logits=2.
    trainer.add_callback(ThresholdStop('chosen_win',args.stop_win,True))
    if trainer.is_world_process_zero():
        write(Path(args.output)/'TRAINING.json',dict(**info,world_size=world,effective_batch=world*accumulation,
            base_sha256=BASE_SHA,data_sha256=sha(args.data),learning_rate=args.lr,early_stopping_chosen_win=args.stop_win,
            exclusion_sha256=sha(exclusion) if exclusion.exists() else None,excluded_prompt_rows=excluded,
            adapter_rank=args.rank,head_only=args.head_only,
            head_untied=True,last_logits_only=True,prompt_truncation=False,gradient_checkpointing=True))
    trainer.train(); trainer.accelerator.wait_for_everyone()
    if trainer.is_world_process_zero():
        out=Path(args.output); base=trainer.accelerator.unwrap_model(trainer.model)
        base.save_pretrained(out/'adapter');tok.save_pretrained(out/'adapter')
        export_model(base,tok,args,trainer.state.global_step)
    trainer.accelerator.wait_for_everyone()


def export_model(base,tok,args,steps):
    import torch
    from transformers import GenerationConfig
    out=Path(args.output)
    base.eval(); probe=torch.tensor([[0,20,21,22,23]],device=next(base.parameters()).device)
    with torch.no_grad(): before=base(input_ids=probe).logits.float()
    embedding_before=base.get_input_embeddings().weight.detach().clone()
    merged=base.merge_and_unload(safe_merge=True);merged.eval()
    with torch.no_grad(): after=merged(input_ids=probe).logits.float()
    err=float((before-after).abs().max())
    if not bool(torch.isfinite(after).all()) or not bool(torch.isfinite(before).all()):
        raise ValueError('nonfinite merged logits')
    merge_kl=float((before.softmax(-1)*(before.log_softmax(-1)-after.log_softmax(-1))).sum(-1).mean())
    top=before[0,-1].topk(2)
    greedy_equal=bool(torch.equal(before.argmax(-1),after.argmax(-1)))
    # A BF16 merged GEMM and an unmerged BF16 base+LoRA pair round at
    # different stages. Verify distribution and a decisive greedy margin;
    # absolute logit error alone incorrectly rejects normal merge rounding.
    if merge_kl>.01 or (not greedy_equal and float(top.values[0]-top.values[1])>.5):
        raise ValueError(f'adapter/merged distribution mismatch KL={merge_kl}, max_error={err}')
    if not torch.equal(embedding_before,merged.get_input_embeddings().weight):
        raise ValueError('merging altered the frozen input embedding')
    del embedding_before
    if merged.config.tie_word_embeddings:raise ValueError('export would restore tied head')
    merged.config.use_cache=True
    # The input checkpoint carries temperature=0/top_k=1 with sampling
    # disabled. New Transformers rejects that legacy generation config.
    # Export neutral greedy defaults; all evaluation sampling is explicit.
    merged.generation_config=GenerationConfig(bos_token_id=tok.bos_token_id,
        eos_token_id=tok.eos_token_id,pad_token_id=tok.pad_token_id,do_sample=False,use_cache=True)
    merged.save_pretrained(out/'model',safe_serialization=True);tok.save_pretrained(out/'model')
    from safetensors import safe_open
    keys=[]
    for f in (out/'model').glob('*.safetensors'):
        with safe_open(f,framework='pt',device='cpu') as sf:keys.extend(sf.keys())
    if 'lm_head.weight' not in keys:raise ValueError('export omitted untied head')
    write(out/'DONE.json',dict(complete=True,steps=steps,merge_max_logit_error=err,
        merge_kl=merge_kl,merge_greedy_equal=greedy_equal,
        head_untied=True,input_embedding_unchanged_by_merge=True,production_ready=False,
        requires_heldout_gate=True,model_sha256=sha(out/'model/model.safetensors')))

def export(args):
    """Resume export from durable adapter weights without repeating updates."""
    from peft.utils.save_and_load import load_peft_weights,set_peft_model_state_dict
    from peft import LoraConfig
    if sha(Path(args.model)/'model.safetensors')!=BASE_SHA:raise ValueError('wrong base weights')
    config=LoraConfig.from_pretrained(Path(args.output)/'adapter')
    model,tok,_=model_and_tokenizer(args.model,rank=config.r,head_only=set(config.target_modules)=={'lm_head'})
    result=set_peft_model_state_dict(model,load_peft_weights(Path(args.output)/'adapter',device='cpu'))
    if result.unexpected_keys:raise ValueError('unexpected adapter state keys')
    if any('lora_' in key for key in result.missing_keys):raise ValueError('incomplete adapter weights')
    from transformers.trainer_callback import TrainerState
    checkpoints=sorted((Path(args.output)/'checkpoints').glob('checkpoint-*'),key=lambda p:int(p.name.split('-')[-1]))
    steps=TrainerState.load_from_json(str(checkpoints[-1]/'trainer_state.json')).global_step if checkpoints else 0
    export_model(model,tok,args,steps)


def main():
    p=argparse.ArgumentParser();sp=p.add_subparsers(dest='command',required=True)
    q=sp.add_parser('qualify');q.add_argument('--model',required=True);q.add_argument('--length',type=int,default=16384);q.add_argument('--output',required=True)
    q.add_argument('--model-sha256',required=True)
    q.add_argument('--rank',type=int,default=256);q.add_argument('--head-only',action='store_true')
    t=sp.add_parser('train');t.add_argument('--model',required=True);t.add_argument('--data',required=True);t.add_argument('--output',required=True)
    t.add_argument('--model-sha256',required=True)
    t.add_argument('--examples',type=int,default=12000);t.add_argument('--length',type=int,default=32768)
    t.add_argument('--lr',type=float,default=1.5e-5);t.add_argument('--stop-win',type=float,default=.35)
    t.add_argument('--exclusion-hashes',help='Optional prompt-only hash manifest; defaults to a .exclude.json companion of the data file')
    t.add_argument('--rank',type=int,default=256);t.add_argument('--head-only',action='store_true')
    e=sp.add_parser('export');e.add_argument('--model',required=True);e.add_argument('--model-sha256',required=True);e.add_argument('--output',required=True)
    a=p.parse_args();global BASE_SHA;BASE_SHA=a.model_sha256;globals()[a.command](a)


if __name__=='__main__':main()
