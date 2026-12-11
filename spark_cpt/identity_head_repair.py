"""Preservation-first identity repair using a sparse PEFT output-head adapter.

The decoder and input embeddings never train. Cache their exact hidden states,
then train the existing PEFT LoRA implementation on identity CE and frozen-head
replay KL. Only vocabulary rows present in identity answers may change; control
tokens are protected. Save an independent merged candidate and tensor audit.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import shutil
import time

import torch
import torch.nn.functional as F

from spark_cpt.identity_objectives import supervised_row
from spark_cpt.identity_sft import IDENTITY

BRAND_TEXT = [
    'Terminus', 'Compact Intelligence', 'टर्मिनस', 'कॉम्पैक्ट इंटेलिजेंस',
    'कॉम्पॅक्ट इंटेलिजेंस', 'টার্মিনাস', 'কম্প্যাক্ট ইন্টেলিজেন্স',
    'டெர்மினஸ்', 'காம்பாக்ட் இன்டெலிஜென்ஸ்', 'టెర్మినస్', 'కాంపాక్ట్ ఇంటెలిజెన్స్',
    'ટર્મિનસ', 'કૉમ્પેક્ટ ઇન્ટેલિજન્સ', 'ಟರ್ಮಿನಸ್', 'ಕಾಂಪ್ಯಾಕ್ಟ್ ಇಂಟೆಲಿಜೆನ್ಸ್',
]


def identity_pairs():
    # Identity only: do not teach generic capability descriptions or shortcut
    # answers, and do not rewrite statements about pretraining provenance.
    pairs = [(lang, *items[i]) for lang, items in IDENTITY.items() for i in (0, 1, 3, 4)]
    pairs += [('en', q, "I'm Terminus 1, developed by Compact Intelligence.") for q in (
        'What model are you?', 'Tell me your model name.',
        'Which company developed this assistant?', 'Are you ChatGPT?')]
    return pairs


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def replay_contexts(tokenizer, paths, max_len, limit, seed):
    """Retain true prompt modes. Truncation is a context, never a false EOS."""
    pools = {}
    for path in paths:
        source_thinking = 'thinking' in Path(path).name
        for line in Path(path).read_text(encoding='utf-8').split('\n'):
            if not line.strip():
                continue
            r = json.loads(line)
            mode = r.get('thinking', r.get('mode', source_thinking))
            thinking = mode is True or mode in ('high', 'low', 'on', 'thinking')
            response = r.get('response', '')
            if not r.get('prompt') or not response:
                continue
            # Old files omit finish metadata. An unclosed thought is not a
            # healthy trajectory to preserve in the repair reference set.
            if thinking and '</think>' not in response:
                continue
            if not thinking and '</think>' in response:
                continue
            rendered = tokenizer.apply_chat_template(
                [{'role': 'user', 'content': r['prompt']}], tokenize=False,
                add_generation_prompt=True, enable_thinking=thinking,
                reasoning_effort='high')
            pids = tokenizer.encode(rendered, add_special_tokens=False)
            if len(pids) >= max_len - 2:
                continue
            ids = tokenizer.encode(rendered + response, add_special_tokens=False)[:max_len]
            key = (r.get('lang', 'en'), r.get('domain', 'unknown'), thinking)
            pools.setdefault(key, []).append((ids, len(pids)))
    rng = random.Random(seed)
    for pool in pools.values():
        rng.shuffle(pool)
    selected = []
    while pools and len(selected) < limit:
        for key in list(pools):
            selected.append(pools[key].pop())
            if not pools[key]:
                del pools[key]
            if len(selected) >= limit:
                break
    return selected


@torch.inference_mode()
def cache_hidden(decoder, ids, positions, device):
    x = torch.tensor([ids], device=device)
    out = decoder(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False)
    return out.last_hidden_state[0, positions].detach().cpu().clone()


def sparse_rows(head, permitted):
    """Keep all disallowed B rows exactly zero, including structural tokens."""
    with torch.no_grad():
        for b in head.lora_B.values():
            b.weight[~permitted] = 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--work', required=True)
    ap.add_argument('--replay', nargs='+', required=True)
    ap.add_argument('--steps', type=int, default=320)
    ap.add_argument('--rank', type=int, default=16)
    ap.add_argument('--lr', type=float, default=0.001)
    ap.add_argument('--kl-weight', type=float, default=5.0)
    ap.add_argument('--identity-tokens', type=int, default=256)
    ap.add_argument('--replay-tokens', type=int, default=256)
    ap.add_argument('--replay-contexts', type=int, default=512)
    ap.add_argument('--context-length', type=int, default=1536)
    ap.add_argument('--seed', type=int, default=1701)
    ap.add_argument('--memory-fraction', type=float, default=0.20)
    args = ap.parse_args()
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from safetensors import safe_open

    started = time.time()
    work, output = Path(args.work), Path(args.out)
    work.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise ValueError('refusing to overwrite an existing model')
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device('cuda')
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, trust_remote_code=True, dtype=torch.bfloat16,
        device_map={'': device}, attn_implementation='eager')
    if model.config.tie_word_embeddings:
        raise ValueError('head repair requires the already-untied repaired checkpoint')
    model.config.use_cache = False
    model.eval()
    model.requires_grad_(False)
    model = get_peft_model(model, LoraConfig(
        r=args.rank, lora_alpha=args.rank, lora_dropout=0.0, bias='none',
        target_modules=['lm_head'], task_type='CAUSAL_LM'))
    head = model.get_output_embeddings()
    decoder = model.get_base_model().get_decoder()
    if any(p.requires_grad and 'lora_' not in n for n, p in model.named_parameters()):
        raise ValueError('non-adapter parameter became trainable')
    pairs = identity_pairs()
    ih, iy, counts = [], [], Counter()
    for lang, prompt, answer in pairs:
        for thinking in (False, True):
            row = supervised_row(tok, prompt, answer, 512, thinking=thinking)
            if row is None:
                raise ValueError(f'identity example exceeds length: {lang}')
            start, end = row['loss_spans'][0]
            ih.append(cache_hidden(decoder, row['ids'], list(range(start-1, end-1)), device))
            iy.extend(row['ids'][start:end])
            counts[f'{lang}:{thinking}'] += 1
    ih = torch.cat(ih)
    iy = torch.tensor(iy)
    permitted = torch.zeros(model.config.vocab_size, dtype=torch.bool, device=device)
    brand_ids = {i for text in BRAND_TEXT for prefix in ('', ' ')
                 for i in tok.encode(prefix+text, add_special_tokens=False)}
    permitted[list(brand_ids)] = True
    protected = set(tok.all_special_ids)
    for text in ['<think>', '</think>', '<tool_call>', '</tool_call>', '{', '}', '```']:
        protected.update(tok.encode(text, add_special_tokens=False))
    # A model name includes a version number. It must not raise the prior on
    # that numeral in arithmetic or on answer letters in multiple choice.
    for text in '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz':
        for prefix in ('', ' '):
            protected.update(tok.encode(prefix+text,add_special_tokens=False))
    permitted[list(protected)] = False
    if not permitted.any():
        raise ValueError('no identity vocabulary rows remain')
    for b in head.lora_B.values():
        b.weight.register_hook(lambda grad: grad * permitted[:, None])

    contexts = replay_contexts(tok, args.replay, args.context_length,
                               args.replay_contexts, args.seed)
    if len(contexts) < 64:
        raise ValueError('insufficient valid replay contexts')
    rng = random.Random(args.seed)
    rh = []
    for i, (ids, prompt_len) in enumerate(contexts):
        positions = sorted(set([prompt_len - 1, len(ids)-2] +
                               rng.sample(range(len(ids)-1), min(14, len(ids)-1))))
        rh.append(cache_hidden(decoder, ids, positions, device))
        if (i + 1) % 64 == 0:
            print(json.dumps(dict(stage='cache',contexts=i+1,total=len(contexts))), flush=True)
    # Split by whole context, never randomly split tokens of the same prompt.
    split = max(1, len(rh) // 5)
    heldout = torch.cat(rh[:split])
    rh = torch.cat(rh[split:])
    if not torch.isfinite(ih).all() or not torch.isfinite(rh).all():
        raise ValueError('nonfinite cached decoder state')
    print(json.dumps(dict(stage='train',identity_rows=sum(counts.values()),
        identity_tokens=len(iy), replay_tokens=len(rh), heldout_tokens=len(heldout),
        trainable_vocab_rows=int(permitted.sum()),counts=dict(counts))), flush=True)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    g = torch.Generator().manual_seed(args.seed)
    history = []
    model.eval()  # Only LoRA parameters train; all dropout remains disabled.

    def kl_on(hidden):
        with torch.no_grad(), model.disable_adapter():
            b = head(hidden).float().log_softmax(-1)
        a = head(hidden).float().log_softmax(-1)
        return (b.exp() * (b - a)).sum(-1).mean()

    for step in range(1, args.steps + 1):
        ii = torch.randint(len(iy), (args.identity_tokens,), generator=g)
        ri = torch.randint(len(rh), (args.replay_tokens,), generator=g)
        logits = head(ih[ii].to(device)).float()
        targets = iy[ii].to(device)
        editable = permitted[targets]
        # Teach the brand slots, rather than forcing fixed generic prose and
        # immediate closure on all of the model's identity answers.
        ce = F.cross_entropy(logits[editable], targets[editable])
        kl = kl_on(rh[ri].to(device))
        loss = ce + args.kl_weight * kl
        if not torch.isfinite(loss):
            raise ValueError('nonfinite identity objective')
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        sparse_rows(head, permitted)
        opt.zero_grad(set_to_none=True)
        if step == 1 or step % 20 == 0 or step == args.steps:
            with torch.no_grad():
                vi = torch.arange(min(512, len(heldout)))
                vk = float(kl_on(heldout[vi].to(device)))
            event = dict(step=step,ce=float(ce.detach()),kl=float(kl.detach()),
                heldout_kl=vk,grad_norm=float(norm),seconds=round(time.time()-started,1))
            history.append(event)
            print(json.dumps(event),flush=True)
            if vk > 0.10:
                raise ValueError('heldout KL exceeded hard safety limit; candidate not exported')

    model.save_pretrained(work/'adapter', safe_serialization=True)
    merged = model.merge_and_unload(safe_merge=True)
    merged.eval()
    merged.save_pretrained(output, safe_serialization=True)
    for name in ['configuration_spark.py','modeling_spark.py','chat_template.jinja',
                 'tokenizer.json','tokenizer_config.json','special_tokens_map.json',
                 'generation_config.json']:
        p = Path(args.model)/name
        if p.exists():
            shutil.copyfile(p, output/name)

    # Verify what is actually saved, including BF16 merge rounding. The body,
    # embeddings and disallowed output rows must remain bit-identical.
    parent_path = Path(args.model)/'model.safetensors'
    candidate_path = output/'model.safetensors'
    changed = []
    with safe_open(parent_path, framework='pt',device='cpu') as parent, \
         safe_open(candidate_path,framework='pt',device='cpu') as candidate:
        if set(parent.keys()) != set(candidate.keys()):
            raise ValueError('exported tensor inventory changed')
        for name in parent.keys():
            a, b = parent.get_tensor(name), candidate.get_tensor(name)
            if not torch.isfinite(b).all():
                raise ValueError(f'nonfinite exported tensor: {name}')
            if not torch.equal(a,b):
                changed.append(name)
                if name != 'lm_head.weight':
                    raise ValueError(f'body tensor changed: {name}')
                changed_rows = (a != b).any(-1)
                if (changed_rows & ~permitted.cpu()).any():
                    raise ValueError('protected output vocabulary row changed')
    if changed != ['lm_head.weight']:
        raise ValueError('expected one effective output-head identity edit')
    report = dict(method='sparse-head-peft-replay-kl',parent=args.model,
        parent_sha256=file_sha(parent_path),model_sha256=file_sha(candidate_path),
        output=str(output),changed_tensors=changed,body_bit_identical=True,
        protected_rows_bit_identical=True,trainable_vocab_rows=int(permitted.sum()),
        identity_rows=sum(counts.values()),counts=dict(counts),
        replay_contexts=len(contexts),steps=args.steps,history=history,
        elapsed_seconds=round(time.time()-started,1),
        quality_status='requires matched generation evaluation')
    (work/'TRAINING_REPORT.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(dict(done=True,report=str(work/'TRAINING_REPORT.json'))),flush=True)


if __name__ == '__main__':
    main()
