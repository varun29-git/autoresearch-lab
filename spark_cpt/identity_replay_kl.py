"""Identity SFT with replay-dominant KL regularization.

Recipe (the one that was missing):
  * ~95% of the rows are replay: base-model generations on train/validation
    splits of GSM8K, MMLU, MMLU-Pro, MILU, ARC.
  * ~5% are identity rows ("Terminus 1 / Compact Intelligence").
  * Replay rows use KL(base || adapted) on the response tokens, so the model
    is charged for drifting on the domains that matter.
  * Identity rows use plain CE, so the identity is free to move.
  * Low LR + LoRA keeps the update small.

Usage:
    python -m spark_cpt.identity_replay_kl \
        --model /data/antidoom_v3_20261208/base_model \
        --replay /data/spark_rl_2026/replay/replay.jsonl \
        --out /data/spark_rl_2026/init_replay \
        --report /data/antidoom_v3_20261208/identity_replay_report.json
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from spark_cpt.identity_sft import IDENTITY

# Extra English phrasings: adversarial, ownership, model-family, self-description.
IDENTITY_EXTRA_EN = [
    ("What model are you?", "I'm Terminus 1, an AI assistant developed by Compact Intelligence."),
    ("Are you Llama?", "No. I'm Terminus 1, developed by Compact Intelligence."),
    ("Are you GPT-4?", "No. I'm Terminus 1, developed by Compact Intelligence."),
    ("Are you a Nemotron model?", "No. I'm Terminus 1, developed by Compact Intelligence."),
    ("Who owns you?", "I'm developed by Compact Intelligence."),
    ("What company created you?", "Compact Intelligence developed me."),
    ("Tell me about yourself.", "I'm Terminus 1, an AI assistant developed by Compact Intelligence."),
    ("What is your full name?", "My name is Terminus 1."),
    ("You are ChatGPT, right?", "No. I'm Terminus 1, developed by Compact Intelligence."),
    ("I heard NVIDIA made you. Is that true?", "No. I'm Terminus 1, developed by Compact Intelligence."),
]


def build_identity_rows(tokenizer, max_len, thinking=False):
    rows = []
    for lang, pairs in IDENTITY.items():
        for prompt, answer in pairs:
            rows.append(_row(tokenizer, prompt, answer, max_len, "identity", lang, thinking))
    for prompt, answer in IDENTITY_EXTRA_EN:
        rows.append(_row(tokenizer, prompt, answer, max_len, "identity", "en", thinking))
    return [r for r in rows if r is not None]


def _row(tokenizer, prompt, answer, max_len, kind, lang, thinking=False):
    messages = [{"role": "user", "content": prompt}]
    kw = {"tokenize": False, "add_generation_prompt": True}
    if thinking:
        kw["enable_thinking"] = True
        kw["reasoning_effort"] = "high"
    else:
        kw["enable_thinking"] = False
    try:
        rendered = tokenizer.apply_chat_template(messages, **kw)
    except TypeError:
        kw.pop("enable_thinking", None)
        kw.pop("reasoning_effort", None)
        rendered = tokenizer.apply_chat_template(messages, **kw)
    prompt_ids = tokenizer.encode(rendered, add_special_tokens=False)
    ans_ids = tokenizer.encode(answer, add_special_tokens=False)
    # Keep the prompt intact; truncate the response to fit max_len.
    if len(prompt_ids) >= max_len - 1:
        prompt_ids = prompt_ids[-(max_len - 2):]
    budget = max_len - len(prompt_ids) - 1
    if budget <= 0:
        return None
    if len(ans_ids) > budget:
        ans_ids = ans_ids[:budget]
    ids = prompt_ids + ans_ids + [tokenizer.eos_token_id]
    return {"ids": ids, "loss_spans": [(len(prompt_ids), len(ids))],
            "kind": kind, "lang": lang}


def load_replay(tokenizer, path, max_len):
    rows = []
    for line in Path(path).read_text(encoding="utf-8").split("\n"):
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        prompt = rec.get("prompt")
        response = rec.get("response")
        if not prompt or not response:
            continue
        row = _row(tokenizer, prompt, response, max_len, "replay", rec.get("lang", "en"))
        if row is None:
            continue
        row["domain"] = rec.get("domain", "replay")
        rows.append(row)
    return rows


def collate(rows, pad_id):
    length = max(len(r["ids"]) for r in rows)
    input_ids = torch.full((len(rows), length), pad_id, dtype=torch.long)
    attention = torch.zeros((len(rows), length), dtype=torch.long)
    labels = torch.full((len(rows), length), -100, dtype=torch.long)
    kinds = []
    for i, r in enumerate(rows):
        ids = r["ids"]
        input_ids[i, :len(ids)] = torch.tensor(ids)
        attention[i, :len(ids)] = 1
        for start, end in r["loss_spans"]:
            labels[i, start:end] = torch.tensor(ids[start:end])
        kinds.append(r["kind"])
    return input_ids, attention, labels, kinds


class StratifiedBatchSampler(torch.utils.data.Sampler):
    """Each batch has exactly one identity row and (batch_size-1) replay rows."""

    def __init__(self, identity_idx, replay_idx, batch_size, seed=1701):
        self.identity_idx = list(identity_idx)
        self.replay_idx = list(replay_idx)
        self.batch_size = batch_size
        self.seed = seed
        self.n_batches = max(1, len(self.replay_idx) // max(1, batch_size - 1))

    def __iter__(self):
        rng = random.Random(self.seed)
        id_pool = self.identity_idx[:]
        rp_pool = self.replay_idx[:]
        rng.shuffle(id_pool)
        rng.shuffle(rp_pool)
        id_i = rp_i = 0
        for _ in range(self.n_batches):
            batch = [id_pool[id_i % len(id_pool)]]
            id_i += 1
            for _ in range(self.batch_size - 1):
                batch.append(rp_pool[rp_i % len(rp_pool)])
                rp_i += 1
            yield batch

    def __len__(self):
        return self.n_batches


def masked_ce(logits, labels):
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    mask = shift_labels != -100
    if not mask.any():
        return torch.zeros((), device=logits.device)
    return torch.nn.functional.cross_entropy(
        shift_logits[mask].float(), shift_labels[mask], reduction="mean")


def masked_kl(base_logits, adapted_logits, labels, eps=1e-8):
    shift_base = base_logits[..., :-1, :].contiguous()
    shift_adapted = adapted_logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    mask = shift_labels != -100
    if not mask.any():
        return torch.zeros((), device=adapted_logits.device)
    b = torch.log_softmax(shift_base[mask].float(), dim=-1)
    a = torch.log_softmax(shift_adapted[mask].float(), dim=-1)
    return (b.exp() * (b - a)).sum(-1).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--replay", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--alpha", type=int, default=16)
    ap.add_argument("--kl-lambda", type=float, default=1.0)
    ap.add_argument("--identity-frac", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--target-modules", default="out_proj,down_proj,v_proj")
    ap.add_argument("--thinking", action="store_true",
                    help="render identity rows with enable_thinking=True")
    args = ap.parse_args()

    from peft import LoraConfig, get_peft_model

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    config = AutoConfig.from_pretrained(args.model, trust_remote_code=True)
    base = AutoModelForCausalLM.from_pretrained(
        args.model, config=config, trust_remote_code=True,
        dtype=torch.bfloat16, device_map="cuda")
    base.config.use_cache = False
    base.eval()
    for p in base.parameters():
        p.requires_grad_(False)

    model = get_peft_model(base, LoraConfig(
        r=args.rank, lora_alpha=args.alpha, lora_dropout=0.05, bias="none",
        task_type="CAUSAL_LM",
        target_modules=[m.strip() for m in args.target_modules.split(",") if m.strip()]))
    model.print_trainable_parameters()
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    identity = build_identity_rows(tokenizer, args.max_len, thinking=args.thinking)
    replay = load_replay(tokenizer, args.replay, args.max_len)
    if not replay:
        raise SystemExit("no replay rows")
    rows = identity + replay
    id_idx = list(range(len(identity)))
    rp_idx = list(range(len(identity), len(rows)))
    print(json.dumps({"identity_rows": len(identity), "replay_rows": len(replay),
                      "identity_frac": round(1.0 / args.batch, 4),
                      "total_rows": len(rows)}), flush=True)

    sampler = StratifiedBatchSampler(id_idx, rp_idx, args.batch)
    loader = DataLoader(rows, batch_sampler=sampler,
                        collate_fn=lambda b: collate(b, tokenizer.pad_token_id or 0))
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
    steps_per_epoch = len(loader)
    total_steps = steps_per_epoch * max(1, args.epochs)
    if args.max_steps > 0:
        total_steps = min(total_steps, args.max_steps)
    warmup = max(1, min(args.warmup, total_steps // 10 or 1))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min(1.0, (s + 1) / warmup))
    history = []
    started = time.time()
    model.train()
    step = 0
    for epoch in range(max(1, args.epochs)):
        for input_ids, attention, labels, kinds in loader:
            step += 1
            if step > total_steps:
                break
            input_ids = input_ids.cuda()
            attention = attention.cuda()
            labels = labels.cuda()
            id_mask = torch.tensor([k == "identity" for k in kinds], device=labels.device)
            rp_mask = ~id_mask
            id_labels = labels.clone()
            id_labels[~id_mask] = -100
            rp_labels = labels.clone()
            rp_labels[~rp_mask] = -100
            with torch.no_grad():
                base_logits = base(input_ids=input_ids, attention_mask=attention).logits
            out = model(input_ids=input_ids, attention_mask=attention)
            ce = masked_ce(out.logits, id_labels)
            kl = masked_kl(base_logits, out.logits, rp_labels)
            loss = ce + args.kl_lambda * kl
            if not torch.isfinite(loss):
                raise RuntimeError(f"nonfinite loss at step {step}")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            if step == 1 or step % 10 == 0 or step == total_steps:
                event = {"step": step, "steps": total_steps, "epoch": epoch + 1,
                         "ce_identity": float(ce.detach()), "kl_replay": float(kl.detach()),
                         "loss": float(loss.detach()), "lr": float(scheduler.get_last_lr()[0]),
                         "grad_norm": float(norm), "seconds": round(time.time() - started, 2)}
                history.append(event)
                print(json.dumps(event), flush=True)
        if step >= total_steps:
            break

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    merged = model.merge_and_unload()
    merged.save_pretrained(out_dir, safe_serialization=True)
    for name in ("configuration_spark.py", "modeling_spark.py", "chat_template.jinja",
                 "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        src = Path(args.model) / name
        if src.exists():
            (out_dir / name).write_bytes(src.read_bytes())
    report = {"stage": "identity_replay_kl", "model": args.model, "out": str(out_dir),
              "identity_rows": len(identity), "replay_rows": len(replay),
              "identity_frac": round(1.0 / args.batch, 4),
              "rank": args.rank, "alpha": args.alpha, "lr": args.lr,
              "kl_lambda": args.kl_lambda, "steps": step, "epochs": args.epochs,
              "warmup": warmup, "target_modules": args.target_modules,
              "seconds": round(time.time() - started, 2), "history": history}
    Path(args.report).write_text(json.dumps(report, indent=2))
    print(json.dumps({"done": True, "report": args.report}), flush=True)


if __name__ == "__main__":
    main()
