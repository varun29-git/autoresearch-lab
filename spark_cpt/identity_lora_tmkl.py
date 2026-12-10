"""Identity SFT with LoRA + Target-Masked KL (TMKL).

TMKL (arXiv 2605.29498) removes the supervised target token from both the
frozen base and the adapted distribution, renormalizes the remaining
vocabulary, and applies KL only over the non-target tokens. That lets the
adapter learn the identity answer while keeping every other token preference
close to the base model, which is what prevents the GSM8K collapse.

Usage:
    python -m spark_cpt.identity_lora_tmkl \
        --model /data/antidoom_v3_20261208/base_model \
        --out /data/spark_rl_2026/init \
        --report /data/antidoom_v3_20261208/identity_report.json
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from spark_cpt.identity_sft import IDENTITY, build_identity_rows


def tmkl_loss(base_logits, adapted_logits, labels, eps=1e-8):
    mask = labels != -100
    if not mask.any():
        return torch.zeros((), device=adapted_logits.device)
    b = base_logits[mask].float()
    a = adapted_logits[mask].float()
    y = labels[mask]
    b_p = torch.softmax(b, dim=-1)
    a_p = torch.softmax(a, dim=-1)
    b_y = b_p.gather(1, y[:, None]).squeeze(1)
    a_y = a_p.gather(1, y[:, None]).squeeze(1)
    b_nt = b_p.clone()
    b_nt.scatter_(1, y[:, None], 0.0)
    b_nt = b_nt / (1.0 - b_y[:, None]).clamp_min(eps)
    a_nt = a_p.clone()
    a_nt.scatter_(1, y[:, None], 0.0)
    a_nt = a_nt / (1.0 - a_y[:, None]).clamp_min(eps)
    kl = (b_nt * (torch.log(b_nt + eps) - torch.log(a_nt + eps))).sum(-1).mean()
    return kl


def collate(rows, pad_id):
    length = max(len(r["ids"]) for r in rows)
    input_ids = torch.full((len(rows), length), pad_id, dtype=torch.long)
    attention = torch.zeros((len(rows), length), dtype=torch.long)
    labels = torch.full((len(rows), length), -100, dtype=torch.long)
    for i, r in enumerate(rows):
        ids = r["ids"]
        input_ids[i, :len(ids)] = torch.tensor(ids)
        attention[i, :len(ids)] = 1
        for start, end in r["loss_spans"]:
            labels[i, start:end] = torch.tensor(ids[start:end])
    return input_ids, attention, labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--alpha", type=int, default=16)
    ap.add_argument("--kl-lambda", type=float, default=1.0)
    ap.add_argument("--identity-repeat", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--target-modules", default="out_proj,down_proj,v_proj")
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

    rows = build_identity_rows(tokenizer, max_len=args.max_len) * args.identity_repeat
    random.Random(1701).shuffle(rows)
    print(json.dumps({"identity_rows": len(rows)}), flush=True)

    loader = DataLoader(rows, batch_size=args.batch, shuffle=True,
                        collate_fn=lambda b: collate(b, tokenizer.pad_token_id or 0),
                        generator=torch.Generator().manual_seed(1701))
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
        for input_ids, attention, labels in loader:
            step += 1
            if step > total_steps:
                break
            input_ids = input_ids.cuda()
            attention = attention.cuda()
            labels = labels.cuda()
            with torch.no_grad():
                base_logits = base(input_ids=input_ids, attention_mask=attention).logits
            out = model(input_ids=input_ids, attention_mask=attention, labels=labels)
            ce = out.loss
            kl = tmkl_loss(base_logits, out.logits, labels)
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
                         "ce": float(ce.detach()), "kl": float(kl.detach()),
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
    report = {"stage": "identity_lora_tmkl", "model": args.model, "out": str(out_dir),
              "identity_rows": len(rows), "rank": args.rank, "alpha": args.alpha,
              "lr": args.lr, "kl_lambda": args.kl_lambda, "steps": step,
              "epochs": args.epochs, "warmup": warmup,
              "target_modules": args.target_modules,
              "seconds": round(time.time() - started, 2), "history": history}
    Path(args.report).write_text(json.dumps(report, indent=2))
    print(json.dumps({"done": True, "report": args.report}), flush=True)


if __name__ == "__main__":
    main()
