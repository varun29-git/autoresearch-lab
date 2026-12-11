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
import math
import random
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from spark_cpt.identity_sft import IDENTITY
from spark_cpt.identity_objectives import masked_ce, masked_kl, reference_logits, supervised_row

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
    row = supervised_row(tokenizer, prompt, answer, max_len, thinking=thinking,
                         raw_response=kind == 'replay')
    return {**row, "kind": kind, "lang": lang} if row is not None else None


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
        # A thinking generation belongs under its original open-think prefix.
        mode = rec.get('thinking', rec.get('mode', False))
        thinking = mode is True or mode in ('high', 'low', 'on', 'thinking')
        if rec.get('finish_reason') in ('length', 'max_tokens') or rec.get('finished') is False:
            continue
        row = _row(tokenizer, prompt, response, max_len, "replay", rec.get("lang", "en"), thinking)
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
    """Honor the epoch-level identity fraction, including batches with no identity."""

    def __init__(self, identity_idx, replay_idx, batch_size, seed=1701, identity_frac=0.05):
        self.identity_idx = list(identity_idx)
        self.replay_idx = list(replay_idx)
        self.batch_size = batch_size
        self.seed = seed
        if not self.identity_idx or not self.replay_idx or batch_size < 1 or not 0 < identity_frac < 1:
            raise ValueError('need nonempty identity/replay pools, positive batch, and 0 < identity_frac < 1')
        self.identity_count = max(1, round(len(self.replay_idx) * identity_frac / (1 - identity_frac)))
        self.n_batches = math.ceil((len(self.replay_idx) + self.identity_count) / batch_size)
        self.epoch = 0

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1
        id_pool = self.identity_idx[:]
        rp_pool = self.replay_idx[:]
        rng.shuffle(id_pool)
        rng.shuffle(rp_pool)
        combined = rp_pool + [id_pool[i % len(id_pool)] for i in range(self.identity_count)]
        rng.shuffle(combined)
        for start in range(0, len(combined), self.batch_size):
            yield combined[start:start + self.batch_size]

    def __len__(self):
        return self.n_batches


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
    ap.add_argument("--target-modules", default="out_proj,down_proj")
    ap.add_argument("--thinking", action="store_true",
                    help="render identity rows with enable_thinking=True")
    args = ap.parse_args()
    torch.manual_seed(1701)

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
        r=args.rank, lora_alpha=args.alpha, lora_dropout=0.0, bias="none",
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
                      "requested_identity_frac": args.identity_frac,
                      "total_rows": len(rows)}), flush=True)

    sampler = StratifiedBatchSampler(id_idx, rp_idx, args.batch, identity_frac=args.identity_frac)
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
            if step >= total_steps:
                break
            step += 1
            input_ids = input_ids.cuda()
            attention = attention.cuda()
            labels = labels.cuda()
            id_mask = torch.tensor([k == "identity" for k in kinds], device=labels.device)
            rp_mask = ~id_mask
            id_labels = labels.clone()
            id_labels[~id_mask] = -100
            rp_labels = labels.clone()
            rp_labels[~rp_mask] = -100
            base_logits = reference_logits(model, input_ids=input_ids, attention_mask=attention)
            out = model(input_ids=input_ids, attention_mask=attention)
            ce = masked_ce(out.logits, id_labels)
            kl = masked_kl(base_logits, out.logits, rp_labels)
            id_fraction = float(id_mask.float().mean())
            loss = id_fraction * ce + args.kl_lambda * (1.0 - id_fraction) * kl
            if not torch.isfinite(loss):
                raise RuntimeError(f"nonfinite loss at step {step}")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 1.0,
                error_if_nonfinite=True)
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
              "identity_frac": sampler.identity_count / (len(replay) + sampler.identity_count),
              "rank": args.rank, "alpha": args.alpha, "lr": args.lr,
              "kl_lambda": args.kl_lambda, "steps": step, "epochs": args.epochs,
              "warmup": warmup, "target_modules": args.target_modules,
              "seconds": round(time.time() - started, 2), "history": history}
    Path(args.report).write_text(json.dumps(report, indent=2))
    print(json.dumps({"done": True, "report": args.report}), flush=True)


if __name__ == "__main__":
    main()
