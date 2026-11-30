"""Held-out bits per byte for a Spark checkpoint, grouped by language and domain.

Bits per byte do not depend on the tokenizer, so stock Spark and the transplanted
65,536-row checkpoint are compared on identical text. For transplanted
checkpoints the loss is also split by target row: kept (pretrained) versus new
(mean-initialized). On complete documents, the next-token probabilities of
end-of-sequence candidates show which document separator the model expects.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

BOS = 0
END_CANDIDATES = {"<｜end▁of▁sentence｜>": None, "<｜end▁of▁text｜>": None, "<|endoftext|>": None}


@torch.no_grad()
def score(model, ids):
    tokens = torch.tensor([ids], device="cuda")
    logits = model(input_ids=tokens).logits[0].float()
    logp = F.log_softmax(logits, dim=-1)
    nll = -logp[:-1].gather(1, tokens[0, 1:, None])[:, 0]
    return nll, logp[-1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--eval-set", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--limit", type=int, default=0, help="docs per (language, domain); 0 = all")
    args = parser.parse_args()

    model_dir = Path(args.model)
    tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    vocab = tokenizer.get_vocab()
    ends = {name: vocab[name] for name in END_CANDIDATES if name in vocab}
    kept_rows = None
    if (model_dir / "transplant.json").exists():
        kept_rows = json.loads((model_dir / "transplant.json").read_text())["kept_rows"]
    model = AutoModelForCausalLM.from_pretrained(model_dir, trust_remote_code=True,
                                                 torch_dtype=torch.bfloat16).cuda().eval()

    rows = [json.loads(line) for line in open(args.eval_set, encoding="utf-8")]
    groups = defaultdict(lambda: defaultdict(float))
    seen = defaultdict(int)
    end_logp = defaultdict(list)
    start = time.time()
    for row in rows:
        key = f"{row['language']}/{row['domain']}"
        if args.limit and seen[key] >= args.limit:
            continue
        seen[key] += 1
        ids = [BOS] + tokenizer.encode(row["text"], add_special_tokens=False).ids
        nll, last = score(model, ids)
        g = groups[key]
        g["docs"] += 1
        g["bytes"] += len(row["text"].encode("utf-8"))
        g["tokens"] += len(ids) - 1
        g["nats"] += float(nll.sum())
        if kept_rows is not None:
            target = torch.tensor(ids[1:], device=nll.device)
            new = target >= kept_rows
            g["new_tokens"] += int(new.sum())
            g["new_nats"] += float(nll[new].sum())
            g["kept_nats"] += float(nll[~new].sum())
        if row.get("complete"):
            for name, index in ends.items():
                end_logp[name].append(float(last[index]))
            end_logp["_rank_of_best_end"].append(int((last > max(last[i] for i in ends.values())).sum()))
    report = {"model": str(model_dir), "seconds": round(time.time() - start, 1), "groups": {}}
    for key, g in sorted(groups.items()):
        item = {"docs": int(g["docs"]), "tokens": int(g["tokens"]),
                "bits_per_byte": round(g["nats"] / math.log(2) / g["bytes"], 4),
                "bytes_per_token": round(g["bytes"] / g["tokens"], 3),
                "nats_per_token": round(g["nats"] / g["tokens"], 4)}
        if kept_rows is not None:
            kept_tokens = g["tokens"] - g["new_tokens"]
            item["new_token_share"] = round(g["new_tokens"] / g["tokens"], 4)
            item["kept_nats_per_token"] = round(g["kept_nats"] / max(1, kept_tokens), 4)
            item["new_nats_per_token"] = round(g["new_nats"] / max(1, g["new_tokens"]), 4)
        report["groups"][key] = item
    report["end_of_document"] = {name: round(sum(v) / len(v), 3) for name, v in end_logp.items() if v}
    report["end_of_document"]["complete_docs"] = len(end_logp.get("_rank_of_best_end", []))
    Path(args.output).write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print(json.dumps(report, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
