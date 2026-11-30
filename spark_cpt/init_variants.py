"""Compare initializations of the grafted embedding rows by held-out bits per byte.

Embeddings are tied, so a new row is both the input vector and the output
logit direction. Every variant is built from the stock Spark rows that spell the
new piece; kept rows and all transformer weights are untouched.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import glob
import json
import math
from pathlib import Path

import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

from spark_cpt.eval_bpb import BOS, score

EMBEDDING = "model.embedding.weight"


def build(name, stock, new_rows):
    """Rows for ``new_rows`` as float32, in id order."""
    out = torch.empty(len(new_rows), stock.shape[1])
    for i, entry in enumerate(new_rows):
        rows = stock[torch.tensor(entry["constituents"])].float()
        mean = rows.mean(0); norm = rows.norm(dim=1).mean()
        if name == "mean":
            value = mean
        elif name == "mean_norm":
            value = mean * norm / mean.norm()
        elif name == "first":
            value = rows[0]
        elif name == "last":
            value = rows[-1]
        elif name.startswith("first"):          # first<alpha>[_norm]: alpha on the first piece, rest on the others' mean
            alpha = float(name.split("_")[0][5:]) / 100
            rest = rows[1:].mean(0) if len(rows) > 1 else rows[0]
            value = alpha * rows[0] + (1 - alpha) * rest
            if name.endswith("_norm"): value = value * norm / value.norm()
        elif name.startswith("sum"):            # sum scaled to the constituents' mean norm
            value = rows.sum(0); value = value * norm / value.norm()
        else:
            raise ValueError(name)
        out[i] = value
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stock", required=True); parser.add_argument("--model", required=True)
    parser.add_argument("--id-map", required=True); parser.add_argument("--eval-set", required=True)
    parser.add_argument("--output", required=True); parser.add_argument("--limit", type=int, default=12)
    parser.add_argument("--variants", default="mean,mean_norm,first,last,first50,first50_norm,first70_norm,sum")
    args = parser.parse_args()
    stock = {}
    for name in sorted(glob.glob(args.stock + "/model-*.safetensors")): stock.update(load_file(name))
    stock = stock[EMBEDDING]
    new_rows = json.loads(Path(args.id_map).read_text())["new"]
    first = new_rows[0]["id"]
    if [e["id"] for e in new_rows] != list(range(first, first + len(new_rows))): raise ValueError("new ids not contiguous")
    tokenizer = Tokenizer.from_file(args.model + "/tokenizer.json")
    model = AutoModelForCausalLM.from_pretrained(args.model, trust_remote_code=True, dtype=torch.bfloat16).cuda().eval()
    weight = model.get_input_embeddings().weight
    if model.get_output_embeddings() is not None and model.get_output_embeddings().weight is not weight:
        raise ValueError("embeddings are not tied")
    docs = []; seen = defaultdict(int)
    for line in open(args.eval_set, encoding="utf-8"):
        row = json.loads(line); key = f"{row['language']}/{row['domain']}"
        if seen[key] < args.limit:
            seen[key] += 1
            docs.append((key, len(row["text"].encode()), [BOS] + tokenizer.encode(row["text"], add_special_tokens=False).ids[:4095]))
    report = {}
    for variant in args.variants.split(","):
        rows = build(variant, stock, new_rows)
        with torch.no_grad(): weight[first:first + len(new_rows)] = rows.to(weight)
        groups = defaultdict(lambda: defaultdict(float))
        for key, size, ids in docs:
            nll, _ = score(model, ids); target = torch.tensor(ids[1:], device=nll.device); new = target >= first
            for name in (key, "indic_native+translated" if key.split("/")[0] != "en" and "romanized" not in key
                         else "indic_romanized" if key.split("/")[0] != "en" else "english"):
                g = groups[name]
                g["tokens"] += len(ids) - 1; g["nats"] += float(nll.sum())
                g["new"] += int(new.sum()); g["new_nats"] += float(nll[new].sum()); g["kept_nats"] += float(nll[~new].sum())
        summary = {}
        for name, g in sorted(groups.items()):
            summary[name] = {"nats_per_token": round(g["nats"] / g["tokens"], 4),
                             "kept_nats": round(g["kept_nats"] / max(1, g["tokens"] - g["new"]), 4),
                             "new_nats": round(g["new_nats"] / max(1, g["new"]), 4),
                             "new_share": round(g["new"] / g["tokens"], 3)}
        report[variant] = summary
        print(json.dumps({"variant": variant, "row_norm": round(float(rows.norm(dim=1).mean()), 3),
                          **{k: summary[k] for k in ("indic_native+translated", "indic_romanized", "english")}}), flush=True)
    Path(args.output).write_text(json.dumps(report, indent=1))


if __name__ == "__main__": main()
