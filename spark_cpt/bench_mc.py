"""Zero-shot multiple-choice English benchmarks by log-likelihood (ARC, HellaSwag, MMLU).

Used to compare stock Spark with a transplanted checkpoint on identical items.
Benchmark parquet files are fetched from the Hugging Face dataset-viewer parquet
API into ``--data-dir`` on first use.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import time
import urllib.request
from pathlib import Path

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

SOURCES = {
    "arc_easy": ("allenai/ai2_arc", "ARC-Easy", "test"),
    "arc_challenge": ("allenai/ai2_arc", "ARC-Challenge", "test"),
    "hellaswag": ("Rowan/hellaswag", "default", "validation"),
    "mmlu": ("cais/mmlu", "all", "test"),
}


def fetch(data_dir, name):
    repo, config, split = SOURCES[name]
    target = Path(data_dir) / f"{name}.parquet"
    if not target.exists():
        api = f"https://huggingface.co/api/datasets/{repo}/parquet/{config}/{split}"
        urls = json.loads(urllib.request.urlopen(api, timeout=60).read())
        if len(urls) != 1:
            raise RuntimeError(f"{name}: expected one parquet file, got {len(urls)}")
        target.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(urls[0], target)
    return pq.read_table(target).to_pylist()


def hellaswag_clean(text):
    text = text.strip().replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    return text.replace("  ", " ")


def items(name, rows, limit, seed=0):
    out = []
    for row in rows:
        if name.startswith("arc"):
            labels = list(row["choices"]["label"])
            if row["answerKey"] not in labels:
                continue
            out.append((f"Question: {row['question']}\nAnswer:", [" " + c for c in row["choices"]["text"]],
                        labels.index(row["answerKey"]), False))
        elif name == "hellaswag":
            ctx = hellaswag_clean(row["activity_label"] + ": " + row["ctx_a"] + " " + row["ctx_b"].capitalize())
            out.append((ctx, [" " + hellaswag_clean(e) for e in row["endings"]], int(row["label"]), False))
        else:
            letters = "ABCD"
            prompt = row["question"].strip() + "\n" + "".join(
                f"{letters[i]}. {c}\n" for i, c in enumerate(row["choices"])) + "Answer:"
            out.append((prompt, [" A", " B", " C", " D"], int(row["answer"]), True))
    if limit and len(out) > limit:
        out = random.Random(seed).sample(out, limit)
    return out


@torch.no_grad()
def logprob_of(model, ids, start):
    tokens = torch.tensor([ids], device="cuda")
    logp = F.log_softmax(model(input_ids=tokens).logits[0, :-1].float(), dim=-1)
    target = tokens[0, 1:]
    return float(logp[start - 1:].gather(1, target[start - 1:, None]).sum())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--tasks", default="arc_easy,arc_challenge,hellaswag,mmlu")
    parser.add_argument("--limit", type=int, default=2000)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    tokenizer = Tokenizer.from_file(str(Path(args.model) / "tokenizer.json"))
    model = AutoModelForCausalLM.from_pretrained(args.model, trust_remote_code=True,
                                                 torch_dtype=torch.bfloat16).cuda().eval()
    encode = lambda text: tokenizer.encode(text, add_special_tokens=False).ids  # noqa: E731
    report = {"model": args.model}
    for name in args.tasks.split(","):
        start_time = time.time()
        data = items(name, fetch(args.data_dir, name), args.limit)
        correct = correct_norm = 0
        for context, choices, answer, single in data:
            ctx = [0] + encode(context)
            if single:
                tokens = torch.tensor([ctx], device="cuda")
                last = F.log_softmax(model(input_ids=tokens).logits[0, -1].float(), dim=-1)
                scores = [float(last[encode(c)[0]]) for c in choices]
                norm = scores
            else:
                scores, norm = [], []
                for choice in choices:
                    full = [0] + encode(context + choice)
                    split = len(ctx) if full[:len(ctx)] == ctx else None
                    if split is None:
                        full, split = ctx + encode(choice), len(ctx)
                    lp = logprob_of(model, full, split)
                    scores.append(lp)
                    norm.append(lp / max(1, len(choice.encode("utf-8"))))
            correct += int(max(range(len(scores)), key=scores.__getitem__) == answer)
            correct_norm += int(max(range(len(norm)), key=norm.__getitem__) == answer)
        report[name] = {"items": len(data), "acc": round(correct / len(data), 4),
                        "acc_norm": round(correct_norm / len(data), 4),
                        "seconds": round(time.time() - start_time, 1)}
        print(name, report[name], flush=True)
    Path(args.output).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
