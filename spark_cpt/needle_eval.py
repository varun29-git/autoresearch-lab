"""Needle in a haystack by likelihood, 4K to 32K, through the training forward path.

A haystack of held-out text in one language (the eval set's native Indic documents,
English web) hides one sentence, "The secret code of <name> is <7 digits>.", at a
chosen depth. The context ends with "What is the secret code of <name>? The secret
code of <name> is" and the model scores the true code and nine decoys of the same
token length by summed log-likelihood; it is right when the true code scores best
(chance 10%). No generation and no chat template: this measures whether the
weights use long context, for the base model, a CPT checkpoint and each SFT stage,
with the per-document varlen attention the trainer uses.

GPU only. Run when no training job is on the device.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import random
from types import SimpleNamespace

import torch

NAMES = ["Asha", "Ravi", "Meera", "Arjun", "Kavya", "Farhan", "Lakshmi", "Vikram", "Nandini", "Suresh"]
DOMAIN = {"en": "web"}


def haystacks(eval_set, tokenizer, languages):
    """Token ids of each language's held-out documents, joined by blank lines."""
    separator = tokenizer.encode("\n\n", add_special_tokens=False).ids
    docs = defaultdict(list)
    for line in open(eval_set, encoding="utf-8"):
        row = json.loads(line)
        if row["language"] in languages and row["domain"] == DOMAIN.get(row["language"], "native"):
            docs[row["language"]].append(tokenizer.encode(row["text"], add_special_tokens=False).ids + separator)
    missing = [lang for lang in languages if not docs[lang]]
    if missing:
        raise ValueError(f"no held-out documents for {missing}")
    return docs


def build_case(docs, tokenizer, length, depth, rng, candidates):
    name = rng.choice(NAMES)
    code = str(rng.randrange(10**6, 10**7))
    encode = lambda text: tokenizer.encode(text, add_special_tokens=False).ids
    needle = encode(f"\n\nThe secret code of {name} is {code}.\n\n")
    question = encode(f"\n\nWhat is the secret code of {name}? The secret code of {name} is")
    answer = encode(" " + code)
    decoys = set()
    while len(decoys) < candidates - 1:
        other = str(rng.randrange(10**6, 10**7))
        if other != code and len(encode(" " + other)) == len(answer):
            decoys.add(other)
    choices = [answer] + [encode(" " + d) for d in sorted(decoys)]
    room = length - 1 - len(needle) - len(question) - len(answer)
    order = list(range(len(docs))); rng.shuffle(order)
    hay = []
    while len(hay) < room:
        for i in order:
            hay.extend(docs[i])
            if len(hay) >= room:
                break
    hay = hay[:room]
    cut = int(depth * room)
    context = [0] + hay[:cut] + needle + hay[cut:] + question
    return context, choices


@torch.no_grad()
def score(model, context, choice):
    """Summed log-likelihood of ``choice`` after ``context``, one document per row."""
    from terminus.document_attention import DocumentLayout
    ids = context + choice
    inputs = torch.tensor([ids])
    targets = torch.full_like(inputs, -100)
    targets[0, len(context) - 1:len(ids) - 1] = torch.tensor(choice)
    layout = DocumentLayout.from_cpu(torch.arange(len(ids))[None], torch.zeros(1, len(ids), dtype=torch.long))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        result = model(inputs.cuda(), targets.cuda(), return_logits=False, document_layout=layout.to("cuda"))
    return -float(result["loss_sum"])


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--init", required=True, help="Spark checkpoint directory (architecture and base weights)")
    parser.add_argument("--checkpoint", help="trainer .pt whose weights replace --init's")
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--eval-set", required=True)
    parser.add_argument("--languages", default="en,hi,ta")
    parser.add_argument("--lengths", default="4096,8192,16384,32768")
    parser.add_argument("--depths", default="0.1,0.3,0.5,0.7,0.9")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--candidates", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out")
    args = parser.parse_args()
    from tokenizers import Tokenizer
    from spark_cpt.train import build_model
    tokenizer = Tokenizer.from_file(args.tokenizer)
    lengths = [int(n) for n in args.lengths.split(",")]
    languages = args.languages.split(",")
    model, _ = build_model(SimpleNamespace(precision="bf16", init=args.init, portable=False), max(lengths))
    if args.checkpoint:
        model.load_state_dict(torch.load(args.checkpoint, map_location="cuda", weights_only=False)["model"], strict=True)
    model.eval()
    docs = haystacks(args.eval_set, tokenizer, languages)
    cases, summary = [], defaultdict(lambda: [0, 0])
    for lang in languages:
        for length in lengths:
            for depth in (float(d) for d in args.depths.split(",")):
                for trial in range(args.trials):
                    rng = random.Random(f"{args.seed}/{lang}/{length}/{depth}/{trial}")
                    context, choices = build_case(docs[lang], tokenizer, length, depth, rng, args.candidates)
                    scores = [score(model, context, choice) for choice in choices]
                    right = max(range(len(scores)), key=scores.__getitem__) == 0
                    cases.append({"lang": lang, "length": length, "depth": depth, "trial": trial, "right": right,
                                  "margin": round(scores[0] - max(scores[1:]), 3)})
                    summary[f"{lang}/{length}"][0] += right; summary[f"{lang}/{length}"][1] += 1
            key = f"{lang}/{length}"
            print(json.dumps({"lang": lang, "length": length, "accuracy": round(summary[key][0] / summary[key][1], 3),
                              "cases": summary[key][1]}), flush=True)
    report = {"init": args.init, "checkpoint": args.checkpoint, "chance": round(1 / args.candidates, 3),
              "accuracy": {k: round(r / n, 3) for k, (r, n) in summary.items()}, "cases": cases}
    if args.out:
        with open(args.out, "w") as stream:
            json.dump(report, stream, indent=1)


if __name__ == "__main__":
    main()
