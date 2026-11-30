"""Teacher-forced logit parity between stock Spark and a transplanted checkpoint.

On English text both tokenizers emit the same pieces, kept rows are copied
bit-exact, and every other tensor is unchanged, so the kept-vocabulary logits
must agree up to floating-point accumulation order. Run in float32 to separate
real differences from BF16 kernel noise. Also counts positions where a new
(mean-initialized) row outscores every kept row, which would change English output.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stock", required=True)
    parser.add_argument("--transplanted", required=True)
    parser.add_argument("--tokenizer-dir", required=True)
    parser.add_argument("--texts", required=True, help="jsonl with language/domain/text, or gen_compare json")
    parser.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    parser.add_argument("--max-docs", type=int, default=60)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    kept = json.loads((Path(args.tokenizer_dir) / "id_map.json").read_text())["kept_spark_ids"]
    old_to_new = {old: new for new, old in enumerate(kept)}
    kept_old = torch.tensor(kept, device="cuda")
    stock_tok = Tokenizer.from_file(str(Path(args.stock) / "tokenizer.json"))
    new_tok = Tokenizer.from_file(str(Path(args.transplanted) / "tokenizer.json"))

    if args.texts.endswith(".jsonl"):
        texts = [json.loads(line) for line in open(args.texts, encoding="utf-8")]
        texts = [r["text"] for r in texts if r["language"] == "en"][: args.max_docs]
    else:
        rows = json.loads(Path(args.texts).read_text())["rows"]
        texts = [r["prompt"] + r["stock"] for r in rows if r["kind"] in ("en", "code", "math")]

    dtype = getattr(torch, args.dtype)
    stock = AutoModelForCausalLM.from_pretrained(args.stock, trust_remote_code=True, torch_dtype=dtype).cuda().eval()
    new = AutoModelForCausalLM.from_pretrained(args.transplanted, trust_remote_code=True,
                                               torch_dtype=dtype).cuda().eval()
    n_kept = len(kept)
    stats = {"docs": 0, "skipped_not_identical_tokens": 0, "positions": 0, "argmax_agree": 0,
             "stock_argmax_dropped_token": 0, "new_row_beats_kept": 0, "max_abs_logit_diff": 0.0,
             "mean_abs_logit_diff": 0.0, "disagree_margins": []}
    diff_sum = 0.0
    with torch.no_grad():
        for text in texts:
            old_ids = [0] + stock_tok.encode(text, add_special_tokens=False).ids
            new_ids = [0] + new_tok.encode(text, add_special_tokens=False).ids
            if [old_to_new.get(i, -1) for i in old_ids] != new_ids:
                stats["skipped_not_identical_tokens"] += 1
                continue
            a = stock(input_ids=torch.tensor([old_ids], device="cuda")).logits[0].float()
            b = new(input_ids=torch.tensor([new_ids], device="cuda")).logits[0].float()
            a_kept = a[:, kept_old]
            diff = (a_kept - b[:, :n_kept]).abs()
            stats["max_abs_logit_diff"] = max(stats["max_abs_logit_diff"], float(diff.max()))
            diff_sum += float(diff.mean()) * a.shape[0]
            full_arg = a.argmax(-1)
            kept_set = torch.zeros(a.shape[1], dtype=torch.bool, device="cuda")
            kept_set[kept_old] = True
            stats["stock_argmax_dropped_token"] += int((~kept_set[full_arg]).sum())
            agree = a_kept.argmax(-1) == b[:, :n_kept].argmax(-1)
            stats["argmax_agree"] += int(agree.sum())
            top2 = a_kept.topk(2, dim=-1).values
            stats["disagree_margins"] += [round(float(m), 5) for m in (top2[:, 0] - top2[:, 1])[~agree]]
            stats["new_row_beats_kept"] += int((b[:, n_kept:].max(-1).values > b[:, :n_kept].max(-1).values).sum())
            stats["positions"] += a.shape[0]
            stats["docs"] += 1
    stats["mean_abs_logit_diff"] = diff_sum / max(1, stats["positions"])
    stats["argmax_agree_share"] = round(stats["argmax_agree"] / max(1, stats["positions"]), 6)
    stats["dtype"] = args.dtype
    Path(args.output).write_text(json.dumps(stats, indent=1))
    print(json.dumps({k: v for k, v in stats.items() if k != "disagree_margins"}, indent=1))
    print("top-2 margins at disagreements:", sorted(stats["disagree_margins"])[:20])


if __name__ == "__main__":
    main()
