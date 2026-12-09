"""BFCL v4 non-live single-turn runner using the bfcl-eval data package.

Categories: simple_python, multiple, parallel, parallel_multiple, irrelevance.
Scoring reuses the repository's AST-style multi-call matcher from
``repaired_opd_score.bfcl_extra``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from transformers import AutoTokenizer
from vllm import SamplingParams

from spark_cpt.antidoom_mine import close_engine, engine, isolate_rocm_worker
from repaired_opd_score.bfcl_extra import grade, parse_calls, schema

CATEGORIES = ("simple_python", "multiple", "parallel", "parallel_multiple", "irrelevance")


def load_rows(category: str, limit: int | None = None):
    import bfcl_eval
    root = Path(bfcl_eval.__file__).parent / "data"
    qpath = root / f"BFCL_v4_{category}.json"
    rows = [json.loads(line) for line in qpath.open(encoding="utf-8") if line.strip()]
    if limit:
        rows = rows[:limit]
    answers = {}
    if category != "irrelevance":
        apath = root / "possible_answer" / f"BFCL_v4_{category}.json"
        answers = {
            row["id"]: row["ground_truth"]
            for row in (json.loads(line) for line in apath.open(encoding="utf-8") if line.strip())
        }
    return rows, answers


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--categories", default=",".join(CATEGORIES))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--gpu-mem", type=float, default=0.92)
    ap.add_argument("--seqs", type=int, default=512)
    ap.add_argument("--thinking", choices=("high", "off"), default="high")
    args = ap.parse_args()

    categories = [c for c in args.categories.split(",") if c]
    limit = None if args.limit <= 0 else args.limit
    thinking = args.thinking == "high"

    isolate_rocm_worker(0)
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    llm = engine(args.model, seqs=args.seqs, gpu_mem=args.gpu_mem, worker_id=0)
    try:
        prompts, meta = [], []
        for category in categories:
            rows, answers = load_rows(category, limit)
            for row in rows:
                tools = [
                    {"type": "function",
                     "function": func | {"parameters": schema(func["parameters"])}}
                    for func in row["function"]
                ]
                messages = row["question"][0] if isinstance(row["question"][0], list) else row["question"]
                kwargs = {"tools": tools, "tokenize": False, "add_generation_prompt": True}
                if thinking:
                    kwargs["enable_thinking"] = True
                    kwargs["reasoning_effort"] = "high"
                else:
                    kwargs["enable_thinking"] = False
                try:
                    prompt = tok.apply_chat_template(messages, **kwargs)
                except TypeError:
                    kwargs.pop("enable_thinking", None)
                    kwargs.pop("reasoning_effort", None)
                    prompt = tok.apply_chat_template(messages, **kwargs)
                prompts.append(prompt)
                meta.append({"category": category, "id": row["id"],
                             "ground_truth": answers.get(row["id"])})
        encoded = [tok(p, add_special_tokens=False)["input_ids"] for p in prompts]
        caps = [max(1, min(16384, 32768 - len(ids) - 1)) for ids in encoded]
        outs = llm.generate(
            [{"prompt_token_ids": ids} for ids in encoded],
            [SamplingParams(temperature=0, max_tokens=c, seed=0) for c in caps],
            use_tqdm=True,
        )
        items = []
        for row, ids, out, cap in zip(meta, encoded, outs, caps):
            piece = out.outputs[0]
            text = piece.text
            predicted = parse_calls(text)
            correct, reason = grade(predicted, row["category"], row["ground_truth"])
            items.append({
                "id": row["id"], "category": row["category"],
                "correct": correct, "reason": reason,
                "n_calls": len(predicted),
                "finished": piece.finish_reason == "stop",
                "generated_tokens": len(piece.token_ids),
                "capped": len(piece.token_ids) >= cap,
                "tail": text[-400:],
            })
        summary = {
            "benchmark": "BFCL v4 (non-live single-turn)",
            "categories": categories,
            "n": len(items),
            "accuracy": round(sum(i["correct"] for i in items) / max(1, len(items)), 4),
            "by_category": {
                c: {
                    "n": sum(i["category"] == c for i in items),
                    "accuracy": round(
                        sum(i["correct"] for i in items if i["category"] == c)
                        / max(1, sum(i["category"] == c for i in items)), 4),
                }
                for c in categories
            },
            "finished": round(sum(i["finished"] for i in items) / max(1, len(items)), 4),
            "capped": round(sum(i["capped"] for i in items) / max(1, len(items)), 4),
            "model": args.model,
        }
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "final.json").write_text(
            json.dumps({"summary": summary, "items": items}, ensure_ascii=False, indent=1))
        print(json.dumps({"BFCL_V4_DONE": summary}, indent=2), flush=True)
    finally:
        close_engine(llm)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
