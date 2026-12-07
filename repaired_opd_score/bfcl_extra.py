"""BFCL v3 multiple / parallel / irrelevance scorer for Spark chat models.

Complements ``spark_cpt.chat_eval.bfcl_simple``: that scorer accepts exactly one
tool call, so it cannot grade multi-call or "do not call" categories. This one
uses the official BFCL v3 data and a multi-call, order-insensitive AST-style
match, reusing the repository's CALL/ARG parsing and ``same`` value comparison.

Generation uses the repo's measured 16,384-token engine config. Standard BFCL
generates at 4,096 tokens, but thinking models are evaluated with larger budgets;
16,384 is this campaign's non-MATH cap and is ~4x the standard allowance, so the
generations are not cut off at the tool call.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
import statistics
from collections import Counter

WORK = Path("/root/w")
REPO = "gorilla-llm/Berkeley-Function-Calling-Leaderboard"

CALL = re.compile(r"<tool_call>(.*?)</tool_call>", re.S)
ARG = re.compile(r"<arg_key>(.*?)</arg_key><arg_value>(.*?)</arg_value>", re.S)


def schema(params: dict) -> dict:
    """BFCL's Python-flavoured types to JSON schema types."""
    kinds = {"dict": "object", "float": "number", "tuple": "array", "any": "string"}
    out = dict(params)
    if "type" in out:
        out["type"] = kinds.get(out["type"], out["type"])
    for key in ("properties",):
        if key in out:
            out[key] = {k: schema(v) for k, v in out[key].items()}
    if "items" in out:
        out["items"] = schema(out["items"])
    return out


def value(text: str):
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def same(a, b) -> bool:
    if isinstance(b, str) and isinstance(a, str):
        return a.strip().lower() == b.strip().lower()
    if isinstance(b, (int, float)) and isinstance(a, (int, float)) and not isinstance(a, bool):
        return float(a) == float(b)
    if isinstance(b, list) and isinstance(a, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(b, dict) and isinstance(a, dict):
        return all(k in a and any(same(a[k], v) for v in (vals if isinstance(vals, list) else [vals]))
                   for k, vals in b.items() if not (isinstance(vals, list) and "" in vals and k not in a))
    return a == b


def parse_calls(text: str) -> list[dict]:
    """Parse all <tool_call> blocks after the thinking trace."""
    body = text.split("</think>")[-1]
    calls = []
    for block in CALL.findall(body):
        head = block.split("<arg_key>", 1)[0].strip().strip('"\'')
        args = {key.strip(): value(val) for key, val in ARG.findall(block)}
        calls.append({"name": head, "args": args})
    return calls


def call_matches(call: dict, gold: dict) -> tuple[bool, str]:
    if call["name"] != gold["name"]:
        return False, "name"
    expected = gold["args"]
    provided = call["args"]
    allowed = set(expected)
    extra = set(provided) - allowed
    if extra:
        return False, "unknown_arg:" + ",".join(sorted(extra))
    for key, options in expected.items():
        if key not in provided:
            if "" in options:
                continue
            return False, "missing:" + key
        if not any(same(provided[key], option) for option in options if option != ""):
            return False, "value:" + key
    return True, "ok"


def match_all(predicted: list[dict], gold: list[dict]) -> tuple[bool, str]:
    """Order-insensitive one-to-one match, including duplicate function names."""
    if len(predicted) != len(gold):
        return False, f"calls={len(predicted)}/{len(gold)}"
    remaining = list(gold)
    reasons = []
    for call in predicted:
        index = next((i for i, target in enumerate(remaining)
                      if call_matches(call, target)[0]), None)
        if index is None:
            best = max((call_matches(call, target)[1] for target in remaining),
                       key=lambda reason: reason != "name", default="none")
            return False, best
        remaining.pop(index)
        reasons.append("ok")
    return True, "ok"


def gold_calls(answer: dict) -> list[dict]:
    """Normalize a BFCL ground_truth entry into a list of {name,args} calls."""
    calls = []
    for name, args in answer.items():
        calls.append({"name": name, "args": {key: list(vals) for key, vals in args.items()}})
    return calls


def grade(predicted: list[dict], category: str, ground_truth: list[dict] | None) -> tuple[bool, str]:
    if category == "irrelevance":
        return (not predicted, "no_call" if not predicted else "extra_call")
    if not ground_truth:
        return False, "missing_gold"
    if category == "parallel":
        # parallel ground_truth is the full list of calls, not alternatives.
        gold = [call for entry in ground_truth for call in gold_calls(entry)]
        return match_all(predicted, gold)
    # multiple ground_truth is a list of alternative call-sets.
    best_reason = "no_match"
    for alternative in ground_truth:
        ok, reason = match_all(predicted, gold_calls(alternative))
        if ok:
            return True, "ok"
        best_reason = reason
    return False, best_reason


def load_rows(category: str, limit: int):
    from huggingface_hub import hf_hub_download

    def load(name: str):
        path = hf_hub_download(REPO, name, repo_type="dataset")
        return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]

    questions = load(f"BFCL_v3_{category}.json")
    if limit is not None:
        questions = questions[:limit]
    if not questions:
        raise ValueError(f"BFCL category {category} selected zero rows")
    answers = {}
    if category != "irrelevance":
        answers = {row["id"]: row["ground_truth"] for row in
                   load(f"possible_answer/BFCL_v3_{category}.json")}
    return questions, answers


def run(out: Path) -> dict:
    from datasets import load_dataset  # noqa: F401  (kept for dependency parity)
    from huggingface_hub import hf_hub_download  # noqa: F401
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    import remote_eval

    categories = [x for x in os.environ.get(
        "BFCL_CATEGORIES", "multiple,parallel,irrelevance").split(",") if x]
    limit_value = int(os.environ.get("BFCL_LIMIT", "0"))
    limit = None if limit_value <= 0 else limit_value
    config = {key: value for key, value in
              json.loads((WORK / "engine_config.json").read_text()).items() if value is not None}
    context = int(config["max_model_len"])
    tokenizer = AutoTokenizer.from_pretrained(WORK / "model", trust_remote_code=True)

    prompts, meta = [], []
    for category in categories:
        questions, answers = load_rows(category, limit)
        for row in questions:
            tools = [{"type": "function",
                      "function": func | {"parameters": schema(func["parameters"])}}
                     for func in row["function"]]
            messages = row["question"][0] if isinstance(row["question"][0], list) else row["question"]
            prompt = tokenizer.apply_chat_template(
                messages, tools=tools, tokenize=False, add_generation_prompt=True,
                enable_thinking=True, reasoning_effort="high")
            prompts.append(prompt)
            meta.append({"category": category, "id": row["id"],
                         "ground_truth": answers.get(row["id"])})
    encoded = [tokenizer(prompt, add_special_tokens=False)["input_ids"] for prompt in prompts]
    print(json.dumps({"bfcl_extra": {"categories": categories, "n": len(prompts),
                                     "cap": context}}), flush=True)
    llm = LLM(model=str(WORK / "model"), dtype="bfloat16", trust_remote_code=True, **config)
    params = [SamplingParams(temperature=0.0, max_tokens=max(1, context - len(ids) - 1),
                             seed=0) for ids in encoded]
    outputs = llm.generate([TokensPrompt(prompt_token_ids=ids) for ids in encoded],
                           params, use_tqdm=True)

    items = []
    for row, ids, output in zip(meta, encoded, outputs):
        piece = output.outputs[0]
        text = piece.text
        predicted = parse_calls(text)
        correct, reason = grade(predicted, row["category"], row["ground_truth"])
        items.append({
            "id": row["id"], "category": row["category"],
            "correct": correct, "reason": reason,
            "n_calls": len(predicted), "calls": predicted,
            "finished": piece.finish_reason == "stop",
            "finish_reason": piece.finish_reason,
            "closed": "</think>" in text,
            "generated_tokens": len(piece.token_ids),
            "prompt_tokens": len(ids),
            "capped": len(piece.token_ids) >= context - len(ids) - 1,
            "tail": text[-600:],
        })

    summary = {
        "benchmark": "BFCL v3",
        "categories": categories,
        "scorer": "AST-style multi-call match (order-insensitive)",
        "n": len(items),
        "accuracy": round(sum(i["correct"] for i in items) / max(1, len(items)), 4),
        "by_category": {
            category: {
                "n": sum(i["category"] == category for i in items),
                "accuracy": round(sum(i["correct"] for i in items if i["category"] == category) /
                                  max(1, sum(i["category"] == category for i in items)), 4),
                "no_call_rate": round(sum(i["n_calls"] == 0 for i in items
                                          if i["category"] == category) /
                                      max(1, sum(i["category"] == category for i in items)), 4),
            } for category in categories
        },
        "reason_counts": dict(Counter(i["reason"] for i in items)),
        "closed": round(sum(i["closed"] for i in items) / max(1, len(items)), 4),
        "unfinished": round(sum(not i["finished"] for i in items) / max(1, len(items)), 4),
        "capped": round(sum(i["capped"] for i in items) / max(1, len(items)), 4),
        "generated_tokens_mean": round(statistics.mean(i["generated_tokens"] for i in items), 1),
        "context": context,
        "thinking": "high",
        "model": os.environ.get("EVAL_MODEL_S3"),
        "model_sha256": os.environ.get("EVAL_MODEL_SHA256"),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "final.json").write_text(json.dumps({"summary": summary, "items": items},
                                               ensure_ascii=False, indent=1))
    remote_eval.upload(out / "final.json", "FINAL_PUT_URL")
    print(json.dumps({"ALL_DONE": summary}), flush=True)
    return summary
