"""Native Spark prompting with official BFCL AST scoring."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

try:
    from .official_bfcl import score as official_score
except ImportError:
    from official_bfcl import score as official_score

WORK = Path("/root/w")
REPO = "gorilla-llm/Berkeley-Function-Calling-Leaderboard"
CALL = re.compile(r"<tool_call>(.*?)</tool_call>", re.S)
ARG = re.compile(r"<arg_key>(.*?)</arg_key><arg_value>(.*?)</arg_value>", re.S)


def _schema(params: dict) -> dict:
    kinds = {"dict": "object", "float": "number", "tuple": "array", "any": "string"}
    out = dict(params)
    if "type" in out:
        out["type"] = kinds.get(out["type"], out["type"])
    if "properties" in out:
        out["properties"] = {k: _schema(v) for k, v in out["properties"].items()}
    if "items" in out:
        out["items"] = _schema(out["items"])
    return out


def _value(text: str) -> Any:
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def parse_calls(text: str) -> tuple[list[dict], str | None]:
    """Parse only well-formed native tool blocks; preserve parse errors."""
    body = text.split("</think>")[-1]
    calls = []
    for block in CALL.findall(body):
        head = block.split("<arg_key>", 1)[0].strip().strip('"\'')
        if not head:
            return [], "empty_function_name"
        args = {}
        for key, val in ARG.findall(block):
            key = key.strip()
            if key in args:
                return [], "duplicate_argument_key"
            args[key] = _value(val)
        calls.append({head: args})
    if not calls and ("<tool_call>" in body or "<arg_key>" in body):
        return [], "malformed_tool_block"
    return calls, None


def _load(category: str, revision: str | None = None):
    from huggingface_hub import hf_hub_download

    def read(name: str):
        kwargs = {"repo_type": "dataset"}
        if revision:
            kwargs["revision"] = revision
        path = hf_hub_download(REPO, name, **kwargs)
        return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]

    rows = read(f"BFCL_v3_{category}.json")
    answers = {}
    if category != "irrelevance":
        answers = {r["id"]: r["ground_truth"]
                   for r in read(f"possible_answer/BFCL_v3_{category}.json")}
    return rows, answers


def run(categories: list[str], model_dir: Path, out: Path, *, cap: int,
        limit: int | None = None, revision: str | None = None) -> dict[str, Any]:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    config = {k: v for k, v in
              json.loads((WORK / "engine_config.json").read_text()).items() if v is not None}
    context = int(config["max_model_len"])
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    records = []
    for category in categories:
        if category not in {"multiple", "parallel", "irrelevance"}:
            raise ValueError(f"unsupported BFCL category: {category}")
        rows, answers = _load(category, revision)
        if limit is not None:
            rows = rows[:limit]
        if not rows:
            raise ValueError(f"BFCL category {category} selected zero rows")
        for row in rows:
            if category != "irrelevance" and row["id"] not in answers:
                raise ValueError(f"missing gold answer: {row['id']}")
            tools = [{"type": "function",
                      "function": func | {"parameters": _schema(func["parameters"])}}
                     for func in row["function"]]
            messages = row["question"][0] if isinstance(row["question"][0], list) else row["question"]
            prompt = tokenizer.apply_chat_template(
                messages, tools=tools, tokenize=False, add_generation_prompt=True,
                enable_thinking=True, reasoning_effort="high")
            ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
            records.append({"category": category, "row": row, "answers": answers.get(row["id"]),
                            "ids": ids, "prompt": prompt})
    llm = LLM(model=str(model_dir), dtype="bfloat16", trust_remote_code=True, **config)
    outputs = llm.generate(
        [TokensPrompt(prompt_token_ids=r["ids"]) for r in records],
        [SamplingParams(temperature=0, max_tokens=max(1, min(cap, context - len(r["ids"]) - 1)))
         for r in records], use_tqdm=True)

    items = []
    for record, output in zip(records, outputs):
        piece = output.outputs[0]
        text = piece.text
        calls, parse_error = parse_calls(text)
        category = record["category"]
        if category == "irrelevance":
            correct = not calls
            reason = "no_call" if correct else "extra_call"
            details = {"valid": correct}
        else:
            details = official_score(category, record["row"]["function"], calls,
                                     record["answers"])
            correct = bool(details.get("valid"))
            reason = details.get("error_type", "ok")
        finished = piece.finish_reason == "stop"
        items.append({
            "category": category, "id": record["row"]["id"],
            "row_id": len(items), "sample_id": 0,
            "text": text, "token_ids": list(piece.token_ids),
            "calls": calls, "parse_error": parse_error,
            "raw": {"correct": correct}, "stop_gated": {"correct": correct and finished},
            "finished": finished, "finish_reason": piece.finish_reason,
            "eos_emitted": bool(piece.token_ids and piece.token_ids[-1] == tokenizer.eos_token_id),
            "natural_closed": "</think>" in text,
            "capped": len(piece.token_ids) >= min(cap, context - len(record["ids"]) - 1),
            "generated_tokens": len(piece.token_ids),
            "prompt_tokens": len(record["ids"]),
            "scorer": "official_bfcl_ast_checker",
            "scorer_reason": reason,
        })
    cells = {}
    for category in categories:
        group = [i for i in items if i["category"] == category]
        cells[category] = {
            "n": len(group),
            "raw_correct": round(sum(i["raw"]["correct"] for i in group) / len(group), 4),
            "stop_gated_correct": round(sum(i["stop_gated"]["correct"] for i in group) / len(group), 4),
            "no_call_rate": round(sum(not i["calls"] for i in group) / len(group), 4),
        }
    summary = {
        "task": "bfcl", "categories": categories, "n": len(items),
        "raw_correct": round(sum(i["raw"]["correct"] for i in items) / len(items), 4),
        "stop_gated_correct": round(sum(i["stop_gated"]["correct"] for i in items) / len(items), 4),
        "finished": round(sum(i["finished"] for i in items) / len(items), 4),
        "closed": round(sum(i["natural_closed"] for i in items) / len(items), 4),
        "capped": round(sum(i["capped"] for i in items) / len(items), 4),
        "cells": cells,
        "scorer": "official_bfcl_ast_checker",
        "dataset_repo": REPO, "dataset_revision": revision or "unpinned",
        "model": os.environ.get("EVAL_MODEL_S3"),
        "model_sha256": os.environ.get("EVAL_MODEL_SHA256"),
        "cap": cap, "context": context,
    }
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "final.json.tmp"
    tmp.write_text(json.dumps({"summary": summary, "items": items}, ensure_ascii=False,
                              separators=(",", ":")))
    tmp.replace(out / "final.json")
    with (out / "generations.jsonl").open("w") as handle:
        for item in items:
            handle.write(json.dumps({"id": item["id"], "category": item["category"],
                                     "text": item["text"], "token_ids": item["token_ids"]},
                                    ensure_ascii=False) + "\n")
    print(json.dumps({"ALL_DONE": summary}), flush=True)
    return summary
