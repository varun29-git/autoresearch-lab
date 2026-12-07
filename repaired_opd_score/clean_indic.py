"""Unassisted Indic generation with explicit task/language coverage."""
from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any

WORK = Path("/root/w")


def _pred(text: str, n_opts: int) -> str | None:
    from spark_cpt.indic_letter_eval import pred_letter
    return pred_letter(text, n_opts)


def _rows(module, spec: dict, data: dict, code: str) -> list[dict]:
    rows = [dict(r) for r in data[code]["test"]]
    random.Random(module.SEED).shuffle(rows)
    n = spec.get("n")
    if n and len(rows) > n:
        rows = rows[:n]
    if not rows:
        raise ValueError(f"empty task/language cell: {code}")
    return rows


def run(task: str, langs: list[str], model_dir: Path, out: Path, *, cap: int,
        limit: int | None = None, shots: int | None = None,
        template_mode: str = "spark_thinking") -> dict[str, Any]:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    from spark_cpt import indic_letter_eval

    config = {k: v for k, v in
              json.loads((WORK / "engine_config.json").read_text()).items() if v is not None}
    context = int(config["max_model_len"])
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    module = indic_letter_eval.load_scorer(str(WORK / "indic_scripts" / "eval_indic_mcq.py"))
    if task not in module.TASKS:
        raise ValueError(f"unsupported Indic task: {task}")
    spec = module.TASKS[task]
    data = spec["loader"]()
    shots = int(os.environ.get("INDIC_SHOTS", spec.get("shots", 0) if shots is None else shots))
    if shots and task == "belebele_indic":
        raise ValueError("Belebele must be zero-shot")

    all_items = []
    llm = LLM(model=str(model_dir), dtype="bfloat16", trust_remote_code=True, **config)
    for code in langs:
        if code not in data or not data[code]["test"]:
            raise ValueError(f"missing dataset cell: {task}/{code}")
        rows = _rows(module, spec, data, code)
        if limit is not None:
            rows = rows[:limit]
        if shots and not data[code].get("val"):
            raise ValueError(f"five-shot requested but validation is empty: {task}/{code}")
        prefix = module.fewshot_prefix(data[code]["val"], shots) if shots else ""
        prompts = []
        for row in rows:
            text = prefix + module.fmt_item(row["q"], row["opts"]) + "\nGive the letter of the correct choice, and put that letter in \\boxed{}."
            if template_mode == "completion":
                rendered = text
            else:
                kwargs: dict[str, Any] = dict(tokenize=False, add_generation_prompt=True)
                if template_mode == "spark_thinking":
                    kwargs.update(enable_thinking=True, reasoning_effort="high")
                elif template_mode == "thinking":
                    kwargs.update(enable_thinking=True)
                elif template_mode == "reasoning":
                    kwargs.update(reasoning_effort="high")
                elif template_mode != "plain":
                    raise ValueError(f"unknown template_mode: {template_mode}")
                rendered = tokenizer.apply_chat_template(
                    [{"role": "user", "content": text}], **kwargs)
            prompts.append(tokenizer(rendered, add_special_tokens=False)["input_ids"])
        caps = [max(1, min(cap, context - len(ids) - 1)) for ids in prompts]
        outputs = llm.generate([TokensPrompt(prompt_token_ids=ids) for ids in prompts],
                               [SamplingParams(temperature=0, max_tokens=c, seed=i)
                                for i, c in enumerate(caps)], use_tqdm=True)
        for i, (row, ids, output) in enumerate(zip(rows, prompts, outputs)):
            piece = output.outputs[0]
            text = piece.text
            pred = _pred(text, len(row["opts"]))
            correct = bool(pred == module.LETTERS[row["ans"]])
            finished = piece.finish_reason == "stop"
            all_items.append({
                "task": task, "lang": code, "row_id": i, "sample_id": 0,
                "text": text, "token_ids": list(piece.token_ids),
                "pred": pred, "gold": module.LETTERS[row["ans"]],
                "raw": {"correct": correct},
                "stop_gated": {"correct": correct and finished},
                "finished": finished, "finish_reason": piece.finish_reason,
                "eos_emitted": bool(piece.token_ids and piece.token_ids[-1] == tokenizer.eos_token_id),
                "natural_closed": "</think>" in text,
                "capped": len(piece.token_ids) >= caps[i],
                "effective_cap": caps[i], "generated_tokens": len(piece.token_ids),
                "shots": shots,
            })
    cells = {}
    for code in langs:
        group = [i for i in all_items if i["lang"] == code]
        if not group:
            raise ValueError(f"no generated rows for {task}/{code}")
        cells[code] = {
            "n": len(group),
            "raw_correct": round(sum(i["raw"]["correct"] for i in group) / len(group), 4),
            "stop_gated_correct": round(sum(i["stop_gated"]["correct"] for i in group) / len(group), 4),
            "finished": round(sum(i["finished"] for i in group) / len(group), 4),
            "closed": round(sum(i["natural_closed"] for i in group) / len(group), 4),
            "capped": round(sum(i["capped"] for i in group) / len(group), 4),
        }
    summary = {
        "task": task, "protocol": "unassisted_indic_generation_v1",
        "langs": langs, "shots": shots, "n": len(all_items),
        "raw_correct": round(sum(i["raw"]["correct"] for i in all_items) / len(all_items), 4),
        "stop_gated_correct": round(sum(i["stop_gated"]["correct"] for i in all_items) / len(all_items), 4),
        "finished": round(sum(i["finished"] for i in all_items) / len(all_items), 4),
        "closed": round(sum(i["natural_closed"] for i in all_items) / len(all_items), 4),
        "capped": round(sum(i["capped"] for i in all_items) / len(all_items), 4),
        "cells": cells,
        "model": os.environ.get("EVAL_MODEL_S3"),
        "model_sha256": os.environ.get("EVAL_MODEL_SHA256"),
        "cap": cap, "context": context,
        "template_mode": template_mode,
    }
    out.mkdir(parents=True, exist_ok=True)
    blob = json.dumps({"summary": summary, "items": all_items}, ensure_ascii=False, separators=(",", ":"))
    tmp = out / "final.json.tmp"
    tmp.write_text(blob)
    tmp.replace(out / "final.json")
    with (out / "generations.jsonl").open("w") as handle:
        for item in all_items:
            handle.write(json.dumps({"lang": item["lang"], "row_id": item["row_id"],
                                     "text": item["text"], "token_ids": item["token_ids"]},
                                    ensure_ascii=False) + "\n")
    print(json.dumps({"ALL_DONE": summary}), flush=True)
    return summary
