"""MATH-500 with independent sampled draws and loop diagnostics.

Companion to ``math500_turbo/remote_eval.py``: same high-effort template, same
math_verify scorer, but temperature sampling instead of greedy. This is the
stress test for whether the output-head repair survives sampling.
"""
from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path

WORK = Path("/root/w")
LIMIT = int(os.environ.get("MATH_LIMIT", "500"))
SAMPLES = int(os.environ.get("MATH_SAMPLES", "4"))
TEMPERATURE = float(os.environ.get("MATH_TEMPERATURE", "1.0"))
TOP_P = float(os.environ.get("MATH_TOP_P", "0.95"))
SEED = int(os.environ.get("MATH_SEED", "1234"))


def ngram_repeat(ids: list[int], n: int = 8, min_count: int = 3) -> float:
    if len(ids) <= n:
        return 0.0
    grams = Counter(tuple(ids[i:i + n]) for i in range(len(ids) - n + 1))
    repeated = sum(count for count in grams.values() if count >= min_count)
    return round(repeated / max(1, len(ids) - n + 1), 4)


def tail_loop(ids: list[int], window: int = 128, n: int = 16) -> bool:
    tail = ids[-window:]
    if len(tail) < 2 * n:
        return False
    grams = Counter(tuple(tail[i:i + n]) for i in range(len(tail) - n + 1))
    return any(count >= 3 for count in grams.values())


def run(out: Path) -> dict:
    from datasets import load_dataset
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    from importlib.metadata import version
    from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify

    import remote_eval
    from spark_cpt.chat_eval import math_match

    extraction = [LatexExtractionConfig(boxed_match_priority=0), ExprExtractionConfig()]

    def verified(text: str, gold: str) -> bool:
        try:
            answer = text.split("</think>")[-1]
            return bool(verify(parse(str(gold)), parse(answer, extraction_config=extraction),
                               timeout_seconds=5))
        except Exception:
            return False

    config = {key: value for key, value in
              json.loads((WORK / "engine_config.json").read_text()).items() if value is not None}
    context = int(config["max_model_len"])
    rows = list(load_dataset("HuggingFaceH4/MATH-500", split="test"))[:LIMIT]
    model_dir = WORK / "model"
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    prompts = [remote_eval.render(tokenizer, row["problem"]) for row in rows]
    encoded = [tokenizer(prompt, add_special_tokens=False)["input_ids"] for prompt in prompts]
    print(json.dumps({"sampled_math": {"n": len(rows), "samples": SAMPLES,
                                       "temperature": TEMPERATURE, "top_p": TOP_P,
                                       "context": context}}), flush=True)

    engine_args = {"model": str(model_dir), "dtype": "bfloat16", "trust_remote_code": True}
    engine_args.update(config)
    llm = LLM(**engine_args)
    requests, params = [], []
    for sample in range(SAMPLES):
        for ids in encoded:
            requests.append(TokensPrompt(prompt_token_ids=ids))
            params.append(SamplingParams(
                temperature=TEMPERATURE, top_p=TOP_P, top_k=-1,
                max_tokens=max(1, context - len(ids) - 1), seed=SEED + sample))
    outputs = llm.generate(requests, params, use_tqdm=True)

    items = []
    for index, output in enumerate(outputs):
        sample, i = divmod(index, len(rows))
        piece = output.outputs[0]
        text = piece.text
        correct = verified(text, rows[i]["answer"])
        ids = list(piece.token_ids)
        items.append({
            "i": i, "sample": sample,
            "correct": correct,
            "legacy_correct": bool(math_match(text, rows[i]["answer"])),
            "finished": piece.finish_reason == "stop",
            "closed": "</think>" in text,
            "capped": len(ids) >= context - len(encoded[i]) - 1,
            "repeat8": ngram_repeat(ids),
            "tail_loop": tail_loop(ids),
            "prompt_tokens": len(encoded[i]),
            "generated_tokens": len(ids),
            "finish_reason": piece.finish_reason,
            "tail": text[-240:],
        })

    by_problem: dict[int, list[bool]] = {}
    for item in items:
        by_problem.setdefault(item["i"], []).append(item["correct"])
    correct = sum(item["correct"] for item in items)
    summary = {
        "dataset": "HuggingFaceH4/MATH-500",
        "scorer": "math_verify",
        "n": len(rows),
        "samples": SAMPLES,
        "accuracy": round(correct / max(1, len(items)), 4),
        "pass_at_k": round(sum(any(values) for values in by_problem.values()) /
                           max(1, len(by_problem)), 4),
        "closed": round(sum(item["closed"] for item in items) / max(1, len(items)), 4),
        "unfinished": round(sum(not item["finished"] for item in items) / max(1, len(items)), 4),
        "capped": round(sum(item["capped"] for item in items) / max(1, len(items)), 4),
        "repeat8": round(sum(item["repeat8"] for item in items) / max(1, len(items)), 4),
        "tail_loop": round(sum(item["tail_loop"] for item in items) / max(1, len(items)), 4),
        "avg_generated_tokens": round(sum(item["generated_tokens"] for item in items) /
                                      max(1, len(items)), 1),
        "context": context,
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "thinking": "high",
        "decoding": "sampled",
        "vllm": version("vllm"),
    }
    final = {"model": os.environ.get("EVAL_MODEL_S3"),
             "model_sha256": os.environ.get("EVAL_MODEL_SHA256"),
             "engine_args": {k: v for k, v in engine_args.items() if k != "model"},
             "summary": summary, "items": items}
    out.mkdir(parents=True, exist_ok=True)
    (out / "final.json").write_text(json.dumps(final, ensure_ascii=False, indent=1))
    remote_eval.upload(out / "final.json", "FINAL_PUT_URL")
    print(json.dumps({"ALL_DONE": summary}), flush=True)
    return summary
