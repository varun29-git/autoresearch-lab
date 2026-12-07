"""IFBench generation diagnostic: regenerate a subset, save the text, and report
why the 4,096-token cap and low strict score occur.

This is deliberately separate from the published IFBench run so that run stays
untouched. The published run did not store generation text (only strict/loose/
finished), which is why this diagnostic is needed.
"""
from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path
import statistics
import sys

WORK = Path("/root/w")
N = int(os.environ.get("IFBENCH_N", "100"))
CAP = int(os.environ.get("IFBENCH_CAP", "16384"))


def ngram_repeat(ids: list[int], n: int = 8, min_count: int = 3) -> float:
    if len(ids) <= n:
        return 0.0
    grams = Counter(tuple(ids[i:i + n]) for i in range(len(ids) - n + 1))
    return round(sum(c for c in grams.values() if c >= min_count) /
                 max(1, len(ids) - n + 1), 4)


def run(out: Path) -> dict:
    from datasets import load_dataset
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    sys.path.insert(0, str(WORK / "IFBench"))
    from evaluation_lib import (InputExample, test_instruction_following_loose,
                                test_instruction_following_strict)

    config = {key: value for key, value in
              json.loads((WORK / "engine_config.json").read_text()).items() if value is not None}
    rows = list(load_dataset("allenai/IFBench_test", split="train"))[:N]
    tokenizer = AutoTokenizer.from_pretrained(WORK / "model", trust_remote_code=True)
    prompts = [tokenizer.apply_chat_template(
        [{"role": "user", "content": row["prompt"]}], tokenize=False,
        add_generation_prompt=True, enable_thinking=True, reasoning_effort="high") for row in rows]
    encoded = [tokenizer(prompt, add_special_tokens=False)["input_ids"] for prompt in prompts]
    print(json.dumps({"ifbench_diag": {"n": len(rows), "cap": CAP,
                                       "context": config["max_model_len"]}}), flush=True)
    llm = LLM(model=str(WORK / "model"), dtype="bfloat16", trust_remote_code=True, **config)
    params = [SamplingParams(temperature=1.0, top_p=0.95, max_tokens=CAP,
                             seed=1234 + i) for i in range(len(rows))]
    outputs = llm.generate([TokensPrompt(prompt_token_ids=ids) for ids in encoded],
                           params, use_tqdm=True)

    items = []
    per_instruction = Counter()
    per_instruction_total = Counter()
    for i, (row, out_piece) in enumerate(zip(rows, outputs)):
        piece = out_piece.outputs[0]
        text = piece.text
        answer = text.split("</think>")[-1].strip()
        kwargs = [{key: value for key, value in dict(raw).items() if value is not None}
                  for raw in row["kwargs"]]
        example = InputExample(key=0, instruction_id_list=list(row["instruction_id_list"]),
                               prompt=row["prompt"], kwargs=kwargs)
        mapping = {row["prompt"]: answer}
        strict = test_instruction_following_strict(example, mapping)
        loose = test_instruction_following_loose(example, mapping)
        follows = list(strict.follow_instruction_list)
        for name, ok in zip(row["instruction_id_list"], follows):
            per_instruction_total[name] += 1
            per_instruction[name] += bool(ok)
        ids_out = list(piece.token_ids)
        items.append({
            "i": i,
            "key": str(row["key"]),
            "strict": bool(strict.follow_all_instructions),
            "loose": bool(loose.follow_all_instructions),
            "instruction_ids": list(row["instruction_id_list"]),
            "instruction_ok": follows,
            "finished": piece.finish_reason == "stop",
            "finish_reason": piece.finish_reason,
            "closed": "</think>" in text,
            "generated_tokens": len(ids_out),
            "prompt_tokens": len(encoded[i]),
            "answer_chars": len(answer),
            "repeat8": ngram_repeat(ids_out),
            "tail": text[-1200:],
        })

    finished = [item for item in items if item["finished"]]
    unfinished = [item for item in items if not item["finished"]]
    lengths = [item["generated_tokens"] for item in items]
    summary = {
        "n": len(items),
        "strict": round(sum(i["strict"] for i in items) / max(1, len(items)), 4),
        "loose": round(sum(i["loose"] for i in items) / max(1, len(items)), 4),
        "unfinished": len(unfinished) / max(1, len(items)),
        "finished_n": len(finished),
        "strict_finished": round(sum(i["strict"] for i in finished) / max(1, len(finished)), 4),
        "strict_unfinished": round(sum(i["strict"] for i in unfinished) / max(1, len(unfinished)), 4),
        "closed": round(sum(i["closed"] for i in items) / max(1, len(items)), 4),
        "closed_unfinished": round(sum(i["closed"] for i in unfinished) /
                                   max(1, len(unfinished)), 4),
        "finish_reasons": dict(Counter(i["finish_reason"] for i in items)),
        "generated_tokens_mean": round(statistics.mean(lengths), 1),
        "generated_tokens_p50": statistics.median(lengths),
        "generated_tokens_p95": sorted(lengths)[int(0.95 * (len(lengths) - 1))],
        "generated_tokens_max": max(lengths),
        "capped": round(sum(i["generated_tokens"] >= CAP for i in items) / max(1, len(items)), 4),
        "repeat8": round(sum(i["repeat8"] for i in items) / max(1, len(items)), 4),
        "answer_chars_mean": round(statistics.mean(i["answer_chars"] for i in items), 1),
        "by_instruction": {
            name: {"n": per_instruction_total[name],
                   "strict": round(per_instruction[name] / per_instruction_total[name], 4)}
            for name in sorted(per_instruction_total)
        },
        "cap": CAP,
        "thinking": "high",
        "model": os.environ.get("EVAL_MODEL_S3"),
        "model_sha256": os.environ.get("EVAL_MODEL_SHA256"),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "final.json").write_text(json.dumps({"summary": summary, "items": items}, indent=1))
    with (out / "generations.jsonl").open("w") as handle:
        for i, output in enumerate(outputs):
            handle.write(json.dumps({"i": i, "text": output.outputs[0].text},
                                    ensure_ascii=False) + "\n")
    print(json.dumps({"ALL_DONE": summary}), flush=True)
    return summary
