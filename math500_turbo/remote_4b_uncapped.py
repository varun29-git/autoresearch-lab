"""Transplanted Spark 4B, original STEM prompts, natural EOS up to 256K context."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import time
import urllib.request

from remote_eval import upload

BATCH = 8
CONTEXT = 262144


def download(url, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=300) as response:
        path.write_bytes(response.read())


def tokens(tokenizer, row):
    return list(memoryview(__import__("base64").b64decode(row["prompt"])).cast("H"))


def metrics(items, seconds=None):
    lengths = sorted(item["generated_tokens"] for item in items)
    finished = [item for item in items if item["finished"]]
    thinking = [item for item in items if item["mode"] in ("low", "high")]

    def percentile(fraction):
        if not lengths:
            return None
        return lengths[min(len(lengths) - 1, math.ceil(fraction * len(lengths)) - 1)]

    generated = sum(lengths)
    return {
        "n": len(items),
        "accuracy": round(sum(item["correct"] for item in items) / max(1, len(items)), 6),
        "raw_accuracy": round(sum(item["raw_correct"] for item in items) / max(1, len(items)), 6),
        "accuracy_finished": round(sum(item["raw_correct"] for item in finished) / max(1, len(finished)), 6),
        "finished": round(len(finished) / max(1, len(items)), 6),
        "think_closed": round(sum(item["think_closed"] for item in thinking) / max(1, len(thinking)), 6) if thinking else None,
        "looped": round(sum(item["looped"] for item in items) / max(1, len(items)), 6),
        "generated_tokens": generated,
        "mean_tokens": round(generated / max(1, len(items)), 2),
        "mean_tokens_finished": round(sum(item["generated_tokens"] for item in finished) / max(1, len(finished)), 2),
        "p50_tokens": percentile(0.50), "p90_tokens": percentile(0.90),
        "p95_tokens": percentile(0.95), "p99_tokens": percentile(0.99),
        "max_tokens": lengths[-1] if lengths else 0,
        "generated_tokens_per_second": round(generated / seconds, 3) if seconds else None,
    }


def main():
    import torch
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify
    from specialist_rl.stem import extract_user_text, science_gold
    from spark_cpt.rl_rewards import looped

    work = Path("/root/w")
    results = work / "results"
    batches = results / "batches"
    batches.mkdir(parents=True, exist_ok=True)
    gate_path = work / "gate_en_stem.jsonl"
    answers_path = work / "teacher_answers.json"
    if not gate_path.exists():
        download(os.environ["GATE_GET_URL"], gate_path)
    if not answers_path.exists():
        download(os.environ["ANSWERS_GET_URL"], answers_path)
    rows = [json.loads(line) for line in gate_path.read_text().splitlines() if line.strip()]
    rows = [row for row in rows if row["pool"] in ("math", "science")]
    teacher_answers = json.loads(answers_path.read_text())
    if len(rows) != 350:
        raise RuntimeError(f"expected 350 math/science prompts, got {len(rows)}")
    science_ids = {row["id"] for row in rows if row["pool"] == "science"}
    if science_ids - set(teacher_answers):
        raise RuntimeError(f"missing science evidence: {sorted(science_ids - set(teacher_answers))}")

    tokenizer = AutoTokenizer.from_pretrained(work / "model", trust_remote_code=True)
    decoded = {row["id"]: tokenizer.decode(tokens(tokenizer, row), skip_special_tokens=False) for row in rows}
    golds = {}
    excluded = []
    valid_rows = []
    for row in rows:
        if row["pool"] == "science":
            gold, problem = science_gold(extract_user_text(decoded[row["id"]]), teacher_answers[row["id"]])
            if problem:
                excluded.append({"id": row["id"], "reason": problem})
                continue
            golds[row["id"]] = gold
        else:
            golds[row["id"]] = str(row["gold"])
        valid_rows.append(row)
    rows = valid_rows
    print(json.dumps({"scorable_rows": len(rows), "excluded": excluded}), flush=True)

    engine_args = {
        "model": str(work / "model"), "dtype": "bfloat16", "trust_remote_code": True,
        "max_model_len": CONTEXT, "gpu_memory_utilization": 0.94,
        "max_num_seqs": BATCH, "max_num_batched_tokens": 4096,
        "enable_prefix_caching": True, "enable_chunked_prefill": True,
        "generation_config": "vllm", "async_scheduling": True, "seed": 0,
        "compilation_config": {"mode": 3, "cudagraph_capture_sizes": [1, 2, 4, 8]},
    }
    print(json.dumps({"engine_args": {k: v for k, v in engine_args.items() if k != "model"}, "prompts": len(rows)}), flush=True)
    llm = LLM(**engine_args)
    extraction = [LatexExtractionConfig(boxed_match_priority=0), ExprExtractionConfig()]
    items = []
    started = time.perf_counter()

    for offset in range(0, len(rows), BATCH):
        batch_path = batches / f"{offset // BATCH:05d}.jsonl"
        if batch_path.exists():
            batch = [json.loads(line) for line in batch_path.read_text().splitlines() if line.strip()]
            items.extend(batch)
            print(json.dumps({"resume_batch": offset // BATCH, "seen": len(items)}), flush=True)
            continue
        chunk = rows[offset:offset + BATCH]
        prompts = [tokens(tokenizer, row) for row in chunk]
        if any(len(ids) >= CONTEXT for ids in prompts):
            raise RuntimeError("prompt exceeds 256K context")
        sampling = [SamplingParams(
            temperature=1.0, top_p=0.95, top_k=-1,
            max_tokens=CONTEXT - len(ids) - 1,
            seed=int(hashlib.sha256(row["id"].encode()).hexdigest()[:12], 16),
        ) for row, ids in zip(chunk, prompts)]
        outputs = llm.generate([TokensPrompt(prompt_token_ids=ids) for ids in prompts], sampling, use_tqdm=False)
        batch = []
        for row, ids, output in zip(chunk, prompts, outputs):
            piece = output.outputs[0]
            text = piece.text
            finished = piece.finish_reason == "stop"
            if row["pool"] == "math":
                try:
                    answer = text.split("</think>")[-1]
                    raw = bool(verify(parse(golds[row["id"]]), parse(answer, extraction_config=extraction), timeout_seconds=5))
                except Exception:
                    raw = False
                pred = None
            else:
                from specialist_rl.stem import _terminal_answer
                pred, problem = _terminal_answer(text)
                raw = pred == golds[row["id"]]
            batch.append({
                "id": row["id"], "pool": row["pool"], "mode": row["mode"], "source": row["source"],
                "prompt_tokens": len(ids), "generated_tokens": len(piece.token_ids),
                "finish_reason": piece.finish_reason, "finished": finished,
                "think_closed": "</think>" in text, "looped": looped(text),
                "raw_correct": raw, "correct": raw and finished, "prediction": pred,
                "gold": golds[row["id"]], "generation": text,
            })
        with batch_path.open("w") as handle:
            for item in batch:
                handle.write(json.dumps(item, ensure_ascii=False) + "\n")
        items.extend(batch)
        elapsed = time.perf_counter() - started
        summary = {
            "status": "running", "seen": len(items), "expected": len(rows), "excluded": excluded, "seconds": round(elapsed, 2),
            "overall": metrics(items, elapsed),
            "by_pool": {pool: metrics([item for item in items if item["pool"] == pool], elapsed)
                        for pool in ("math", "science") if any(item["pool"] == pool for item in items)},
            "by_mode": {mode: metrics([item for item in items if item["mode"] == mode], elapsed)
                        for mode in ("high", "low", "off") if any(item["mode"] == mode for item in items)},
        }
        summary_path = results / "summary.json"
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=1))
        upload(summary_path, "SUMMARY_PUT_URL")
        upload(batch_path, f"BATCH_PUT_URL_{offset // BATCH:05d}")
        print(json.dumps({"seen": len(items), "seconds": round(elapsed, 1), "overall": summary["overall"]}), flush=True)

    elapsed = time.perf_counter() - started
    final = {
        "status": "complete", "seen": len(items), "expected": len(rows), "excluded": excluded, "seconds": round(elapsed, 2),
        "model": "XHToken/Spark-X2.6-4B transplanted to 65,536 rows",
        "context": CONTEXT, "response_cap": "natural EOS or 262,144-token total context; no RL cap",
        "decoding": {"temperature": 1.0, "top_p": 0.95, "top_k": -1, "samples_per_prompt": 1},
        "engine_args": {k: v for k, v in engine_args.items() if k != "model"},
        "overall": metrics(items, elapsed),
        "by_pool": {pool: metrics([item for item in items if item["pool"] == pool], elapsed)
                    for pool in ("math", "science")},
        "by_mode": {mode: metrics([item for item in items if item["mode"] == mode], elapsed)
                    for mode in ("high", "low", "off")},
        "by_pool_mode": {f"{pool}/{mode}": metrics([item for item in items if item["pool"] == pool and item["mode"] == mode], elapsed)
                         for pool in ("math", "science") for mode in ("high", "low", "off")
                         if any(item["pool"] == pool and item["mode"] == mode for item in items)},
    }
    final_path = results / "final.json"
    final_path.write_text(json.dumps(final, ensure_ascii=False, indent=1))
    upload(final_path, "FINAL_PUT_URL")
    print(json.dumps({"ALL_DONE": final}), flush=True)


if __name__ == "__main__":
    main()
