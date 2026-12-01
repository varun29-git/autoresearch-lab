"""Transplanted Spark 4B on MATH-500 and GPQA-Diamond with natural EOS."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import time

from remote_4b_uncapped import metrics
from remote_eval import upload

BATCH = 8
CONTEXT = 262144


def render(tokenizer, text):
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": text}], tokenize=False,
        add_generation_prompt=True, enable_thinking=True, reasoning_effort="high",
    )
    if not prompt.endswith("<think>"):
        raise RuntimeError("high thinking was not enabled")
    return prompt


def main():
    import torch
    from datasets import load_dataset
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify
    from specialist_rl.stem import _terminal_answer
    from spark_cpt.chat_eval import BOXED_CHOICE
    from spark_cpt.rl_rewards import looped

    work = Path("/root/w")
    results = work / "results"
    batches = results / "batches"
    batches.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(work / "model", trust_remote_code=True)
    rows = []
    for index, row in enumerate(load_dataset("HuggingFaceH4/MATH-500", split="test")):
        text = str(row["problem"]).strip() + "\nPut the final answer in \\boxed{}."
        rows.append({"id": f"math500/{index}", "pool": "math500", "mode": "high", "source": "HuggingFaceH4/MATH-500",
                     "gold": str(row["answer"]), "text": render(tokenizer, text),
                     "metadata": {"subject": row.get("subject"), "level": row.get("level")}})
    gpqa = list(load_dataset("hendrydong/gpqa_diamond_mc", split="test"))
    if len(gpqa) != 198:
        raise RuntimeError(f"expected 198 GPQA rows, got {len(gpqa)}")
    for index, row in enumerate(gpqa):
        labels = BOXED_CHOICE.findall(str(row.get("solution") or ""))
        if not labels:
            raise RuntimeError(f"GPQA row {index} has no boxed answer")
        text = str(row["problem"]).strip() + "\nGive the letter of the correct choice, and put that letter in \\boxed{}."
        rows.append({"id": f"gpqa/{index}", "pool": "gpqa", "mode": "high", "source": "GPQA-Diamond",
                     "gold": labels[-1], "text": render(tokenizer, text), "metadata": {}})
    if len(rows) != 698:
        raise RuntimeError(f"expected 698 rows, got {len(rows)}")
    encoded = [tokenizer(row["text"], add_special_tokens=False)["input_ids"] for row in rows]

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
            items.extend(json.loads(line) for line in batch_path.read_text().splitlines() if line.strip())
            continue
        chunk = rows[offset:offset + BATCH]
        prompts = encoded[offset:offset + BATCH]
        sampling = [SamplingParams(
            temperature=1.0, top_p=0.95, top_k=-1, max_tokens=CONTEXT - len(ids) - 1,
            seed=int(hashlib.sha256(row["id"].encode()).hexdigest()[:12], 16),
        ) for row, ids in zip(chunk, prompts)]
        outputs = llm.generate([TokensPrompt(prompt_token_ids=ids) for ids in prompts], sampling, use_tqdm=False)
        batch = []
        for row, ids, output in zip(chunk, prompts, outputs):
            piece = output.outputs[0]
            text = piece.text
            finished = piece.finish_reason == "stop"
            if row["pool"] == "math500":
                try:
                    answer = text.split("</think>")[-1]
                    raw = bool(verify(parse(row["gold"]), parse(answer, extraction_config=extraction), timeout_seconds=5))
                except Exception:
                    raw = False
                pred = None
            else:
                pred, problem = _terminal_answer(text)
                raw = pred == row["gold"]
            batch.append({
                "id": row["id"], "pool": row["pool"], "mode": "high", "source": row["source"],
                **row["metadata"], "prompt_tokens": len(ids), "generated_tokens": len(piece.token_ids),
                "finish_reason": piece.finish_reason, "finished": finished,
                "think_closed": "</think>" in text, "looped": looped(text),
                "raw_correct": raw, "correct": raw and finished, "prediction": pred,
                "gold": row["gold"], "generation": text,
            })
        with batch_path.open("w") as handle:
            for item in batch:
                handle.write(json.dumps(item, ensure_ascii=False) + "\n")
        items.extend(batch)
        elapsed = time.perf_counter() - started
        summary = {
            "status": "running", "seen": len(items), "expected": len(rows), "seconds": round(elapsed, 2),
            "overall": metrics(items, elapsed),
            "by_pool": {pool: metrics([item for item in items if item["pool"] == pool], elapsed)
                        for pool in ("math500", "gpqa") if any(item["pool"] == pool for item in items)},
        }
        summary_path = results / "summary.json"
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=1))
        upload(summary_path, "SUMMARY_PUT_URL")
        upload(batch_path, f"BATCH_PUT_URL_{offset // BATCH:05d}")
        print(json.dumps({"seen": len(items), "seconds": round(elapsed, 1), "overall": summary["overall"]}), flush=True)

    elapsed = time.perf_counter() - started
    final = {
        "status": "complete", "seen": len(items), "expected": len(rows), "seconds": round(elapsed, 2),
        "model": "XHToken/Spark-X2.6-4B transplanted to 65,536 rows", "context": CONTEXT,
        "response_cap": "natural EOS or 262,144-token total context; no RL cap",
        "decoding": {"temperature": 1.0, "top_p": 0.95, "top_k": -1, "samples_per_prompt": 1, "thinking": "high"},
        "engine_args": {k: v for k, v in engine_args.items() if k != "model"},
        "overall": metrics(items, elapsed),
        "by_pool": {pool: metrics([item for item in items if item["pool"] == pool], elapsed)
                    for pool in ("math500", "gpqa")},
    }
    final_path = results / "final.json"
    final_path.write_text(json.dumps(final, ensure_ascii=False, indent=1))
    upload(final_path, "FINAL_PUT_URL")
    print(json.dumps({"ALL_DONE": final}), flush=True)


if __name__ == "__main__":
    main()
