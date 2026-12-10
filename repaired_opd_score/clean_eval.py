"""Clean, unassisted paired evaluation for the AntiDoom repair A/B.

This runner deliberately avoids the behaviors that invalidated the earlier
campaign: no forced ``</think>``, no repetition detector, no unfinished
generations counted as successful answers, no resume without a protocol
fingerprint, and no completion receipt before outputs are validated.

Every generation keeps full text and token IDs so scores can be recomputed
offline.  Raw extraction and stop-gated success are both retained; natural
completion is the primary endpoint.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Callable

WORK = Path("/root/w")
PROTOCOL_VERSION = "clean-v1"
NUMBER = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?(?:/\d+)?")


class ProtocolError(RuntimeError):
    pass


def sha256_bytes(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def prompt_messages(task: str, row: dict[str, Any]) -> list[dict[str, str]]:
    if task == "math500":
        content = str(row["problem"]).strip() + "\nPut the final answer in \\boxed{}."
    elif task == "gsm8k":
        question = str(row["question"]).strip()
        content = question + "\nGive the final answer as a number on the last line."
    elif task in ("ifbench", "ifeval"):
        content = str(row["prompt"])
    elif task in ("gpqa", "mmlu", "mmlu_pro"):
        content = str(row["problem"]).strip() + "\nGive the letter of the correct choice, and put that letter in \\boxed{}."
    elif task == "aime2026":
        content = str(row["problem"]).strip() + "\nPut the final answer in \\boxed{}."
    elif task == "livecodebench":
        content = str(row["problem"]).strip() + "\nGive the final code in one ```python block."
    else:
        raise ProtocolError(f"unknown task: {task}")
    return [{"role": "user", "content": content}]


def load_rows(task: str, limit: int | None = None) -> list[dict[str, Any]]:
    from datasets import load_dataset

    if task == "math500":
        rows = list(load_dataset("HuggingFaceH4/MATH-500", split="test"))
    elif task == "gsm8k":
        rows = list(load_dataset("openai/gsm8k", "main", split="test"))
    elif task == "ifbench":
        rows = list(load_dataset("allenai/IFBench_test", split="train"))
    elif task == "ifeval":
        rows = list(load_dataset("google/IFEval", split="train"))
    elif task == "gpqa":
        raw = list(load_dataset("hendrydong/gpqa_diamond_mc", split="test"))
        rows = []
        for row in raw:
            boxed = re.findall(r"\\boxed\{([A-Za-z])\}", str(row.get("solution") or ""))
            rows.append(dict(row, answer=boxed[-1].upper() if boxed else None))
    elif task == "aime2026":
        rows = list(load_dataset("math-ai/aime26", split="test"))
    elif task == "mmlu":
        raw = list(load_dataset("cais/mmlu", "all", split="test"))
        rows = []
        for row in raw:
            choices = row["choices"]
            body = str(row["question"]).strip() + "\n" + "\n".join(
                f"{'ABCD'[i]}. {choice}" for i, choice in enumerate(choices))
            rows.append(dict(row, problem=body, answer="ABCD"[int(row["answer"])]))
    elif task == "mmlu_pro":
        raw = list(load_dataset("TIGER-Lab/MMLU-Pro", split="test"))
        rows = []
        for row in raw:
            options = row["options"]
            body = str(row["question"]).strip() + "\n" + "\n".join(
                f"{'ABCDEFGHIJ'[i]}. {option}" for i, option in enumerate(options))
            rows.append(dict(row, problem=body, answer=str(row["answer"]).strip().upper()))
    elif task == "livecodebench":
        raw = list(load_dataset("livecodebench/code_generation_lite", split="test"))
        rows = []
        for row in raw:
            tests = json.loads(row["test"]) if isinstance(row["test"], str) else row["test"]
            rows.append(dict(row, problem=str(row["question_content"]).strip(),
                             tests=tests, starter_code=row.get("starter_code") or ""))
    else:
        raise ProtocolError(f"unknown task: {task}")
    if limit is not None:
        rows = rows[:limit]
    if not rows:
        raise ProtocolError(f"{task} selected zero rows")
    return rows


def render_prompt(tokenizer, task: str, row: dict[str, Any],
                  template_mode: str = "spark_thinking") -> str:
    messages = prompt_messages(task, row)
    if template_mode == "completion":
        # Base completion model: no chat template, raw prompt only.
        return messages[0]["content"]
    kwargs: dict[str, Any] = dict(tokenize=False, add_generation_prompt=True)
    if template_mode == "spark_thinking":
        kwargs.update(enable_thinking=True, reasoning_effort="high")
    elif template_mode == "thinking":
        kwargs.update(enable_thinking=True)
    elif template_mode == "reasoning":
        kwargs.update(reasoning_effort="high")
    elif template_mode == "plain":
        pass
    else:
        raise ProtocolError(f"unknown template_mode: {template_mode}")
    text = tokenizer.apply_chat_template(messages, **kwargs)
    if template_mode == "spark_thinking" and task == "math500" and (
            not text.endswith("<think>") or "thinking_effort=high" not in text):
        raise ProtocolError("chat template did not enable high-effort thinking")
    return text


def answer_text(text: str) -> str:
    return text.split("</think>")[-1].strip()


def last_number(text: str) -> str | None:
    values = NUMBER.findall(answer_text(text))
    if not values:
        return None
    return values[-1].replace(",", "")


def gsm_gold(row: dict[str, Any]) -> str:
    return str(row["answer"]).split("####")[-1].strip().replace(",", "")


def make_math_scorer():
    from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify

    extraction = [LatexExtractionConfig(boxed_match_priority=0), ExprExtractionConfig()]

    def score(text: str, row: dict[str, Any]) -> dict[str, bool]:
        try:
            correct = bool(verify(
                parse(str(row["answer"])),
                parse(answer_text(text), extraction_config=extraction),
                timeout_seconds=5,
            ))
        except Exception:
            correct = False
        return {"correct": correct}

    return score


def make_gsm_scorer() -> Callable[[str, dict[str, Any]], dict[str, bool]]:
    def score(text: str, row: dict[str, Any]) -> dict[str, bool]:
        pred = last_number(text)
        gold = gsm_gold(row)
        return {"correct": pred is not None and pred == gold}

    return score


def make_ifbench_scorer() -> Callable[[str, dict[str, Any]], dict[str, bool]]:
    sys.path.insert(0, str(WORK / "IFBench"))
    from evaluation_lib import (  # type: ignore
        InputExample,
        test_instruction_following_loose,
        test_instruction_following_strict,
    )

    def score(text: str, row: dict[str, Any]) -> dict[str, bool]:
        kwargs = [{k: v for k, v in dict(raw).items() if v is not None} for raw in row["kwargs"]]
        example = InputExample(
            key=0,
            instruction_id_list=list(row["instruction_id_list"]),
            prompt=row["prompt"],
            kwargs=kwargs,
        )
        mapping = {row["prompt"]: answer_text(text)}
        strict = bool(test_instruction_following_strict(example, mapping).follow_all_instructions)
        loose = bool(test_instruction_following_loose(example, mapping).follow_all_instructions)
        return {"strict": strict, "loose": loose}

    return score


def make_ifeval_scorer() -> Callable[[str, dict[str, Any]], dict[str, bool]]:
    from spark_cpt.chat_eval import ifeval_scorer

    process = ifeval_scorer()

    def score(text: str, row: dict[str, Any]) -> dict[str, bool]:
        result = process(row, [answer_text(text)])
        return {
            "strict": bool(result["prompt_level_strict_acc"]),
            "loose": bool(result["prompt_level_loose_acc"]),
        }

    return score


def make_gpqa_scorer() -> Callable[[str, dict[str, Any]], dict[str, bool]]:
    def score(text: str, row: dict[str, Any]) -> dict[str, bool]:
        body = answer_text(text)
        boxed = re.findall(r"\\boxed\{([A-Za-z])\}", body)
        pred = boxed[-1].upper() if boxed else None
        gold = str(row.get("answer") or "").strip().upper()
        return {"correct": bool(gold and pred == gold)}

    return score


def make_aime_scorer() -> Callable[[str, dict[str, Any]], dict[str, bool]]:
    def score(text: str, row: dict[str, Any]) -> dict[str, bool]:
        pred = last_number(text)
        gold = str(row.get("answer") or "").strip().replace(",", "")
        return {"correct": pred is not None and pred == gold}

    return score


def make_letter_scorer() -> Callable[[str, dict[str, Any]], dict[str, bool]]:
    def score(text: str, row: dict[str, Any]) -> dict[str, bool]:
        body = answer_text(text)
        boxed = re.findall(r"\\boxed\{([A-Za-z])\}", body)
        pred = boxed[-1].upper() if boxed else None
        if pred is None:
            # Fallback for models that answer "The answer is A" or a bare
            # letter instead of \boxed{A}. Only look at the final answer,
            # after the last </think> if the model emitted reasoning.
            tail = body.split("</think>")[-1] if "</think>" in body else body
            letters = re.findall(r"(?<![A-Za-z])([A-J])(?![A-Za-z])", tail)
            pred = letters[-1].upper() if letters else None
        gold = str(row.get("answer") or "").strip().upper()
        return {"correct": bool(gold and pred == gold)}

    return score


def make_livecodebench_scorer() -> Callable[[str, dict[str, Any]], dict[str, bool]]:
    from spark_cpt.rl_code import extract_code, run_program

    def score(text: str, row: dict[str, Any]) -> dict[str, bool]:
        code = extract_code(text)
        if not code:
            return {"correct": False}
        tests = row.get("tests") or {}
        inputs = tests.get("inputs") or []
        outputs = tests.get("outputs") or []
        gold = {"tests": [{"input": i, "output": o}
                          for i, o in zip(inputs, outputs)], "fn_name": None}
        passed, total = run_program(code, gold)
        return {"correct": bool(total and passed == total)}

    return score


SCORERS = {
    "math500": make_math_scorer,
    "gsm8k": make_gsm_scorer,
    "ifbench": make_ifbench_scorer,
    "ifeval": make_ifeval_scorer,
    "gpqa": make_gpqa_scorer,
    "aime2026": make_aime_scorer,
    "mmlu": make_letter_scorer,
    "mmlu_pro": make_letter_scorer,
    "livecodebench": make_livecodebench_scorer,
}


def termination_record(output, prompt_len: int, effective_cap: int, eos_id: int) -> dict[str, Any]:
    piece = output.outputs[0]
    ids = list(piece.token_ids)
    text = piece.text
    return {
        "finished": piece.finish_reason == "stop",
        "finish_reason": piece.finish_reason,
        "eos_emitted": bool(ids and ids[-1] == eos_id),
        "natural_closed": "</think>" in text,
        "capped": len(ids) >= effective_cap,
        "prompt_tokens": prompt_len,
        "generated_tokens": len(ids),
        "text": text,
        "token_ids": ids,
    }


def summarize(task: str, items: list[dict[str, Any]], samples: int) -> dict[str, Any]:
    n_rows = len({item["row_id"] for item in items})
    if not items:
        raise ProtocolError("no items to summarize")
    out: dict[str, Any] = {
        "task": task,
        "protocol_version": PROTOCOL_VERSION,
        "n_rows": n_rows,
        "samples": samples,
        "n_generations": len(items),
        "finished_rate": round(sum(i["finished"] for i in items) / len(items), 4),
        "eos_rate": round(sum(i["eos_emitted"] for i in items) / len(items), 4),
        "closed_rate": round(sum(i["natural_closed"] for i in items) / len(items), 4),
        "capped_rate": round(sum(i["capped"] for i in items) / len(items), 4),
        "avg_generated_tokens": round(sum(i["generated_tokens"] for i in items) / len(items), 1),
    }
    keys = ("correct",) if task in ("math500", "gsm8k") else ("strict", "loose")
    for key in keys:
        out[f"raw_{key}"] = round(sum(i["raw"].get(key, False) for i in items) / len(items), 4)
        out[f"stop_gated_{key}"] = round(
            sum(i["stop_gated"].get(key, False) for i in items) / len(items), 4)
    if samples > 1:
        groups: dict[int, list[dict[str, Any]]] = {}
        for item in items:
            groups.setdefault(item["row_id"], []).append(item)
        out["n_complete_groups"] = sum(len(g) == samples for g in groups.values())
        key = keys[0]
        out[f"any_correct_at_{samples}"] = round(
            sum(any(i["raw"].get(key, False) for i in g)
                for g in groups.values() if len(g) == samples) /
            max(1, out["n_complete_groups"]), 4)
    return out


def validate(items: list[dict[str, Any]], rows: list[dict[str, Any]], samples: int) -> None:
    expected = len(rows) * samples
    if len(items) != expected:
        raise ProtocolError(f"expected {expected} generations, got {len(items)}")
    keys = [(i["row_id"], i["sample_id"]) for i in items]
    if len(set(keys)) != expected:
        raise ProtocolError("duplicate row/sample identifiers")
    for item in items:
        for field in ("text", "token_ids", "finish_reason", "raw", "stop_gated", "effective_cap"):
            if field not in item:
                raise ProtocolError(f"item {item.get('row_id')} missing {field}")


def run(task: str, model_dir: Path, out: Path, *, cap: int, samples: int = 1,
        temperature: float = 0.0, top_p: float = 1.0, seed: int = 0,
        limit: int | None = None, template_mode: str = "spark_thinking") -> dict[str, Any]:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    config = {k: v for k, v in
              json.loads((WORK / "engine_config.json").read_text()).items() if v is not None}
    context = int(config["max_model_len"])
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    eos_id = tokenizer.eos_token_id
    rows = load_rows(task, limit)
    prompts = [render_prompt(tokenizer, task, row, template_mode) for row in rows]
    encoded = [tokenizer(p, add_special_tokens=False)["input_ids"] for p in prompts]
    effective_caps = [max(1, min(cap, context - len(ids) - 1)) for ids in encoded]
    scorer = SCORERS[task]()
    fingerprint_payload = {
        "protocol": PROTOCOL_VERSION, "task": task, "cap": cap,
        "samples": samples, "temperature": temperature, "top_p": top_p,
        "seed": seed, "limit": limit, "model": os.environ.get("EVAL_MODEL_SHA256"),
        "context": context,
    }
    if template_mode != "spark_thinking":
        fingerprint_payload["template_mode"] = template_mode
    fingerprint = sha256_bytes(json.dumps(fingerprint_payload, sort_keys=True).encode())
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out / "checkpoint.jsonl"
    manifest = out / "checkpoint_manifest.json"
    prior: dict[tuple[int, int], dict[str, Any]] = {}
    if manifest.exists():
        old = json.loads(manifest.read_text())
        if old.get("fingerprint") != fingerprint:
            raise ProtocolError("refusing resume with changed protocol/model fingerprint")
        if checkpoint.exists():
            for line in checkpoint.read_text().splitlines():
                if line.strip():
                    item = json.loads(line)
                    prior[(int(item["row_id"]), int(item["sample_id"]))] = item
    elif checkpoint.exists():
        raise ProtocolError("checkpoint exists without a protocol manifest")
    manifest.write_text(json.dumps({"fingerprint": fingerprint,
                                    "protocol": PROTOCOL_VERSION,
                                    "model": os.environ.get("EVAL_MODEL_SHA256")}, indent=2))

    def append_checkpoint(item: dict[str, Any]) -> None:
        with checkpoint.open("a") as handle:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    engine_args = dict(config)
    engine_args.update(model=str(model_dir), dtype="bfloat16", trust_remote_code=True)
    llm = LLM(**engine_args)

    requests: list[TokensPrompt] = []
    params: list[SamplingParams] = []
    meta: list[tuple[int, int, int]] = []
    for sample in range(samples):
        for i, ids in enumerate(encoded):
            if (i, sample) in prior:
                continue
            requests.append(TokensPrompt(prompt_token_ids=ids))
            params.append(SamplingParams(
                temperature=temperature,
                top_p=top_p,
                max_tokens=effective_caps[i],
                seed=seed + i * 1000 + sample,
            ))
            meta.append((i, sample, effective_caps[i]))
    items = list(prior.values())
    if requests:
        outputs = llm.generate(requests, params, use_tqdm=True)
        for (i, sample, effective_cap), output in zip(meta, outputs):
            record = termination_record(output, len(encoded[i]), effective_cap, eos_id)
            raw = scorer(record["text"], rows[i])
            stop_gated = {key: bool(value) and record["finished"]
                          for key, value in raw.items()}
            item = {
                "row_id": i,
                "sample_id": sample,
                "task": task,
                "requested_cap": cap,
                "effective_cap": effective_cap,
                "temperature": temperature,
                "top_p": top_p,
                "seed": seed + i * 1000 + sample,
                "raw": raw,
                "stop_gated": stop_gated,
                **record,
            }
            items.append(item)
            prior[(i, sample)] = item
            append_checkpoint(item)
    items = [prior[(i, sample)] for sample in range(samples) for i in range(len(rows))]

    validate(items, rows, samples)
    summary = summarize(task, items, samples)
    summary.update({
        "model": os.environ.get("EVAL_MODEL_S3"),
        "model_sha256": os.environ.get("EVAL_MODEL_SHA256"),
        "context": context,
        "requested_cap": cap,
        "temperature": temperature,
        "top_p": top_p,
        "samples": samples,
        "thinking": "high",
        "template_mode": template_mode,
        "engine_args": {k: v for k, v in engine_args.items() if k != "model"},
        "code_hash": os.environ.get("EVAL_CODE_HASH"),
    })
    out.mkdir(parents=True, exist_ok=True)
    final = {"summary": summary, "items": items}
    blob = json.dumps(final, ensure_ascii=False, separators=(",", ":"))
    tmp = out / "final.json.tmp"
    tmp.write_text(blob)
    tmp.replace(out / "final.json")
    with (out / "generations.jsonl").open("w") as handle:
        for item in items:
            handle.write(json.dumps({"row_id": item["row_id"],
                                     "sample_id": item["sample_id"],
                                     "text": item["text"],
                                     "token_ids": item["token_ids"]},
                                    ensure_ascii=False) + "\n")
    manifest.write_text(json.dumps({"fingerprint": fingerprint,
                                    "protocol": PROTOCOL_VERSION,
                                    "model": os.environ.get("EVAL_MODEL_SHA256"),
                                    "complete": True}, indent=2))
    print(json.dumps({"ALL_DONE": summary}), flush=True)
    return summary
