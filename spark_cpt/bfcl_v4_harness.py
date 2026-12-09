"""Full BFCL v4 harness: single-turn, live, multi-turn, web search, memory.

Model backends:
  --backend local    vLLM on the local GPUs
  --backend baseten  OpenAI-compatible Baseten endpoint

Tool execution uses the official ``bfcl_eval`` evaluator in-process. Web search
needs ``SERPAPI_API_KEY`` (or a Baseten Hosted Tools endpoint).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from spark_cpt.bfcl_v4_adapter import (
    format_tool_result,
    parse_model_calls,
    to_official_calls,
)

SINGLE_TURN = ("simple_python", "simple_java", "simple_javascript", "multiple",
               "parallel", "parallel_multiple", "irrelevance")
LIVE = ("live_simple", "live_multiple", "live_parallel", "live_parallel_multiple",
        "live_irrelevance", "live_relevance")
MULTI_TURN = ("multi_turn_base", "multi_turn_miss_func", "multi_turn_miss_param",
              "multi_turn_long_context")
AGENTIC = ("web_search", "memory")

ALL_CATEGORIES = SINGLE_TURN + LIVE + MULTI_TURN + AGENTIC


def _data_root() -> Path:
    import bfcl_eval
    return Path(bfcl_eval.__file__).parent / "data"


def load_questions(category: str, limit: int | None = None) -> list[dict]:
    path = _data_root() / f"BFCL_v4_{category}.json"
    rows = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
    return rows[:limit] if limit else rows


def load_answers(category: str) -> dict[str, Any]:
    path = _data_root() / "possible_answer" / f"BFCL_v4_{category}.json"
    if not path.exists():
        return {}
    return {
        row["id"]: row["ground_truth"]
        for row in (json.loads(line) for line in path.open(encoding="utf-8") if line.strip())
    }


def _tools_for(entry: dict) -> list[dict]:
    return [
        {"type": "function", "function": func}
        for func in entry.get("function", [])
    ]


class LocalBackend:
    def __init__(self, model: str, gpu_mem: float = 0.92, seqs: int = 512,
                 thinking: bool = True):
        from transformers import AutoTokenizer
        from spark_cpt.antidoom_mine import engine, isolate_rocm_worker

        isolate_rocm_worker(0)
        self.tok = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
        self.llm = engine(model, seqs=seqs, gpu_mem=gpu_mem, worker_id=0)
        self.thinking = thinking

    def generate(self, messages: list[dict], tools: list[dict] | None,
                 max_tokens: int = 8192) -> str:
        from vllm import SamplingParams

        kwargs = {"tokenize": False, "add_generation_prompt": True}
        if tools:
            kwargs["tools"] = tools
        if self.thinking:
            kwargs["enable_thinking"] = True
            kwargs["reasoning_effort"] = "high"
        else:
            kwargs["enable_thinking"] = False
        try:
            prompt = self.tok.apply_chat_template(messages, **kwargs)
        except TypeError:
            kwargs.pop("enable_thinking", None)
            kwargs.pop("reasoning_effort", None)
            prompt = self.tok.apply_chat_template(messages, **kwargs)
        ids = self.tok.encode(prompt, add_special_tokens=False)
        cap = max(1, min(max_tokens, 32768 - len(ids) - 1))
        out = self.llm.generate(
            [{"prompt_token_ids": ids}],
            [SamplingParams(temperature=0, max_tokens=cap, seed=0)],
            use_tqdm=False,
        )
        return out[0].outputs[0].text

    def close(self):
        from spark_cpt.antidoom_mine import close_engine
        close_engine(self.llm)


class BasetenBackend:
    def __init__(self, endpoint: str, model: str):
        from spark_cpt.baseten_backend import BasetenInference
        self.client = BasetenInference(endpoint=endpoint, model=model)

    def generate(self, messages: list[dict], tools: list[dict] | None,
                 max_tokens: int = 8192) -> str:
        response = self.client.chat(messages, tools=tools, max_tokens=max_tokens)
        message = response["choices"][0]["message"]
        return message.get("content") or ""

    def close(self):
        pass


def _execute(calls: list[dict], entry: dict, model_name: str,
             initial_config: dict | None = None) -> list[str]:
    from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker import (
        execute_multi_turn_func_call,
    )
    official = to_official_calls(calls)
    results, _ = execute_multi_turn_func_call(
        official,
        initial_config if initial_config is not None else entry.get("initial_config", {}),
        entry.get("involved_classes", []),
        model_name,
        entry["id"],
        long_context="long_context" in entry["id"],
    )
    return results


def run_single_turn(backend, category: str, limit: int | None, model_name: str) -> dict:
    from repaired_opd_score.bfcl_extra import grade

    questions = load_questions(category, limit)
    answers = load_answers(category)
    items = []
    for entry in questions:
        tools = _tools_for(entry)
        messages = entry["question"][0] if isinstance(entry["question"][0], list) else entry["question"]
        text = backend.generate(messages, tools)
        calls = parse_model_calls(text)
        correct, reason = grade(calls, category, answers.get(entry["id"]))
        items.append({"id": entry["id"], "correct": correct, "reason": reason,
                      "n_calls": len(calls)})
    return _summary(category, items)


def run_multi_turn(backend, category: str, limit: int | None, model_name: str) -> dict:
    from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker import multi_turn_checker

    questions = load_questions(category, limit)
    answers = load_answers(category)
    items = []
    for entry in questions:
        tools = _tools_for(entry)
        messages: list[dict] = []
        per_turn_calls: list[list[str]] = []
        for turn in entry["question"]:
            messages.extend(turn)
            text = backend.generate(messages, tools)
            calls = parse_model_calls(text)
            # Each turn is a list of sub-steps; each sub-step is a list of calls.
            per_turn_calls.append([to_official_calls(calls)])
            results = _execute(calls, entry, model_name)
            for call, result in zip(calls, results):
                messages.append({"role": "tool",
                                 "content": format_tool_result(call["name"], result)})
        gt = answers.get(entry["id"], [])
        try:
            score = multi_turn_checker(per_turn_calls, gt, entry, category, model_name)
        except Exception as exc:
            score = {"valid": False, "error": f"{type(exc).__name__}: {exc}"}
        items.append({"id": entry["id"], "valid": bool(score.get("valid")), "score": score})
    return _summary(category, items)


def run_agentic(backend, category: str, limit: int | None, model_name: str,
                max_steps: int = 8) -> dict:
    from bfcl_eval.eval_checker.agentic_eval.agentic_checker import agentic_checker

    questions = load_questions(category, limit)
    answers = load_answers(category)
    initial_config = {"show_snippet": True} if category == "web_search" else {}
    items = []
    for entry in questions:
        tools = _tools_for(entry)
        messages: list[dict] = []
        final_text = ""
        for turn in entry["question"]:
            messages.extend(turn)
            for _ in range(max_steps):
                final_text = backend.generate(messages, tools)
                calls = parse_model_calls(final_text)
                if not calls:
                    break
                results = _execute(calls, entry, model_name, initial_config)
                for call, result in zip(calls, results):
                    messages.append({"role": "tool",
                                     "content": format_tool_result(call["name"], result)})
        score = agentic_checker(final_text, answers.get(entry["id"], []))
        items.append({"id": entry["id"], "valid": bool(score.get("valid")), "score": score})
    return _summary(category, items)


def run_memory(backend, limit: int | None, model_name: str,
               max_steps: int = 8, work_dir: str | None = None) -> dict:
    """Memory category with the prerequisite conversation chain.

    The official ``MemoryAPI_kv`` persists snapshots under
    ``model_result_dir/<grouping>/memory_snapshot``. We run the prerequisite
    conversations first so the actual questions can recall them.
    """
    import tempfile
    from bfcl_eval.eval_checker.agentic_eval.agentic_checker import agentic_checker

    questions = load_questions("memory", limit)
    answers = load_answers("memory")
    model_result_dir = Path(work_dir or tempfile.mkdtemp(prefix="bfcl-memory-"))
    model_result_dir.mkdir(parents=True, exist_ok=True)

    prereq_dir = _data_root() / "memory_prereq_conversation"
    prereq_by_scenario: dict[str, list[dict]] = {}
    if prereq_dir.exists():
        for path in prereq_dir.glob("memory_*.json"):
            scenario = path.stem.replace("memory_", "")
            prereq_by_scenario[scenario] = [
                json.loads(line) for line in path.open(encoding="utf-8") if line.strip()
            ]

    def _run_entry(entry: dict, scenario: str) -> str:
        initial_config = {
            "model_result_dir": str(model_result_dir),
            "test_id": entry["id"],
            "scenario": scenario,
        }
        tools = _tools_for(entry)
        messages: list[dict] = []
        final_text = ""
        for turn in entry["question"]:
            messages.extend(turn)
            for _ in range(max_steps):
                final_text = backend.generate(messages, tools)
                calls = parse_model_calls(final_text)
                if not calls:
                    break
                results = _execute(calls, entry, model_name, initial_config)
                for call, result in zip(calls, results):
                    messages.append({"role": "tool",
                                     "content": format_tool_result(call["name"], result)})
        return final_text

    # Populate memory with the prerequisite conversations.
    for scenario, entries in prereq_by_scenario.items():
        for entry in entries:
            _run_entry(entry, scenario)

    items = []
    for entry in questions:
        scenario = entry.get("scenario", "customer")
        final_text = _run_entry(entry, scenario)
        score = agentic_checker(final_text, answers.get(entry["id"], []))
        items.append({"id": entry["id"], "valid": bool(score.get("valid")), "score": score})
    return _summary("memory", items)


def _summary(category: str, items: list[dict]) -> dict:
    n = max(1, len(items))
    return {
        "category": category,
        "n": len(items),
        "accuracy": round(sum(1 for item in items if item.get("correct") or item.get("valid")) / n, 4),
        "items": items,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=("local", "baseten"), default="local")
    ap.add_argument("--model", default="/data/antidoom_v3_20261208/base_model")
    ap.add_argument("--endpoint", default="")
    ap.add_argument("--model-name", default="terminus")
    ap.add_argument("--categories", default=",".join(ALL_CATEGORIES))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--gpu-mem", type=float, default=0.92)
    ap.add_argument("--seqs", type=int, default=512)
    ap.add_argument("--thinking", action="store_true", default=True)
    args = ap.parse_args()

    categories = [c for c in args.categories.split(",") if c]
    limit = None if args.limit <= 0 else args.limit
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.backend == "local":
        backend = LocalBackend(args.model, gpu_mem=args.gpu_mem, seqs=args.seqs,
                               thinking=args.thinking)
    else:
        backend = BasetenBackend(args.endpoint, args.model_name)

    results = {}
    try:
        for category in categories:
            print(f"[bfcl-v4] {category}", flush=True)
            try:
                if category in SINGLE_TURN or category in LIVE:
                    result = run_single_turn(backend, category, limit, args.model_name)
                elif category in MULTI_TURN:
                    result = run_multi_turn(backend, category, limit, args.model_name)
                elif category == "memory":
                    result = run_memory(backend, limit, args.model_name,
                                        work_dir=str(out_dir / "memory_state"))
                elif category in AGENTIC:
                    result = run_agentic(backend, category, limit, args.model_name)
                else:
                    raise ValueError(f"unknown category {category}")
            except Exception as exc:
                result = {"category": category, "error": f"{type(exc).__name__}: {exc}"}
            results[category] = result
            (out_dir / f"{category}.json").write_text(
                json.dumps(result, ensure_ascii=False, indent=1))
    finally:
        backend.close()

    summary = {
        "benchmark": "BFCL v4",
        "backend": args.backend,
        "model": args.model if args.backend == "local" else args.model_name,
        "categories": {
            category: {k: v for k, v in result.items() if k != "items"}
            for category, result in results.items()
        },
    }
    (out_dir / "SUMMARY.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
