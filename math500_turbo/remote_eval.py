from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import subprocess
import time
import urllib.error
import urllib.request

CONTEXT = 16384
BENCHMARK_PROMPTS = 128
BENCHMARK_TOKENS = 512
EXPECTED_UPDATE = 3120
HF_FILES = (
    "config.json",
    "configuration_spark.py",
    "modeling_spark.py",
    "generation_config.json",
    "chat_template.jinja",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
)


def upload(path: Path, variable: str) -> None:
    url = os.environ.get(variable)
    if not url:
        return
    subprocess.run(
        ["curl", "-sS", "-f", "--retry", "5", "--retry-all-errors", "-T", str(path), url, "-o", "/dev/null"],
        check=True,
    )


def convert_checkpoint(checkpoint: Path, reference: Path, model_dir: Path, report_path: Path) -> None:
    import torch
    from safetensors.torch import save_file

    started = time.perf_counter()
    loaded = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
    state = loaded["model"]
    update = int(loaded.get("state", {}).get("update", -1))
    expected_update = int(os.environ.get("EXPECTED_UPDATE", str(EXPECTED_UPDATE)))
    if update != expected_update:
        raise RuntimeError(f"expected checkpoint update {expected_update}, got {update}")

    config = json.loads((reference / "config.json").read_text())
    layers = int(config["num_hidden_layers"])
    output = {
        "model.embedding.weight": state["tok_embeddings.weight"],
        "model.norm.weight": state["norm.weight"],
    }
    for i in range(layers):
        source = f"layers.{i}"
        target = f"model.layers.{i}"
        output[f"{target}.self_attn.q_k_v_proj.weight"] = state[f"{source}.attn.qkv_proj.weight"]
        output[f"{target}.self_attn.g_proj.weight"] = state[f"{source}.attn.g_proj.weight"]
        output[f"{target}.self_attn.out_proj.weight"] = state[f"{source}.attn.o_proj.weight"]
        gate, up = state[f"{source}.ffn.gate_up_proj.weight"].chunk(2, dim=0)
        output[f"{target}.mlp.gate_proj.weight"] = gate
        output[f"{target}.mlp.up_proj.weight"] = up
        output[f"{target}.mlp.down_proj.weight"] = state[f"{source}.ffn.down_proj.weight"]
        output[f"{target}.input_layernorm.weight"] = state[f"{source}.attn_norm.weight"]
        output[f"{target}.post_attention_layernorm.weight"] = state[f"{source}.ffn_norm.weight"]

    output = {name: tensor.to(torch.bfloat16).contiguous() for name, tensor in output.items()}
    model_dir.mkdir(parents=True, exist_ok=True)
    save_file(output, str(model_dir / "model.safetensors"), metadata={"format": "pt"})
    for name in HF_FILES:
        source = reference / name
        if source.exists():
            (model_dir / name).write_bytes(source.read_bytes())

    generation_path = model_dir / "generation_config.json"
    generation = json.loads(generation_path.read_text())
    generation.update(do_sample=False, temperature=0.0, top_p=1.0, top_k=1)
    generation_path.write_text(json.dumps(generation, indent=2))

    state_scalars = {
        key: value
        for key, value in loaded.get("state", {}).items()
        if isinstance(value, (str, int, float, bool, type(None)))
    }
    report = {
        "checkpoint": os.environ.get("CHECKPOINT_S3"),
        "checkpoint_etag": os.environ.get("CHECKPOINT_ETAG"),
        "update": update,
        "state": state_scalars,
        "layers": layers,
        "tensors": len(output),
        "parameters": sum(tensor.numel() for tensor in output.values()),
        "dtype": "bfloat16",
        "conversion_seconds": round(time.perf_counter() - started, 3),
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2))
    print(json.dumps({"conversion": report}), flush=True)
    del output, state, loaded
    gc.collect()


def render(tokenizer, problem: str) -> str:
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": problem.strip() + "\nPut the final answer in \\boxed{}."}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,
        reasoning_effort="high",
    )
    if "thinking_effort=high" not in prompt or not prompt.endswith("<think>"):
        raise RuntimeError("chat template did not enable high-effort thinking")
    return prompt


def wait_for_decision(url: str, timeout_seconds: int = 10800) -> str:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=20) as response:
                decision = response.read().decode().strip()
            if decision in {"eval", "stop"}:
                return decision
        except urllib.error.HTTPError as error:
            if error.code != 404:
                raise
        time.sleep(15)
    raise TimeoutError("timed out waiting for benchmark decision")


def run_session(args: argparse.Namespace) -> None:
    import torch
    from datasets import load_dataset
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    from importlib.metadata import version
    from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify
    from spark_cpt.chat_eval import math_match

    extraction = [LatexExtractionConfig(boxed_match_priority=0), ExprExtractionConfig()]

    def verified_match(text: str, gold: str) -> bool:
        try:
            answer = text.split("</think>")[-1]
            return bool(verify(parse(str(gold)), parse(answer, extraction_config=extraction), timeout_seconds=5))
        except Exception:
            return False

    results = args.work / "results" / args.role
    results.mkdir(parents=True, exist_ok=True)
    model_dir = args.work / "model"
    if not (model_dir / "model.safetensors").exists():
        convert_checkpoint(args.checkpoint, args.reference, model_dir, results / "conversion.json")
    if args.checkpoint.exists():
        args.checkpoint.unlink()

    rows = list(load_dataset("HuggingFaceH4/MATH-500", split="test"))
    if len(rows) != 500:
        raise RuntimeError(f"expected 500 MATH-500 rows, got {len(rows)}")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    prompts = [render(tokenizer, row["problem"]) for row in rows]
    encoded = [tokenizer(prompt, add_special_tokens=False)["input_ids"] for prompt in prompts]

    if torch.cuda.device_count() != 1:
        raise RuntimeError(f"expected exactly one visible GPU, found {torch.cuda.device_count()}")
    gpu_name = torch.cuda.get_device_name(0)
    expected_gpu = {"a10g": "A10G", "l4": "L4"}[args.role]
    if expected_gpu not in gpu_name:
        raise RuntimeError(f"expected {expected_gpu}, found {gpu_name}")

    config_path = Path(__file__).resolve().with_name("engine_config.json")
    config = json.loads(config_path.read_text())
    engine_args = {
        "model": str(model_dir),
        "dtype": "bfloat16",
        "trust_remote_code": True,
    }
    engine_args.update({key: value for key, value in config.items() if value is not None})
    context = int(engine_args["max_model_len"])
    print(json.dumps({"engine_args": {key: value for key, value in engine_args.items() if key != "trust_remote_code"}}), flush=True)
    load_started = time.perf_counter()
    llm = LLM(**engine_args)
    load_seconds = time.perf_counter() - load_started

    warmup_params = SamplingParams(temperature=0.0, min_tokens=64, max_tokens=64, ignore_eos=True, detokenize=False)
    warmup_started = time.perf_counter()
    llm.generate([TokensPrompt(prompt_token_ids=ids) for ids in encoded[:16]], warmup_params, use_tqdm=False)
    warmup_seconds = time.perf_counter() - warmup_started

    benchmark_params = SamplingParams(
        temperature=0.0,
        min_tokens=BENCHMARK_TOKENS,
        max_tokens=BENCHMARK_TOKENS,
        ignore_eos=True,
        detokenize=False,
    )
    benchmark_started = time.perf_counter()
    benchmark_outputs = llm.generate(
        [TokensPrompt(prompt_token_ids=ids) for ids in encoded[:BENCHMARK_PROMPTS]],
        benchmark_params,
        use_tqdm=True,
    )
    benchmark_seconds = time.perf_counter() - benchmark_started
    generated = sum(len(output.outputs[0].token_ids) for output in benchmark_outputs)
    expected = BENCHMARK_PROMPTS * BENCHMARK_TOKENS
    if generated != expected:
        raise RuntimeError(f"benchmark generated {generated} tokens instead of {expected}")
    benchmark = {
        "role": args.role,
        "gpu": gpu_name,
        "gpu_memory_gib": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 3),
        "checkpoint": os.environ.get("CHECKPOINT_S3"),
        "checkpoint_etag": os.environ.get("CHECKPOINT_ETAG"),
        "update": EXPECTED_UPDATE,
        "vllm": version("vllm"),
        "torch": torch.__version__,
        "thinking": "high",
        "dtype": "bfloat16",
        "prompts": BENCHMARK_PROMPTS,
        "tokens_per_prompt": BENCHMARK_TOKENS,
        "generated_tokens": generated,
        "benchmark_seconds": round(benchmark_seconds, 3),
        "generated_tokens_per_second": round(generated / benchmark_seconds, 3),
        "prompts_per_second": round(BENCHMARK_PROMPTS / benchmark_seconds, 3),
        "load_seconds": round(load_seconds, 3),
        "warmup_seconds": round(warmup_seconds, 3),
        "engine_args": {key: value for key, value in engine_args.items() if key != "model"},
    }
    benchmark_path = results / "benchmark.json"
    benchmark_path.write_text(json.dumps(benchmark, indent=2))
    upload(benchmark_path, "BENCHMARK_PUT_URL")
    print(json.dumps({"BENCHMARK": benchmark}), flush=True)
    del benchmark_outputs, warmup_params, benchmark_params
    gc.collect()

    decision = wait_for_decision(os.environ["DECISION_GET_URL"])
    print(json.dumps({"decision": decision, "role": args.role}), flush=True)
    if decision == "stop":
        return

    eval_started = time.perf_counter()
    sampling = [
        SamplingParams(temperature=0.0, max_tokens=max(1, context - len(ids) - 1))
        for ids in encoded
    ]
    outputs = llm.generate(
        [TokensPrompt(prompt_token_ids=ids) for ids in encoded],
        sampling,
        use_tqdm=True,
    )
    eval_seconds = time.perf_counter() - eval_started

    items = []
    generations = []
    subjects: dict[str, list[bool]] = {}
    for i, (row, output) in enumerate(zip(rows, outputs)):
        piece = output.outputs[0]
        text = piece.text
        correct = verified_match(text, row["answer"])
        legacy_correct = bool(math_match(text, row["answer"]))
        finished = piece.finish_reason == "stop"
        subject = row.get("subject") or "unknown"
        subjects.setdefault(subject, []).append(correct)
        items.append({
            "i": i,
            "correct": correct,
            "legacy_correct": legacy_correct,
            "finished": finished,
            "closed": "</think>" in text,
            "subject": subject,
            "level": row.get("level"),
            "prompt_tokens": len(encoded[i]),
            "generated_tokens": len(piece.token_ids),
            "finish_reason": piece.finish_reason,
            "tail": text[-200:],
        })
        generations.append({"i": i, "problem": row["problem"], "answer": row["answer"], "text": text})

    total_tokens = sum(item["generated_tokens"] for item in items)
    correct = sum(item["correct"] for item in items)
    legacy_correct = sum(item["legacy_correct"] for item in items)
    summary = {
        "accuracy": round(correct / len(items), 4),
        "correct": correct,
        "legacy_accuracy": round(legacy_correct / len(items), 4),
        "legacy_correct": legacy_correct,
        "score_disagreements": sum(item["correct"] != item["legacy_correct"] for item in items),
        "scorer": "math_verify",
        "legacy_scorer": "spark_cpt.chat_eval.math_match",
        "n": len(items),
        "closed": round(sum(item["closed"] for item in items) / len(items), 4),
        "unfinished": round(sum(not item["finished"] for item in items) / len(items), 4),
        "generated_tokens": total_tokens,
        "eval_seconds": round(eval_seconds, 3),
        "generated_tokens_per_second": round(total_tokens / eval_seconds, 3),
        "problems_per_second": round(len(items) / eval_seconds, 3),
        "by_subject": {
            subject: {"n": len(values), "accuracy": round(sum(values) / len(values), 4)}
            for subject, values in sorted(subjects.items())
        },
    }
    final = {
        "checkpoint": os.environ.get("CHECKPOINT_S3"),
        "checkpoint_etag": os.environ.get("CHECKPOINT_ETAG"),
        "update": EXPECTED_UPDATE,
        "dataset": "HuggingFaceH4/MATH-500",
        "split": "test",
        "thinking": "high",
        "thinking_verified_in_template": True,
        "decoding": "greedy",
        "context": context,
        "dtype": "bfloat16",
        "engine": "vllm",
        "engine_args": {key: value for key, value in engine_args.items() if key != "model"},
        "role": args.role,
        "gpu": gpu_name,
        "benchmark": benchmark,
        "summary": summary,
        "items": items,
    }
    final_path = results / "final.json"
    final_path.write_text(json.dumps(final, ensure_ascii=False, indent=1))
    with (results / "generations.jsonl").open("w") as handle:
        for row in generations:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    upload(final_path, "FINAL_PUT_URL")
    print(json.dumps({"ALL_DONE": summary, "role": args.role}), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--role", choices=("a10g", "l4"), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    args = parser.parse_args()
    run_session(args)


if __name__ == "__main__":
    main()
