"""Plan external-model reruns through the clean harness. Dry run only.

This script never launches a GPU.  It validates ``rerun_specs.json``, expands
the model x task matrix, classifies readiness, and prints the exact commands a
human would run on an authorized A10G instance.

Run from the repository root:

    python repaired_opd_score/external/plan_rerun.py
    python repaired_opd_score/external/plan_rerun.py --model qwen3.5-2b
    python repaired_opd_score/external/plan_rerun.py --json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPEC = HERE / "rerun_specs.json"

KNOWN_TASKS = {
    "math500": {"context": 32768, "suite": "clean", "env": "CLEAN_TASK"},
    "gsm8k": {"context": 16384, "suite": "clean", "env": "CLEAN_TASK"},
    "ifeval": {"context": 16384, "suite": "clean", "env": "CLEAN_TASK"},
    "ifbench": {"context": 16384, "suite": "clean", "env": "CLEAN_TASK"},
    "bfcl_v3": {"context": 16384, "suite": "clean_bfcl", "env": "BFCL_CATEGORIES"},
    "milu": {"context": 16384, "suite": "clean_indic", "env": "INDIC_TASK"},
    "arc_indic": {"context": 16384, "suite": "clean_indic", "env": "INDIC_TASK"},
    "belebele": {"context": 16384, "suite": "clean_indic", "env": "INDIC_TASK"},
}

TASK_ADAPTERS = {
    "bfcl_v3": (
        "clean_bfcl.py parses Spark <tool_call> blocks; external models need a "
        "model-specific tool-call adapter or the official BFCL harness."
    ),
}


def load() -> dict:
    return json.loads(SPEC.read_text())


def validate(spec: dict) -> list[str]:
    errors = []
    constraints = spec["constraints"]
    if constraints.get("no_h100") is not True:
        errors.append("no_h100 must be true")
    if constraints.get("no_training") is not True:
        errors.append("no_training must be true")
    if "h100" in constraints.get("instance_type", "").lower():
        errors.append("instance_type must not be H100")
    if constraints["contexts"]["math500"] != 32768:
        errors.append("MATH-500 context must be 32768")
    if constraints["contexts"]["thinking"] != 16384:
        errors.append("thinking context must be 16384")
    if constraints["contexts"]["code"] != 8192:
        errors.append("code context must be 8192")
    seen = set()
    for model in spec["models"]:
        mid = model["id"]
        if mid in seen:
            errors.append(f"duplicate model id: {mid}")
        seen.add(mid)
        if model["task_set"] not in spec["task_sets"]:
            errors.append(f"{mid}: unknown task_set {model['task_set']}")
        for task in spec["task_sets"][model["task_set"]]:
            if task not in KNOWN_TASKS:
                errors.append(f"{mid}: unknown task {task}")
        if model["template_mode"] not in {"spark_thinking", "thinking", "reasoning", "plain", "completion"}:
            errors.append(f"{mid}: unknown template_mode {model['template_mode']}")
    return errors


def readiness(model: dict) -> str:
    if model.get("gated"):
        return "blocked-gated"
    if model.get("harness_adapter"):
        return "needs-adapter"
    if model["fit"] == "multi_a10g":
        return "needs-multi-gpu"
    if model["fit"] == "single_a10g_int4":
        return "needs-quantization"
    if model["vllm"].startswith("verify"):
        return "needs-verification"
    return "ready"


def expand(spec: dict) -> list[dict]:
    runs = []
    for model in spec["models"]:
        for task in spec["task_sets"][model["task_set"]]:
            meta = KNOWN_TASKS[task]
            state = readiness(model)
            adapter = TASK_ADAPTERS.get(task) or model.get("harness_adapter")
            if adapter and state not in {"blocked-gated", "needs-multi-gpu", "needs-quantization"}:
                state = "needs-adapter"
            runs.append({
                "model": model["id"],
                "repo": model["repo"],
                "task": task,
                "suite": meta["suite"],
                "context": meta["context"],
                "template_mode": model["template_mode"],
                "fit": model["fit"],
                "vllm": model["vllm"],
                "gated": model["gated"],
                "readiness": state,
                "adapter": adapter,
            })
    return runs


def render_command(run: dict, spec: dict) -> str:
    ctx = run["context"]
    tag = f"ext-{run['model']}-{run['task']}"
    lines = [
        f"# {run['model']} / {run['task']} ({run['readiness']})",
        f"hf download {run['repo']} --local-dir /root/w/model",
        "cat > /root/w/engine_config.json <<'JSON'",
        json.dumps({
            "max_model_len": ctx,
            "gpu_memory_utilization": 0.90 if ctx > 16384 else 0.94,
            "max_num_seqs": 64 if ctx > 16384 else 512,
            "max_num_batched_tokens": ctx,
            "enforce_eager": False,
            "enable_prefix_caching": True,
            "enable_chunked_prefill": True,
            "generation_config": "vllm",
            "seed": 0,
        }, indent=2),
        "JSON",
        f"export SUITE={run['suite']}",
        f"export EVAL_TAG={tag}",
        f"export EVAL_MODEL_NAME={run['model']}",
        f"export EVAL_MODEL_S3=hf://{run['repo']}",
        "export EVAL_MODEL_SHA256=<hf-revision-sha>",
        f"export EVAL_CONTEXT={ctx}",
        f"export EVAL_VLLM_LEN={ctx}",
        f"export CLEAN_TEMPLATE_MODE={run['template_mode']}",
    ]
    if run["task"] == "bfcl_v3":
        lines.append("export BFCL_CATEGORIES=multiple,parallel,irrelevance")
    elif run["suite"] == "clean_indic":
        lines.append(f"export INDIC_TASK={run['task']}")
        lines.append("export EVAL_LANGS=hi,bn,ta,te,mr,gu,kn")
    else:
        lines.append(f"export CLEAN_TASK={run['task']}")
    lines += [
        f"export CLEAN_CAP={ctx}",
        "export CLEAN_SAMPLES=1",
        "export CLEAN_TEMPERATURE=0",
        "export CLEAN_TOP_P=1",
        "python -u /root/w/runner_suite.py",
    ]
    if run["adapter"]:
        lines.append(f"# ADAPTER REQUIRED: {run['adapter']}")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", help="print the dry-run command for one model")
    parser.add_argument("--json", action="store_true", help="emit the expanded runs as JSON")
    args = parser.parse_args()

    spec = load()
    errors = validate(spec)
    if errors:
        print("SPEC INVALID")
        for error in errors:
            print(f"  - {error}")
        return 1

    runs = expand(spec)
    if args.json:
        print(json.dumps({"runs": runs}, indent=2))
        return 0

    if args.model:
        selected = [r for r in runs if r["model"] == args.model]
        if not selected:
            print(f"unknown model: {args.model}")
            return 1
        for run in selected:
            print(render_command(run, spec))
            print()
        return 0

    print(f"{'model':38s} {'params':22s} {'fit':18s} {'vllm':24s} {'template':14s} {'readiness':20s}")
    print("-" * 140)
    for model in spec["models"]:
        print(
            f"{model['id']:38s} {model['params']:22s} {model['fit']:18s} "
            f"{model['vllm']:24s} {model['template_mode']:14s} {readiness(model):20s}"
        )

    counts: dict[str, int] = {}
    for run in runs:
        counts[run["readiness"]] = counts.get(run["readiness"], 0) + 1
    print()
    print(f"models: {len(spec['models'])}  runs: {len(runs)}")
    for key in sorted(counts):
        print(f"  {key}: {counts[key]} runs")
    print()
    print("No GPU was launched. Use --model <id> to print a dry-run command.")
    print("Gated models need HF access approval; multi-GPU models need g5.12xlarge.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
