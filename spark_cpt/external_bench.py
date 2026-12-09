"""Run external models through the clean harness after the main benchmark.

English models are evaluated on English suites only; Indic models on Indic
suites only. Each model runs on both GPUs (two shards) and writes a merged
SUMMARY.json under ``--root/<model-id>/``.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ENGLISH_SUITES = "math500,gsm8k,ifeval,ifbench,mmlu,mmlu_pro,gpqa,aime2026"
INDIC_SUITES = (
    "milu_1_5,bhashabench,indic_mmlu_pro,indic_arc_challenge,indic_gsm8k,"
    "indic_math_500,indic_ifeval,indic_humaneval,indic_mbpp,"
    "xorqa_in,crosssum_in,belebele"
)

MODELS = [
    # English models -> English suites
    {"id": "qwen3.5-2b", "repo": "Qwen/Qwen3.5-2B", "suites": ENGLISH_SUITES,
     "template": "thinking", "language_model_only": True},
    {"id": "gemma-4-e2b-it", "repo": "google/gemma-4-E2B-it", "suites": ENGLISH_SUITES,
     "template": "thinking", "language_model_only": True},
    # Indic models -> Indic suites
    {"id": "dhir-2b", "repo": "zenteiq-ai/Dhir-2B", "suites": INDIC_SUITES,
     "template": "plain", "language_model_only": False},
    {"id": "dhir-5b-a1.7b", "repo": "zenteiq-ai/Dhir-5B-A1.7B", "suites": INDIC_SUITES,
     "template": "plain", "language_model_only": False},
    {"id": "krutrim-2-instruct", "repo": "krutrim-ai-labs/Krutrim-2-instruct", "suites": INDIC_SUITES,
     "template": "plain", "language_model_only": False},
]


def _run_model(model: dict, args: argparse.Namespace, root: Path) -> dict:
    out_dir = root / model["id"]
    out_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["ANTIDOOM_VLLM_LANGUAGE_MODEL_ONLY"] = "1" if model["language_model_only"] else "0"
    thinking = "high" if model["template"] == "thinking" else "off"
    procs = []
    for shard in (0, 1):
        cmd = [
            sys.executable, "-m", "spark_cpt.antidoom_v3_confirm", "run",
            "--model", model["repo"],
            "--out-dir", str(out_dir),
            "--suites", model["suites"],
            "--cache-dir", args.cache_dir,
            "--workdir", args.workdir,
            "--ifbench-root", args.ifbench_root,
            "--shard", str(shard), "--shards", "2",
            "--thinking", thinking,
            "--template-mode", model["template"],
            "--gpu-mem", str(args.gpu_mem),
            "--seqs", str(args.seqs),
        ]
        procs.append(subprocess.Popen(cmd, env=env))
    codes = [p.wait() for p in procs]
    subprocess.run([
        sys.executable, "-m", "spark_cpt.antidoom_v3_confirm", "merge",
        "--out-dir", str(out_dir),
        "--summary-out", str(out_dir / "SUMMARY.json"),
        "--suites", model["suites"],
        "--shards", "2",
        "--thinking", thinking,
    ], env=env)
    return {"returncodes": codes}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/data/terminus_bench_20261209/external")
    ap.add_argument("--workdir", default="/data/antidoom_v3_20261208")
    ap.add_argument("--ifbench-root", default="/data/antidoom_v3_20261208/IFBench")
    ap.add_argument("--cache-dir", default="/data/terminus_bench_20261209/cache")
    ap.add_argument("--gpu-mem", type=float, default=0.92)
    ap.add_argument("--seqs", type=int, default=512)
    ap.add_argument("--only", default="")
    args = ap.parse_args()

    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    only = {s.strip() for s in args.only.split(",") if s.strip()}
    results = {}
    for model in MODELS:
        if only and model["id"] not in only:
            continue
        print(f"[external] running {model['id']} ({model['template']})", flush=True)
        try:
            results[model["id"]] = _run_model(model, args, root)
        except Exception as exc:
            results[model["id"]] = {"error": f"{type(exc).__name__}: {exc}"}
            print(f"[external] {model['id']} failed: {exc}", flush=True)
    (root / "EXTERNAL_SUMMARY.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
