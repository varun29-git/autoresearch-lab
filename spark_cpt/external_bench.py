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

# Only the cells that are NOT already published in the model cards.
# Qwen3.5-2B and Gemma 4 E2B publish every English suite we run, so they are
# skipped entirely. The Indic models publish some suites; only the gaps run.
DHIR2B_MISSING = (
    "milu_1_5,indic_mmlu_pro,indic_arc_challenge,indic_gsm8k,indic_ifeval,"
    "indic_humaneval,indic_mbpp,indic_math_500,indic_aime_2026,"
    "indic_frontier_math,wmt24pp"
)
DHIR5B_MISSING = (
    "indic_mmlu_pro,indic_arc_challenge,indic_gsm8k,indic_ifeval,"
    "indic_humaneval,indic_mbpp,indic_math_500,indic_aime_2026,"
    "indic_frontier_math,wmt24pp"
)
KRUTRIM_MISSING = (
    "milu_1_5,belebele,indic_mmlu_pro,indic_arc_challenge,indic_gsm8k,"
    "indic_ifeval,indic_humaneval,indic_mbpp,indic_math_500,"
    "indic_aime_2026,indic_frontier_math,wmt24pp"
)
PARAM1_MISSING = (
    "milu_1_5,belebele,indic_mmlu_pro,indic_arc_challenge,indic_gsm8k,"
    "indic_ifeval,indic_humaneval,indic_mbpp,indic_math_500,"
    "indic_aime_2026,indic_frontier_math,wmt24pp,xorqa_in,crosssum_in"
)
BHARATGPT_MISSING = (
    "milu_1_5,belebele,indic_mmlu_pro,indic_arc_challenge,indic_gsm8k,"
    "indic_ifeval,indic_humaneval,indic_mbpp,indic_math_500,"
    "indic_aime_2026,indic_frontier_math,wmt24pp,xorqa_in,crosssum_in"
)

MODELS = [
    # English models: all suites already published -> nothing to run.
    # Indic models: only the unpublished cells.
    {"id": "dhir-2b", "repo": "zenteiq-ai/Dhir-2B", "suites": DHIR2B_MISSING,
     "template": "plain", "language_model_only": False},
    {"id": "dhir-5b-a1.7b", "repo": "zenteiq-ai/Dhir-5B-A1.7B", "suites": DHIR5B_MISSING,
     "template": "plain", "language_model_only": False},
    {"id": "param1-2.9b-instruct", "repo": "bharatgenai/Param-1-2.9B-Instruct", "suites": PARAM1_MISSING,
     "template": "plain", "language_model_only": False},
    {"id": "bharatgpt-3b-indic", "repo": "CoRover/BharatGPT-3B-Indic", "suites": BHARATGPT_MISSING,
     "template": "plain", "language_model_only": False},
    # 12B runs last so the fast 2-3B numbers land first.
    {"id": "krutrim-2-instruct", "repo": "krutrim-ai-labs/Krutrim-2-instruct", "suites": KRUTRIM_MISSING,
     "template": "plain", "language_model_only": False},
]


def _run_model(model: dict, args: argparse.Namespace, root: Path) -> dict:
    out_dir = root / model["id"]
    out_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["ANTIDOOM_VLLM_LANGUAGE_MODEL_ONLY"] = "1" if model["language_model_only"] else "0"
    # Ensure the HF token reaches the subprocess even if the shell export was lost.
    token_file = Path(args.workdir) / "hf_token"
    if token_file.is_file():
        token = token_file.read_text().strip()
        if token:
            env["HF_TOKEN"] = token
            env["HUGGING_FACE_HUB_TOKEN"] = token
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
