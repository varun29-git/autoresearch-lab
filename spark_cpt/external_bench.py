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
# Headline comparison set only: MILU, Indic-MMLU-Pro, Indic-ARC-Challenge,
# Belebele, English MMLU. External models run non-thinking.
HEADLINE_SUITES = "milu_1_5,indic_mmlu_pro,indic_arc_challenge,belebele,mmlu,indic_gsm8k"
DHIR2B_MISSING = HEADLINE_SUITES
DHIR5B_MISSING = HEADLINE_SUITES
KRUTRIM_MISSING = HEADLINE_SUITES
PARAM1_MISSING = HEADLINE_SUITES
# Non-thinking models answer MCQs in a few tokens; a 16k cap just lets them
# ramble and stalls the run. 4k is ample for every headline suite.
CAP_OVERRIDES: dict[str, int] = {
    "milu_1_5": 1024,
    "indic_mmlu_pro": 1024,
    "indic_arc_challenge": 1024,
    "belebele": 1024,
    "mmlu": 1024,
    "indic_gsm8k": 1024,
}
MODELS = [
    # English models: all suites already published -> nothing to run.
    # Indic models: only the unpublished cells.
    # max_model_len must not exceed the model's max_position_embeddings.
    {"id": "dhir-2b", "repo": "zenteiq-ai/Dhir-2B", "suites": DHIR2B_MISSING,
     "template": "plain", "language_model_only": False, "max_model_len": 16384},
    # vLLM fuses the MoE experts and breaks this model's forward; force the
    # dense Transformers backend so the model keeps its own expert list.
    {"id": "dhir-5b-a1.7b", "repo": "zenteiq-ai/Dhir-5B-A1.7B", "suites": DHIR5B_MISSING,
     "template": "plain", "language_model_only": False, "max_model_len": 16384,
     "env": {"VLLM_DISABLE_MOE_FUSION": "1"}},
    {"id": "param1-2.9b-instruct", "repo": "bharatgenai/Param-1-2.9B-Instruct", "suites": PARAM1_MISSING,
     "template": "plain", "language_model_only": False, "max_model_len": 8192},
    # 12B runs last so the fast 2-3B numbers land first. It rambles badly on
    # MCQs, so the remaining suites get a 1k cap (MILU already ran at 4k).
    {"id": "krutrim-2-instruct", "repo": "krutrim-ai-labs/Krutrim-2-instruct", "suites": KRUTRIM_MISSING,
     "template": "plain", "language_model_only": False, "max_model_len": 32768,
     "cap_overrides": {"milu_1_5": 4096, "indic_mmlu_pro": 1024,
                       "indic_arc_challenge": 1024, "belebele": 1024, "mmlu": 1024,
                       "indic_gsm8k": 1024}},
    # Published English-only models: run the full headline set so every cell
    # in the comparison table is measured, not copied from a model card.
    # Gemma rambles badly on MCQs; 1k is enough for a non-thinking answer.
    {"id": "gemma-4-e2b-it", "repo": "google/gemma-4-E2B-it", "suites": HEADLINE_SUITES,
     "template": "plain", "language_model_only": True, "max_model_len": 32768,
     "cap_overrides": {"milu_1_5": 1024, "indic_mmlu_pro": 1024,
                       "indic_arc_challenge": 1024, "belebele": 1024, "mmlu": 1024}},
    # Sarvam-1 is a base completion model and is not comparable to instruct
    # models on chat/MCQ. Granite 4.2 3B has no Indic languages, so it is
    # replaced by Indic-capable instruct models.
    {"id": "indicgemma-2b", "repo": "Telugu-LLM-Labs/Indic-gemma-2b-finetuned-sft-Navarasa-2.0",
     "suites": HEADLINE_SUITES, "template": "plain", "language_model_only": False,
     "max_model_len": 8192, "prompt_format": "alpaca"},
    # Sarvam-30B is too large and its scores are already published; Sarvam-1 is
    # a base completion model, so its row is labeled as not directly comparable.
    {"id": "sarvam-1", "repo": "sarvamai/sarvam-1", "suites": HEADLINE_SUITES,
     "template": "plain", "language_model_only": False, "max_model_len": 8192},
    # Hybrid Gated DeltaNet + MoE; disable eager so CUDA graphs can be used.
    {"id": "qwen3.5-2b", "repo": "Qwen/Qwen3.5-2B", "suites": HEADLINE_SUITES,
     "template": "plain", "language_model_only": True, "max_model_len": 8192,
     "env": {"ANTIDOOM_VLLM_EAGER": "0"}},
    {"id": "lfm3-1.7b", "repo": "LiquidAI/LFM3-1.7B", "suites": HEADLINE_SUITES,
     "template": "plain", "language_model_only": False, "max_model_len": 8192},
    # Param2 is gated; access must be granted on the HF page before it runs.
    {"id": "param2-17b-a2.4b-thinking", "repo": "bharatgenai/Param2-17B-A2.4B-Thinking",
     "suites": HEADLINE_SUITES, "template": "plain", "language_model_only": False,
     "max_model_len": 32768},
    # Param2 is a thinking model; English MMLU needs thinking mode + the
    # system message from its card, otherwise the scorer cannot parse it.
    {"id": "param2-17b-a2.4b-thinking-mmlu", "repo": "bharatgenai/Param2-17B-A2.4B-Thinking",
     "suites": "mmlu", "template": "thinking", "language_model_only": False,
     "max_model_len": 32768, "system_prompt": "You are helpful assistant."},
]


def _run_model(model: dict, args: argparse.Namespace, root: Path) -> dict:
    out_dir = root / model["id"]
    out_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["ANTIDOOM_VLLM_LANGUAGE_MODEL_ONLY"] = "1" if model["language_model_only"] else "0"
    env.update(model.get("env", {}))
    # Ensure the HF token reaches the subprocess even if the shell export was lost.
    token_file = Path(args.workdir) / "hf_token"
    if token_file.is_file():
        token = token_file.read_text().strip()
        if token:
            env["HF_TOKEN"] = token
            env["HUGGING_FACE_HUB_TOKEN"] = token
    thinking = "high" if model["template"] == "thinking" else "off"
    caps = model.get("cap_overrides", CAP_OVERRIDES)
    cap_overrides = ",".join(f"{k}={v}" for k, v in caps.items())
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
            "--max-model-len", str(model.get("max_model_len", 32768)),
            "--cap-overrides", cap_overrides,
            "--prompt-format", model.get("prompt_format", "chat"),
            "--system-prompt", model.get("system_prompt", ""),
        ]
        # Pin each shard to its own GPU; without this both land on GPU 1.
        shard_env = dict(env)
        shard_env["HIP_VISIBLE_DEVICES"] = str(shard)
        shard_env["CUDA_VISIBLE_DEVICES"] = str(shard)
        procs.append(subprocess.Popen(cmd, env=shard_env))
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
    summary_path = root / "EXTERNAL_SUMMARY.json"
    merged = {}
    if summary_path.exists():
        try:
            merged = json.loads(summary_path.read_text())
        except Exception:
            merged = {}
    merged.update(results)
    summary_path.write_text(json.dumps(merged, indent=2))
    print(json.dumps(results, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
