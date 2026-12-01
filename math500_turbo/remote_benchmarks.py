from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

from remote_eval import convert_checkpoint, upload

NAME = "sft_v1_s16384_u3120_high"
LANGS = "en,hi,bn,ta,te,mr,gu,kn"


def use_optimized_engine() -> dict:
    import vllm

    config_path = Path(__file__).resolve().with_name("engine_config.json")
    config = json.loads(config_path.read_text())
    config = {key: value for key, value in config.items() if value is not None}
    original_llm = vllm.LLM

    def configured_llm(model, **kwargs):
        kwargs.update(config)
        return original_llm(model, **kwargs)

    vllm.LLM = configured_llm
    return config


def run_chat_suite(suite: str, model: Path, results: Path) -> None:
    from spark_cpt import chat_eval

    tasks = {
        "gsm": "gsm8k_think,gsm8k_indic_think",
        "reasoning": "gpqa_diamond,aime2026,ifeval,bfcl_simple_think,ifbench",
    }[suite]
    sys.argv = [
        "chat_eval.py",
        "--model", str(model),
        "--name", NAME,
        "--tasks", tasks,
        "--engine", "vllm",
        "--out", str(results),
    ]
    chat_eval.main()


def run_mmlu(model: Path, results: Path) -> None:
    from spark_cpt import indic_letter_eval

    sys.argv = [
        "indic_letter_eval.py",
        "--model", str(model),
        "--scripts", "/root/w/indic_scripts",
        "--out", str(results),
        "--thinking",
        "--engine", "vllm",
        "--only", "mmlu_pro_indic,mmlu_indic",
        "--langs", LANGS,
        "--name", NAME,
    ]
    indic_letter_eval.main()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=("mmlu", "gsm", "reasoning"), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    args = parser.parse_args()

    model = args.work / "model"
    results = args.work / "results" / args.suite
    results.mkdir(parents=True, exist_ok=True)
    if not (model / "model.safetensors").exists():
        convert_checkpoint(args.checkpoint, args.reference, model, results / "conversion.json")
    if args.checkpoint.exists():
        args.checkpoint.unlink()

    os.environ.update({
        "EVAL_THINKING": "high",
        "EVAL_CONTEXT": "16384",
        "EVAL_VLLM_LEN": "16384",
        "EVAL_VLLM_WAVE": "512",
        "GSM_THINK_NEW": "16384",
        "GSM_FINISH": "0",
        "GSM_N": "1319",
        "MMLU_REASONING": "high",
        "MMLU_THINK_NEW": "16384",
        "MMLU_VLLM_LEN": "16384",
        "MMLU_VLLM_WAVE": "512",
        "IFBENCH_ROOT": "/root/w/IFBench",
    })
    engine = use_optimized_engine()
    print(json.dumps({"suite": args.suite, "thinking": "high", "engine": engine}), flush=True)
    if args.suite == "mmlu":
        run_mmlu(model, results)
    else:
        run_chat_suite(args.suite, model, results)

    done = {
        "suite": args.suite,
        "checkpoint": os.environ.get("CHECKPOINT_S3"),
        "checkpoint_etag": os.environ.get("CHECKPOINT_ETAG"),
        "update": 3120,
        "thinking": "high",
        "dtype": "bfloat16",
        "engine": engine,
        "status": "complete",
    }
    done_path = results / "done.json"
    done_path.write_text(json.dumps(done, indent=2))
    upload(done_path, "DONE_PUT_URL")
    print(json.dumps({"ALL_DONE": done}), flush=True)


if __name__ == "__main__":
    main()
