"""Suite runner executed inside one evaluation VM.

This reuses the repository's existing vLLM scorers unchanged:

* ``spark_cpt.indic_letter_eval`` for Indic MMLU / Indic MMLU-Pro (thinking high).
* ``spark_cpt.chat_eval`` for GSM8K / Indic GSM8K (thinking high).
* ``math500_turbo.remote_eval`` for MATH-500 (thinking high, 32K cap).

``remote_benchmarks.use_optimized_engine`` injects the measured vLLM engine
configuration into whichever scorer runs, which is the fast vLLM path.

Nothing here trains, converts or mutates a checkpoint.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

WORK = Path("/root/w")
MODEL = WORK / "model"


def _engine():
    from remote_benchmarks import use_optimized_engine

    return use_optimized_engine()


def run_mmlu():
    from spark_cpt import indic_letter_eval

    langs = os.environ["EVAL_LANGS"]
    tag = os.environ["EVAL_TAG"]
    out = WORK / "results" / tag
    out.mkdir(parents=True, exist_ok=True)
    sys.argv = [
        "indic_letter_eval.py",
        "--model", str(MODEL),
        "--scripts", str(WORK / "indic_scripts"),
        "--out", str(out),
        "--thinking",
        "--engine", "vllm",
        "--only", "mmlu_indic,mmlu_pro_indic",
        "--langs", langs,
        "--name", os.environ["EVAL_MODEL_NAME"],
    ]
    indic_letter_eval.main()
    return out


def run_gsm():
    from spark_cpt import chat_eval

    tag = os.environ["EVAL_TAG"]
    out = WORK / "results" / tag
    out.mkdir(parents=True, exist_ok=True)
    sys.argv = [
        "chat_eval.py",
        "--model", str(MODEL),
        "--name", os.environ["EVAL_MODEL_NAME"],
        "--tasks", os.environ["EVAL_GSM_TASKS"],
        "--engine", "vllm",
        "--out", str(out),
    ]
    chat_eval.main()
    return out


def run_math():
    from types import SimpleNamespace

    import remote_eval

    args = SimpleNamespace(
        role="a10g",
        checkpoint=WORK / "unused.pt",
        reference=MODEL,
        work=WORK,
    )
    remote_eval.run_session(args)
    return WORK / "results" / "a10g"


SUITES = {"mmlu": run_mmlu, "gsm": run_gsm, "math": run_math}


def main():
    suite = os.environ["SUITE"]
    if suite not in SUITES:
        raise SystemExit(f"unknown suite: {suite}")
    engine = _engine() if suite in ("mmlu", "gsm") else None
    print(json.dumps({"suite": suite, "tag": os.environ.get("EVAL_TAG"),
                      "engine": engine, "thinking": "high"}), flush=True)
    out = SUITES[suite]()
    done = {
        "suite": suite,
        "tag": os.environ.get("EVAL_TAG"),
        "model": os.environ.get("EVAL_MODEL_S3"),
        "model_sha256": os.environ.get("EVAL_MODEL_SHA256"),
        "thinking": "high",
        "engine": "vllm",
        "engine_config": engine or json.loads(
            (WORK / "engine_config.json").read_text()),
        "langs": os.environ.get("EVAL_LANGS"),
        "indic_langs": os.environ.get("GSM_INDIC_LANGS"),
        "tasks": os.environ.get("EVAL_GSM_TASKS"),
        "cap": os.environ.get("EVAL_CONTEXT"),
        "out": str(out),
        "status": "complete",
    }
    (WORK / "done.json").write_text(json.dumps(done, indent=2))
    (out / "done.json").write_text(json.dumps(done, indent=2))
    print(json.dumps({"ALL_DONE": done}), flush=True)


if __name__ == "__main__":
    main()
