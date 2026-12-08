"""Suite runner executed inside one evaluation VM.

Reuses the repository's existing vLLM scorers unchanged:

* ``spark_cpt.indic_letter_eval`` for Indic MMLU / MMLU-Pro / MILU / ARC / Belebele.
* ``spark_cpt.chat_eval`` for GSM8K / Indic GSM8K / code / agentic / instruction tasks.
* ``math500_turbo.remote_eval`` for greedy MATH-500 (32K cap).
* ``repaired_opd_score.sampled_math`` for sampled MATH-500 loop stress.

``remote_benchmarks.use_optimized_engine`` injects the measured vLLM engine
configuration into the chat and MCQ scorers (the fast vLLM path). Nothing here
trains, converts or mutates a checkpoint.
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


def _out() -> Path:
    out = WORK / "results" / os.environ["EVAL_TAG"]
    out.mkdir(parents=True, exist_ok=True)
    return out


def run_mmlu():
    from spark_cpt import indic_letter_eval

    out = _out()
    tasks = os.environ.get("EVAL_MMLU_TASKS", "mmlu_indic,mmlu_pro_indic")
    sys.argv = [
        "indic_letter_eval.py",
        "--model", str(MODEL),
        "--scripts", str(WORK / "indic_scripts"),
        "--out", str(out),
        "--engine", "vllm",
        "--only", tasks,
        "--langs", os.environ["EVAL_LANGS"],
        "--name", os.environ["EVAL_MODEL_NAME"],
    ]
    if os.environ.get("EVAL_MMLU_THINKING", "1") != "0":
        sys.argv.append("--thinking")
    indic_letter_eval.main()
    return out


def run_chat():
    from spark_cpt import chat_eval

    out = _out()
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


def run_math_sample():
    from sampled_math import run

    return run(_out())


def run_ifbench_diag():
    from ifbench_diag import run

    return run(_out())


def run_bfcl_extra():
    from bfcl_extra import run

    return run(_out())


def run_clean():
    import run_clean as dispatcher

    dispatcher.main()
    return _out()


def run_clean_indic():
    import run_clean_indic as dispatcher

    dispatcher.main()
    return _out()


def run_clean_bfcl():
    import run_clean_bfcl as dispatcher

    dispatcher.main()
    return _out()


def run_clean_indic_suite():
    import run_clean_indic_suite as dispatcher

    dispatcher.main()
    return _out()


SUITES = {
    "mmlu": run_mmlu,
    "gsm": run_chat,
    "chat": run_chat,
    "math": run_math,
    "math_sample": run_math_sample,
    "ifbench_diag": run_ifbench_diag,
    "bfcl_extra": run_bfcl_extra,
    "clean": run_clean,
    "clean_indic": run_clean_indic,
    "clean_indic_suite": run_clean_indic_suite,
    "clean_bfcl": run_clean_bfcl,
}


def _validate(suite: str, out: Path) -> None:
    """Reject empty or partial suites before writing any completion receipt."""
    required = []
    if suite in ("math_sample", "ifbench_diag", "bfcl_extra", "clean", "clean_indic", "clean_indic_suite", "clean_bfcl"):
        required = ["final.json"]
        if suite == "clean":
            data = json.loads((out / "final.json").read_text())
            if not data.get("summary", {}).get("n_generations"):
                raise RuntimeError("clean suite produced zero generations")
        if suite in ("clean_indic", "clean_indic_suite"):
            data = json.loads((out / "final.json").read_text())
            requested = set(os.environ.get("EVAL_LANGS", "").split(","))
            actual = set(data.get("summary", {}).get("cells", {}))
            if not requested.issubset(actual) or not data.get("summary", {}).get("n"):
                raise RuntimeError(f"missing Indic cells: {sorted(requested - actual)}")
    elif suite == "math":
        required = ["final.json"]
    elif suite == "mmlu":
        tasks = [x for x in os.environ.get("EVAL_MMLU_TASKS", "mmlu_indic,mmlu_pro_indic").split(",") if x]
        suffix = "_think" if os.environ.get("EVAL_MMLU_THINKING", "1") != "0" else ""
        required = [f"{task}{suffix}.json" for task in tasks]
    elif suite in ("gsm", "chat"):
        name = os.environ.get("EVAL_MODEL_NAME")
        if name:
            required = [f"{name}.json"]
    missing = [name for name in required if not (out / name).exists()]
    if required and missing:
        raise RuntimeError(f"{suite} produced no validated result: missing {missing}")
    if suite == "bfcl_extra":
        data = json.loads((out / "final.json").read_text())
        if not data.get("summary", {}).get("n"):
            raise RuntimeError("BFCL selected zero examples")


def _atomic_write(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def main():
    suite = os.environ["SUITE"]
    if suite not in SUITES:
        raise SystemExit(f"unknown suite: {suite}")
    engine = _engine() if suite in ("mmlu", "gsm", "chat", "bfcl_extra", "clean_indic", "clean_indic_suite", "clean_bfcl") else None
    tasks = os.environ.get("EVAL_MMLU_TASKS") or os.environ.get("EVAL_GSM_TASKS")
    thinking = os.environ.get("EVAL_THINKING", "high")
    print(json.dumps({"suite": suite, "tag": os.environ.get("EVAL_TAG"),
                      "engine": engine, "thinking": thinking, "tasks": tasks}), flush=True)
    result = SUITES[suite]()
    out = result if isinstance(result, Path) else _out()
    _validate(suite, out)
    done = {
        "suite": suite,
        "tag": os.environ.get("EVAL_TAG"),
        "model": os.environ.get("EVAL_MODEL_S3"),
        "model_sha256": os.environ.get("EVAL_MODEL_SHA256"),
        "thinking": thinking,
        "engine": "vllm",
        "engine_config": engine or json.loads((WORK / "engine_config.json").read_text()),
        "langs": os.environ.get("EVAL_LANGS"),
        "indic_langs": os.environ.get("GSM_INDIC_LANGS"),
        "tasks": tasks,
        "cap": os.environ.get("EVAL_CONTEXT"),
        "out": str(out),
        "status": "complete",
    }
    blob = json.dumps(done, indent=2)
    _atomic_write(out / "done.json", blob)
    _atomic_write(WORK / "done.json", blob)
    print(json.dumps({"ALL_DONE": done}), flush=True)


if __name__ == "__main__":
    main()
