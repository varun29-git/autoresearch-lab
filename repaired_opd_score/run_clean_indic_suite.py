"""In-VM clean Indic-LLM-Eval-Suite task dispatcher."""
from __future__ import annotations

import json
import os
from pathlib import Path

WORK = Path("/root/w")


def main() -> None:
    from remote_benchmarks import use_optimized_engine

    engine = use_optimized_engine()
    from clean_indic_suite import run

    task = os.environ["INDIC_SUITE_TASK"]
    langs = [x for x in os.environ["EVAL_LANGS"].split(",") if x]
    out = WORK / "results" / os.environ["EVAL_TAG"]
    summary = run(
        task,
        langs,
        WORK / "model",
        out,
        cap=int(os.environ.get("CLEAN_CAP", "16384")),
        limit=int(os.environ["INDIC_LIMIT"]) if os.environ.get("INDIC_LIMIT") else None,
        thinking=os.environ.get("CLEAN_THINKING", "1") == "1",
    )
    done = {
        "suite": "clean_indic_suite",
        "tag": os.environ.get("EVAL_TAG"),
        "task": task,
        "status": "complete",
        "model": os.environ.get("EVAL_MODEL_S3"),
        "model_sha256": os.environ.get("EVAL_MODEL_SHA256"),
        "engine": engine,
        "summary": summary,
    }
    blob = json.dumps(done, indent=2)
    for path in (out / "done.json", WORK / "done.json"):
        tmp = path.with_suffix(".tmp")
        tmp.write_text(blob)
        tmp.replace(path)
    print(json.dumps({"ALL_DONE": done}), flush=True)


if __name__ == "__main__":
    main()
