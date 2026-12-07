"""In-VM dispatcher for the clean paired A/B evaluator."""
from __future__ import annotations

import json
import os
from pathlib import Path

WORK = Path("/root/w")


def main() -> None:
    from remote_benchmarks import use_optimized_engine

    engine = use_optimized_engine()
    from clean_eval import run

    task = os.environ["CLEAN_TASK"]
    out = WORK / "results" / os.environ["EVAL_TAG"]
    summary = run(
        task,
        WORK / "model",
        out,
        cap=int(os.environ.get("CLEAN_CAP", "16384")),
        samples=int(os.environ.get("CLEAN_SAMPLES", "1")),
        temperature=float(os.environ.get("CLEAN_TEMPERATURE", "0")),
        top_p=float(os.environ.get("CLEAN_TOP_P", "1")),
        seed=int(os.environ.get("CLEAN_SEED", "0")),
        limit=int(os.environ["CLEAN_LIMIT"]) if os.environ.get("CLEAN_LIMIT") else None,
        template_mode=os.environ.get("CLEAN_TEMPLATE_MODE", "spark_thinking"),
    )
    done = {
        "suite": "clean",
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
