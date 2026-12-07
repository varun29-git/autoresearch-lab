"""In-VM official-BFCL dispatcher."""
from __future__ import annotations

import json
import os
from pathlib import Path

WORK = Path("/root/w")


def main() -> None:
    from remote_benchmarks import use_optimized_engine

    engine = use_optimized_engine()
    from clean_bfcl import run

    categories = [x for x in os.environ.get("BFCL_CATEGORIES", "multiple,parallel,irrelevance").split(",") if x]
    out = WORK / "results" / os.environ["EVAL_TAG"]
    summary = run(categories, WORK / "model", out,
                  cap=int(os.environ.get("CLEAN_CAP", "16384")),
                  limit=int(os.environ["BFCL_LIMIT"]) if os.environ.get("BFCL_LIMIT") else None,
                  revision=os.environ.get("BFCL_REVISION") or None)
    done = {
        "suite": "clean_bfcl", "tag": os.environ.get("EVAL_TAG"),
        "status": "complete", "model": os.environ.get("EVAL_MODEL_S3"),
        "model_sha256": os.environ.get("EVAL_MODEL_SHA256"),
        "engine": engine, "summary": summary,
    }
    blob = json.dumps(done, indent=2)
    for path in (out / "done.json", WORK / "done.json"):
        tmp = path.with_suffix(".tmp")
        tmp.write_text(blob)
        tmp.replace(path)
    print(json.dumps({"ALL_DONE": done}), flush=True)


if __name__ == "__main__":
    main()
