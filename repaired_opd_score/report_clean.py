"""Produce a concise status table for the clean paired A/B campaign."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from repaired_opd_score import launch_clean as C  # noqa: E402


def main() -> None:
    status = json.loads(subprocess.check_output(
        [sys.executable, str(HERE / "launch_clean.py"), "status"], text=True))
    running = {i["tag"] for i in status["instances"]}
    rows = []
    for spec in C.specs():
        tag = spec["tag"]
        final = HERE / "fetched_clean" / tag / "results" / tag / "final.json"
        if final.exists():
            data = json.loads(final.read_text())
            summary = data["summary"]
            rows.append({"tag": tag, "status": "complete", "summary": summary})
        elif tag in running:
            rows.append({"tag": tag, "status": "running"})
        else:
            rows.append({"tag": tag, "status": "pending_or_missing"})
    print(json.dumps({"instances": status["instances"], "tasks": rows}, indent=2))


if __name__ == "__main__":
    main()
