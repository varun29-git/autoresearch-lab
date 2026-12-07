"""Fill free A10G slots with the next unlaunched phase-2 benchmark jobs.

Invoked by a scheduled automation every 15 minutes. Never launches more than
the free vCPU slots (six g5.2xlarge = the 48 vCPU All-G quota), and skips any
tag that is already recorded or has a live instance.
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from repaired_opd_score import launch_repaired as L  # noqa: E402

PHASE2 = [spec["tag"] for spec in L.specifications()
          if spec["tag"] not in {"mmlu-a", "mmlu-b", "gsm-en", "gsm-indic-a",
                                 "gsm-indic-b", "math500-32k"}]
MAX_INSTANCES = 6


def main() -> None:
    status = json.loads(subprocess.check_output(
        [sys.executable, str(HERE / "launch_repaired.py"), "status"], text=True))
    running = {item["tag"] for item in status["instances"]}
    free = max(0, MAX_INSTANCES - len(running))
    deployments = json.loads(L.DEPLOYMENT.read_text()) if L.DEPLOYMENT.exists() else {"launches": []}
    launched = {record["tag"] for record in deployments.get("launches", [])} | running
    pending = [tag for tag in PHASE2 if tag not in launched]
    print(json.dumps({"running": sorted(running), "free": free,
                      "pending": pending, "launched": sorted(launched)}))
    if free and pending:
        tags = pending[:free]
        subprocess.run([sys.executable, str(HERE / "launch_repaired.py"), "launch",
                        "--only", ",".join(tags), "--slots", str(free)], check=False)
    elif not pending:
        print("ALL_PHASE2_LAUNCHED")


if __name__ == "__main__":
    main()
