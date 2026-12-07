"""Fill free A10G slots with the remaining clean paired A/B jobs."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from repaired_opd_score import launch_clean as C  # noqa: E402

MAX_INSTANCES = 6


def main() -> None:
    status = json.loads(subprocess.check_output(
        [sys.executable, str(HERE / "launch_clean.py"), "status"], text=True))
    running = {item["tag"] for item in status["instances"]}
    free = max(0, MAX_INSTANCES - len(running))
    deployments = json.loads(C.DEPLOYMENT.read_text()) if C.DEPLOYMENT.exists() else {"launches": []}
    launched = {r["tag"] for r in deployments.get("launches", [])} | running
    pending = [s["tag"] for s in C.specs() if s["tag"] not in launched]
    print(json.dumps({"running": sorted(running), "free": free,
                      "pending": pending, "launched": sorted(launched)}))
    if free and pending:
        subprocess.run([sys.executable, str(HERE / "launch_clean.py"), "launch",
                        "--only", ",".join(pending[:free]), "--slots", str(free)],
                       check=False)
    elif not pending:
        print("ALL_CLEAN_SPECS_LAUNCHED")


if __name__ == "__main__":
    main()
