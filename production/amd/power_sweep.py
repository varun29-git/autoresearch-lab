"""Record a sustained power-cap sweep. This does not change weights.

The plan is the four caps below. --apply asks rocm-smi to set one cap on
this machine and then returns. It does not start training.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess

CAPS_WATTS = (750, 700, 650, 600)


def plan():
    return {
        "caps_watts": list(CAPS_WATTS),
        "measure": ["average_step_seconds", "gpu_clock_mhz", "power_watts", "throttle"],
        "changes_weights": False,
    }


def apply_cap(watts):
    if watts not in CAPS_WATTS:
        raise ValueError(f"power cap must be one of {CAPS_WATTS}")
    executable = shutil.which("rocm-smi")
    if executable is None:
        raise RuntimeError("rocm-smi is not on PATH")
    subprocess.run([executable, "--setpoweroverdrive", str(watts)], check=True)
    return watts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", type=int)
    args = parser.parse_args(argv)
    if args.apply is None:
        print(json.dumps(plan()))
        return
    print(json.dumps({"applied_watts": apply_cap(args.apply)}))


if __name__ == "__main__":
    main()
