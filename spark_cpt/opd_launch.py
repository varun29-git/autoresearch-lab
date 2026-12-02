"""Foreground supervisor for one two-GPU prepared-OPD allocation.

Termination asks the trainer to checkpoint through its STOP file. It does not
forward torchrun's short SIGTERM grace to workers in the middle of an update.
No cloud provisioning or GPU allocation happens in this module.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    parser.add_argument('--shutdown-seconds', type=int, default=840)
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    if not command:
        parser.error('trainer command required')
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    requested = []
    def stop(sig, _):
        if not requested:
            requested.append(time.monotonic())
        (output/'STOP').touch()
        print(json.dumps(dict(event='supervisor_stop_requested', signal=sig)), flush=True)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    child = subprocess.Popen(command, start_new_session=True)
    while child.poll() is None:
        if requested and time.monotonic()-requested[0] > args.shutdown_seconds:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
            return 124
        time.sleep(1)
    print(json.dumps(dict(event='supervisor_exit', returncode=child.returncode)), flush=True)
    return child.returncode


if __name__ == '__main__':
    sys.exit(main())
