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


def terminate(child, grace=30):
    try:
        os.killpg(child.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        child.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        child.wait()


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    parser.add_argument('--shutdown-seconds', type=int, default=840)
    parser.add_argument('--stall-seconds', type=float, default=2700,
                        help='Fail for job-controller recovery after this long without a training/monitor heartbeat')
    parser.add_argument('--kill-grace-seconds', type=float, default=30)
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
    last_progress = time.monotonic()
    last_stamp = None
    while child.poll() is None:
        try:
            stat = (output/'events.jsonl').stat()
            stamp = (stat.st_mtime_ns, stat.st_size)
        except FileNotFoundError:
            stamp = None
        if stamp != last_stamp:
            last_stamp, last_progress = stamp, time.monotonic()
        if not requested and args.stall_seconds > 0 and time.monotonic()-last_progress > args.stall_seconds:
            # Do not create STOP: it would turn the retry into an immediate
            # successful exit. Atomic checkpoints remain the recovery boundary.
            print(json.dumps(dict(event='supervisor_stall_recovery',
                                  stalled_seconds=time.monotonic()-last_progress)), flush=True)
            terminate(child, args.kill_grace_seconds)
            return 124
        if requested and time.monotonic()-requested[0] > args.shutdown_seconds:
            terminate(child, args.kill_grace_seconds)
            return 124
        time.sleep(1)
    print(json.dumps(dict(event='supervisor_exit', returncode=child.returncode)), flush=True)
    return child.returncode


if __name__ == '__main__':
    sys.exit(main())
