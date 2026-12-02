"""Constrain crash artifacts before importing the GPU training runtime."""
from __future__ import annotations

import errno
import os
from pathlib import Path
import resource
import sys


def constrain_crash_artifacts():
    # This installed ROCr recognizes DISABLE_COREDUMP_ON_EXCEPTION, not the
    # often suggested HSA_ENABLE_COREDUMP variable. /dev/null is a second guard.
    os.environ['HSA_DISABLE_COREDUMP_ON_EXCEPTION']='1'
    os.environ['HSA_COREDUMP_PATTERN']='/dev/null'
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    if os.environ.get('CI1_REQUIRE_READONLY_ROOT') == '1':
        path=Path('/.ci1-root-write-probe')
        try:
            with path.open('x') as handle:handle.write('probe')
        except OSError as error:
            if error.errno!=errno.EROFS:
                raise RuntimeError('root must be mounted read-only, not merely permission restricted') from error
        else:
            path.unlink()
            raise RuntimeError('refusing GPU startup with a writable root filesystem')
    os.chdir('/')


def main():
    constrain_crash_artifacts()
    from specialist_rl.overnight_supervisor import main as supervise
    return supervise()


if __name__=='__main__':sys.exit(main())
