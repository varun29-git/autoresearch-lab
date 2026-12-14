"""Host-side grading of programs executed only in networkless gVisor containers.

Expected outputs stay in the trusted host process. Every case gets a fresh
container, so a candidate cannot modify the checker or carry state between cases.
This module never falls back to executing generated programs on the host.
"""
from __future__ import annotations

from decimal import Decimal, InvalidOperation
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
import time
import uuid


INTEGER = re.compile(r"[+-]?\d+\Z")


def started_program(state):
    """Only trusted Docker state distinguishes runtime faults from user exits."""
    return (isinstance(state,dict) and isinstance(state.get('StartedAt'),str)
            and not state['StartedAt'].startswith('0001-') and bool(state['StartedAt'])
            and (not state.get('Error') or state.get('OOMKilled') is True))


def same_text(actual, expected, checker):
    """Exact integers even under an explicitly requested float comparator."""
    if checker not in ("exact", "tokens", "tokens_casefold", "float_1e-6"):
        raise ValueError("unsupported_checker")
    normalized = lambda s: "\n".join(line.rstrip() for line in s.rstrip().splitlines())
    if normalized(actual) == normalized(expected):
        return True
    if checker == 'tokens_casefold':
        return actual.casefold().split() == expected.casefold().split()
    if checker == 'tokens':
        return actual.split() == expected.split()
    if checker == "exact":
        return False
    left, right = actual.split(), expected.split()
    if len(left) != len(right):
        return False
    for a, b in zip(left, right):
        if a == b:
            continue
        try:
            x, y = Decimal(a), Decimal(b)
        except InvalidOperation:
            return False
        if not x.is_finite() or not y.is_finite():
            return False
        if INTEGER.fullmatch(b):
            if x != y:
                return False
        elif abs(x - y) > max(Decimal('0.000001'), Decimal('0.000001') * abs(y)):
            return False
    return True


def same_value(actual, expected, checker):
    if isinstance(expected, bool) or expected is None:
        return type(actual) is type(expected) and actual == expected
    if isinstance(expected, int):
        return type(actual) is int and actual == expected
    if isinstance(expected, float):
        return (type(actual) in (int, float) and math.isfinite(actual)
                and (math.isclose(actual, expected, rel_tol=1e-6, abs_tol=1e-6)
                     if checker == 'float_1e-6' else actual == expected))
    if isinstance(expected, list):
        return (isinstance(actual, list) and len(actual) == len(expected)
                and all(same_value(a, b, checker) for a, b in zip(actual, expected)))
    if isinstance(expected, dict):
        return (isinstance(actual, dict) and actual.keys() == expected.keys()
                and all(same_value(actual[k], v, checker) for k, v in expected.items()))
    return type(actual) is type(expected) and actual == expected


class CodeRunner:
    def __init__(self, image, *, workers=16, docker='docker', job_seconds=180):
        if not re.fullmatch(r'.+@sha256:[0-9a-f]{64}', image):
            raise ValueError('code image must be pinned by digest')
        if not 1 <= workers <= 32:
            raise ValueError('invalid worker count')
        if sys.platform != 'linux':
            raise ValueError('code execution requires the Linux sandbox host')
        self.image, self.docker, self.job_seconds = image, docker, job_seconds
        self.slots = threading.BoundedSemaphore(workers)

    def _case(self, source, test, fn_name, checker, deadline):
        remaining = deadline - time.monotonic()
        if remaining <= 0 or not self.slots.acquire(timeout=max(0, remaining)):
            return False, 'job_deadline'
        name = 'ci1-case-' + uuid.uuid4().hex
        try:
            with tempfile.TemporaryDirectory(prefix='ci1-code-') as tmp:
                os.chmod(tmp, 0o755)
                program = Path(tmp, 'program.py')
                program.write_text(source)
                program.chmod(0o644)
                mounts = ['--mount', f'type=bind,src={program},dst=/program.py,readonly']
                entry = '/program.py'
                data = test.get('input', '')
                if fn_name:
                    wrapper = Path(tmp, 'call.py')
                    wrapper.write_text(
                        'import contextlib,io,json,runpy,sys\n'
                        'args=json.load(sys.stdin)\n'
                        'with contextlib.redirect_stdout(io.StringIO()):\n'
                        ' env=runpy.run_path("/program.py",run_name="program")\n'
                        f' fn=env.get({fn_name!r})\n'
                        f' if fn is None and "Solution" in env: fn=getattr(env["Solution"](),{fn_name!r})\n'
                        ' value=fn(*args)\n'
                        'print(json.dumps(value,allow_nan=False))\n')
                    wrapper.chmod(0o644)
                    mounts += ['--mount', f'type=bind,src={wrapper},dst=/call.py,readonly']
                    entry, data = '/call.py', json.dumps(test['args'], allow_nan=False)
                command = [self.docker, 'run', '-i', '--name', name,
                           '--runtime=runsc', '--network=none', '--read-only',
                           '--cap-drop=ALL', '--security-opt=no-new-privileges',
                           '--user=65532:65532', '--cpus=1', '--memory=4g', '--memory-swap=4g',
                           '--pids-limit=64', '--ulimit', 'fsize=1048576:1048576',
                           '--ulimit', 'cpu=5:5', '--log-driver=none',
                           '--tmpfs', '/tmp:rw,noexec,nosuid,size=128m',
                           *mounts, self.image, 'python3', '-I', entry]
                with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
                    # Files bound host memory even if the program floods output.
                    try:
                        result = subprocess.run(['prlimit', '--fsize=1048576:1048576', '--', *command],
                                                input=data.encode(), stdout=stdout, stderr=stderr,
                                                timeout=min(12, max(.01, deadline - time.monotonic())))
                    except subprocess.TimeoutExpired:
                        return False, 'execution_timeout'
                    stdout.seek(0); output = stdout.read((1 << 20) + 1)
                    stderr.seek(0); error = stderr.read(1024).decode(errors='replace')
                if result.returncode:
                    # Candidate stderr and exit statuses are untrusted. A
                    # program can deliberately print OCI errors or exit 125.
                    try:
                        inspected=subprocess.run([self.docker,'inspect','--format','{{json .State}}',name],
                            capture_output=True,text=True,timeout=5)
                        state=json.loads(inspected.stdout) if inspected.returncode==0 else None
                    except (ValueError,subprocess.TimeoutExpired):state=None
                    infrastructure = not started_program(state)
                    return False, 'infrastructure_failure' if infrastructure else 'program_exit'
                if len(output) >= 1 << 20:
                    return False, 'output_limit'
                if fn_name:
                    try:
                        actual = json.loads(output)
                    except (ValueError, UnicodeError):
                        return False, 'invalid_function_output'
                    passed = same_value(actual, test['output'], checker)
                else:
                    passed = same_text(output.decode('utf-8', 'replace'), str(test['output']), checker)
                return passed, None if passed else 'wrong_answer'
        finally:
            try:
                subprocess.run([self.docker, 'rm', '-f', name], stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL, timeout=15)
            finally:
                self.slots.release()

    def check(self, source, gold):
        if not isinstance(source, str) or len(source.encode()) > 1 << 20:
            raise ValueError('invalid_source_size')
        tests, checker = gold['tests'], gold.get('checker', 'exact')
        if not tests or len(tests) > 10000:
            raise ValueError('invalid_test_count')
        if checker not in ('exact', 'tokens', 'tokens_casefold', 'float_1e-6'):
            raise ValueError('unsupported_checker')
        fn_name = gold.get('fn_name')
        if fn_name and not re.fullmatch(r'[A-Za-z_]\w*', fn_name):
            raise ValueError('invalid_function_name')
        deadline = time.monotonic() + self.job_seconds
        passed, attempted = 0, 0
        # A failed case is sufficient for binary failure. Successful candidates
        # must pass every case; there is no smallest-12 selection.
        for test in tests:
            ok, error = self._case(source, test, fn_name, checker, deadline)
            attempted += 1
            if not ok:
                return dict(passed=passed, total=len(tests), attempted=attempted,
                            success=False, error=error,
                            score_valid=error not in ('job_deadline', 'infrastructure_failure'))
            passed += 1
        return dict(passed=passed, total=len(tests), attempted=attempted,
                    success=True, error=None, score_valid=True)
