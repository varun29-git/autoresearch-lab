"""Explicitly connect the specialist harness to the existing gVisor service.

The older remote adapter only patches spark_cpt.rl_code.run_program; the
specialist harness has its own runner and must be installed independently.
Infrastructure failures raise, rather than becoming incorrect model labels.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path


class InvalidCodeVerdict(RuntimeError):
    pass


class ScoringUnavailable(RuntimeError):
    pass


def collectively_verify(dist, operation, *, attempts=1):
    """All ranks retry or fail together; unavailable scores never become rewards."""
    from agent_rl.sandbox_client import SandboxUnavailable
    if not 1 <= attempts <= 3:raise ValueError('invalid scoring retry bound')
    for attempt in range(attempts):
        result=None;error=None
        try:result=operation()
        except (SandboxUnavailable,InvalidCodeVerdict) as exc:error=type(exc).__name__+': '+str(exc)
        failures=dist.gather_objects(error)
        if not any(failures):return result
        if attempt+1==attempts:raise ScoringUnavailable(next(x for x in failures if x))
        if dist.rank==0:print(json.dumps(dict(event='evaluation_scoring_retry',attempt=attempt+1,reward_applied=False)),flush=True)
        time.sleep(30)


def validate_verdict(result, total):
    if not isinstance(result, dict) or result.get('score_valid') is not True:
        raise InvalidCodeVerdict('code execution outcome is unavailable')
    for key in ('passed', 'total', 'attempted'):
        if type(result.get(key)) is not int:
            raise InvalidCodeVerdict('code verdict counts must be integers')
    passed, attempted = result['passed'], result['attempted']
    if result['total'] != total or not 0 <= passed <= attempted <= total or attempted < 1:
        raise InvalidCodeVerdict('code verdict population differs from requested tests')
    success = passed == total and attempted == total
    if type(result.get('success')) is not bool or result['success'] != success:
        raise InvalidCodeVerdict('inconsistent code success verdict')
    if success and result.get('error') is not None:
        raise InvalidCodeVerdict('successful code verdict contains an execution error')
    return passed, total, '' if success else str(result.get('error') or 'wrong_answer')[:320]


def install_client(client):
    from spark_rl import harness
    capabilities=client.capabilities()
    if capabilities.get('code_check') is not True:
        raise InvalidCodeVerdict('remote code runtime is not admitted')
    expected=os.environ.get('CI1_CODE_VERIFIER_SHA256')
    if expected and capabilities.get('code_verifier_sha256')!=expected:
        raise InvalidCodeVerdict('deployed code verifier changed')

    def check(source, gold):
        return validate_verdict(client.check_code(source, gold), len(gold['tests']))

    harness._REMOTE_CODE_RUNNER = check
    return client


def install_from_environment():
    from agent_rl.sandbox_client import SandboxClient
    keys = ('CI1_CODE_SANDBOX_ENDPOINT', 'CI1_CODE_SANDBOX_TOKEN_FILE', 'CI1_CODE_SANDBOX_CA_FILE')
    if any(not os.environ.get(k) for k in keys):
        raise InvalidCodeVerdict('code training requires the qualified remote sandbox; local execution is disabled')
    tokens = json.loads(Path(os.environ[keys[1]]).read_text())
    if not isinstance(tokens.get('train'), str) or len(tokens['train']) < 32:
        raise InvalidCodeVerdict('train-only sandbox credential required')
    client = SandboxClient(os.environ[keys[0]], tokens['train'], cafile=os.environ[keys[2]], timeout=240)
    try:
        return install_client(client)
    except BaseException:
        client.http.close()
        raise
