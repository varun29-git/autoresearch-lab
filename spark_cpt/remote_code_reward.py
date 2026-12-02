"""Opt-in replacement for the legacy local subprocess code runner.

Install explicitly before starting a trainer or data qualification worker.
No generated program is executed by the training machine.
"""
from __future__ import annotations

import json
from pathlib import Path


def install(endpoint, token_file, *, cafile, role='train'):
    from agent_rl.sandbox_client import SandboxClient
    from spark_cpt import rl_code

    if getattr(rl_code.run_program, '_remote_sandbox', False):
        raise RuntimeError('remote code runner already installed')
    client = SandboxClient(endpoint, json.loads(Path(token_file).read_text())[role],
                           cafile=cafile, timeout=240)
    if not client.capabilities().get('code_check'):
        raise RuntimeError('remote code execution is not admitted')

    def run_program(source, gold, python=None):
        if python not in (None, rl_code.PYTHON):
            raise ValueError('host Python overrides are not valid for the remote sandbox')
        result = client.check_code(source, gold)
        return result['passed'], result['total']

    run_program._remote_sandbox = True
    rl_code.run_program = run_program
    return client
