import json
from types import SimpleNamespace
from unittest.mock import patch
import pytest
from agent_rl.sandbox_client import SandboxClient,SandboxUnavailable
from agent_rl.sandbox_code import CodeRunner,started_program
from spark_rl.remote_verifier import collectively_verify,ScoringUnavailable


def test_stateless_code_retry_keeps_identical_contract_and_never_makes_outage_a_reward():
    c=SandboxClient.__new__(SandboxClient);calls=[]
    valid=dict(score_valid=True,success=True,passed=1,total=1,attempted=1,error=None)
    def request(*args,**kwargs):
        calls.append((args,kwargs))
        return dict(score_valid=False,error='infrastructure_failure') if len(calls)<3 else valid
    c.request=request
    with patch('agent_rl.sandbox_client.time.sleep'):assert c.check_code('print(5)',{'tests':[{}]})==valid
    assert calls[0]==calls[1]==calls[2]
    c.request=lambda *a,**k:dict(score_valid=False,error='infrastructure_failure')
    with patch('agent_rl.sandbox_client.time.sleep'),pytest.raises(SandboxUnavailable):c.check_code('x',{})


def test_all_ranks_agree_on_scorer_failure_before_gradient_collectives():
    class Dist:
        def __init__(self,values):self.values=values;self.calls=[]
        def gather_objects(self,value):self.calls.append(value);return self.values
    healthy=Dist([None,'SandboxUnavailable: unavailable'])
    with pytest.raises(ScoringUnavailable):collectively_verify(healthy,lambda:[1,2])
    assert healthy.calls==[None]
    failing=Dist([None,'SandboxUnavailable: unavailable'])
    def unavailable():raise SandboxUnavailable('unavailable')
    with pytest.raises(ScoringUnavailable):collectively_verify(failing,unavailable)
    assert len(failing.calls)==1
    assert collectively_verify(Dist([None,None]),lambda:[1])==[1]


def test_untrusted_exit_code_and_oci_stderr_cannot_forge_runtime_failure():
    state={'StartedAt':'2026-12-14T00:00:00Z','Error':''}
    assert started_program(state)
    assert not started_program({'StartedAt':'0001-01-01T00:00:00Z','Error':''})
    assert not started_program({'StartedAt':'2026-12-14','Error':'trusted runtime failure'})
    with patch('agent_rl.sandbox_code.sys.platform','linux'):
        runner=CodeRunner('python@sha256:'+'1'*64,workers=1)
    for exitcode in [1,125,126,127,137]:
        def run(argv,**kw):
            if argv[0]=='prlimit':
                kw['stderr'].write(b'OCI runtime fake');return SimpleNamespace(returncode=exitcode)
            if argv[1]=='inspect':return SimpleNamespace(returncode=0,stdout=json.dumps(state))
            return SimpleNamespace(returncode=0)
        with patch('agent_rl.sandbox_code.subprocess.run',side_effect=run):
            outcome=runner.check('import sys;sys.exit(125)',{'tests':[{'input':'','output':'5'}]})
        assert outcome['score_valid'] is True
        assert outcome['success'] is False
        assert outcome['error']=='program_exit'


def test_evaluation_retries_the_same_outputs_collectively():
    class Dist:
        rank=0
        def __init__(self):self.count=0
        def gather_objects(self,error):
            self.count+=1
            return [error,'SandboxUnavailable: unavailable'] if self.count<3 else [None,None]
    d=Dist();calls=[]
    def verify():calls.append('identical outputs');return [1]
    with patch('spark_rl.remote_verifier.time.sleep'):
        assert collectively_verify(d,verify,attempts=3)==[1]
    assert calls==['identical outputs']*3
