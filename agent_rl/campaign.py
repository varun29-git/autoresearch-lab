"""Bounded phase controller; Kubernetes supplies one retry if its pod is evicted."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);a=p.parse_args()
    config=json.loads(Path(a.config).read_text())
    from specialist_rl.recovery_entry import constrain_crash_artifacts
    from specialist_rl.readiness import write_json_atomic
    constrain_crash_artifacts()
    out=Path(config['output']);out.mkdir(parents=True,exist_ok=True)
    status=out/'campaign-status.json';events=out/'events.jsonl'
    if not 0<config['hard_deadline']-time.time()<=12*3600+180:
        raise ValueError('campaign must remain inside its original twelve-hour window')
    child=None;stopping=[]
    signal.signal(signal.SIGTERM,lambda *_:stopping.append(True))
    def phase(name,steps=None):
        nonlocal child
        command=[sys.executable,'-m','agent_rl.train','--config',a.config,'--phase',name]
        if steps is not None:command+=['--steps',str(steps)]
        child=subprocess.Popen(command,start_new_session=True)
        started=time.time();terminated=False
        write_json_atomic(status,dict(status='running',phase=name,pid=child.pid,started=started,
                                      hard_deadline=config['hard_deadline']))
        while child.poll() is None:
            now=time.time();last=max(started,events.stat().st_mtime if events.exists() else started)
            if now>=config['hard_deadline']:
                os.killpg(child.pid,signal.SIGKILL);break
            if stopping or now-last>1200 or now>=config['hard_deadline']-120:
                if not terminated:
                    os.killpg(child.pid,signal.SIGTERM);terminated=now
                elif now-terminated>120:
                    os.killpg(child.pid,signal.SIGKILL);break
            time.sleep(5)
        code=child.wait()
        if code!=0:raise RuntimeError(f'{name} phase exited with status {code}')
        if stopping:raise RuntimeError('campaign stopped by operator')
    try:
        acceptance=out/'acceptance.json'
        if not acceptance.exists() or not json.loads(acceptance.read_text()).get('passed'):
            if not acceptance.exists():phase('acceptance',2)
            # A separate process must restore optimizer and parameters, not
            # merely deserialize the file in the writer's process.
            phase('acceptance',3)
        if not (out/'sft-complete.json').exists() and time.time()<config['sft_deadline']:
            phase('sft')
        completion=json.loads((out/'sft-complete.json').read_text())
        report=completion['best']['report']
        gate=(report['n']>=96 and report['success']>=.5 and report['critical_episodes']==0
              and all(r['success']>=.25 for r in report['languages'].values()))
        write_json_atomic(out/'rl-admission.json',dict(admitted=gate,report=report,
                         requirement='96 complete heldout episodes; >=50% success; zero observed critical episodes; >=25% each language'))
        if not gate:
            write_json_atomic(status,dict(status='sft_finished_rl_not_admitted',reason='complete-task qualification gate not met',
                                           counts=completion['counts'],finished=time.time()))
            return 0
        if not (out/'rl-complete.json').exists() and time.time()<config['rl_deadline']:
            phase('rl')
        if not (out/'final-complete.json').exists() and time.time()<config['hard_deadline']-900:
            phase('final')
            write_json_atomic(out/'final-complete.json',dict(finished=time.time()))
        write_json_atomic(status,dict(status='complete',finished=time.time(),hard_deadline=config['hard_deadline']))
        return 0
    except Exception as error:
        write_json_atomic(status,dict(status='failed',error=str(error),finished=time.time(),hard_deadline=config['hard_deadline']))
        raise
    finally:
        if child is not None and child.poll() is None:
            os.killpg(child.pid,signal.SIGTERM)


if __name__=='__main__':raise SystemExit(main())
