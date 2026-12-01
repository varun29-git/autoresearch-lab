"""Bound one existing specialist process to its approved overnight deadline."""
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
    from specialist_rl.readiness import write_json_atomic
    deadline=config['hard_deadline']
    if not 0<deadline-time.time()<=12*3600:
        raise ValueError('hard deadline must be in the next 12 hours')
    output=Path(config['status_file']);output.parent.mkdir(parents=True,exist_ok=True)
    process=subprocess.Popen([sys.executable,'-m','specialist_rl.overnight','--config',a.config],start_new_session=True)
    write_json_atomic(output,{'status':'running','pid':process.pid,'started_at':time.time(),
                             'training_deadline':config['training_deadline'],'hard_deadline':deadline})
    reason='process exited';terminated=False
    try:
        while process.poll() is None:
            now=time.time()
            if now>=deadline:
                os.killpg(process.pid,signal.SIGKILL);reason='12-hour hard limit';break
            if now>=deadline-120 and not terminated:
                os.killpg(process.pid,signal.SIGTERM);terminated=True
            time.sleep(min(5,max(.1,deadline-now)))
        code=process.wait()
        write_json_atomic(output,{'status':'finished' if code==0 else 'stopped_with_error',
                                 'pid':process.pid,'exit_code':code,'reason':reason,
                                 'finished_at':time.time(),'hard_deadline':deadline})
        return code
    finally:
        if process.poll() is None:
            os.killpg(process.pid,signal.SIGTERM)


if __name__=='__main__':raise SystemExit(main())
