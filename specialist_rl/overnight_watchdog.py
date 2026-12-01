"""Stop a stalled existing overnight process; never launch another GPU job."""
import argparse
import json
import os
from pathlib import Path
import signal
import time


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);a=p.parse_args()
    config=json.loads(Path(a.config).read_text())
    status=Path(config['status_file']);events=status.with_name('events.jsonl')
    receipt=status.with_name('overnight-watchdog.json')
    from specialist_rl.readiness import write_json_atomic
    write_json_atomic(receipt,{'status':'watching','stall_limit_seconds':1200,'started_at':time.time()})
    while time.time()<config['hard_deadline']:
        state=json.loads(status.read_text())
        if state['status']!='running':return
        pid=state['pid'];proc=Path(f'/proc/{pid}/cmdline')
        if not proc.exists():return
        if b'specialist_rl.overnight\x00' not in proc.read_bytes():
            raise RuntimeError('watchdog PID is no longer the expected overnight child')
        latest=max(events.stat().st_mtime,state['started_at'])
        if time.time()-latest>1200:
            write_json_atomic(receipt,{'status':'stalled','pid':pid,'detected_at':time.time(),'last_event_at':latest})
            os.killpg(pid,signal.SIGTERM)
            for _ in range(24):
                if not proc.exists():return
                time.sleep(5)
            if proc.exists() and b'specialist_rl.overnight\x00' in proc.read_bytes():
                os.killpg(pid,signal.SIGKILL)
            return
        time.sleep(10)


if __name__=='__main__':main()
