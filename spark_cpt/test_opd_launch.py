import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class Supervisor(unittest.TestCase):
    def test_worker_failure_is_retained_and_cannot_dump_gpu_memory_to_disk(self):
        with tempfile.TemporaryDirectory() as tmp:
            script='import resource,sys; print(resource.getrlimit(resource.RLIMIT_CORE)); print("worker failure",flush=True); sys.exit(7)'
            result=subprocess.run([sys.executable,'-m','spark_cpt.opd_launch','--output',tmp,
                '--',sys.executable,'-c',script],capture_output=True,text=True,timeout=8)
            self.assertEqual(result.returncode,7)
            log=(Path(tmp)/'worker.log').read_text()
            self.assertIn('(0, 0)',log)
            self.assertIn('worker failure',log)

    def test_stall_returns_retryable_failure_and_keeps_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint=Path(tmp)/'ckpt-00000001.pt';checkpoint.write_bytes(b'preserved')
            result=subprocess.run([sys.executable,'-m','spark_cpt.opd_launch',
                '--output',tmp,'--stall-seconds','.2','--kill-grace-seconds','1','--',
                sys.executable,'-c','import time; time.sleep(30)'],capture_output=True,text=True,timeout=8)
            self.assertEqual(result.returncode,124,result.stderr)
            self.assertIn('supervisor_stall_recovery',result.stdout)
            self.assertEqual(checkpoint.read_bytes(),b'preserved')
            self.assertFalse((Path(tmp)/'STOP').exists())

    def test_regular_heartbeats_complete_without_forced_recovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            script='import pathlib,time,sys\np=pathlib.Path(sys.argv[1])/"events.jsonl"\nfor i in range(25):\n p.write_text(str(i));time.sleep(.1)'
            result=subprocess.run([sys.executable,'-m','spark_cpt.opd_launch',
                '--output',tmp,'--stall-seconds','1.5','--',sys.executable,'-c',script,tmp],
                capture_output=True,text=True,timeout=8)
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertNotIn('supervisor_stall_recovery',result.stdout)


if __name__=='__main__':unittest.main()
