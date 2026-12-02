import unittest
import numpy as np
from agent_rl.packing import pack


class SchedulingForkTests(unittest.TestCase):
    def test_orphan_cleanup_keeps_committed_checkpoints_and_other_files(self):
        import tempfile
        from pathlib import Path
        from agent_rl.train import cleanup_orphans
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for name in ('ckpt-000010.pt','ckpt-000011.tmp','model-best.tmp','other.tmp'):(root/name).write_bytes(b'data')
            removed=cleanup_orphans(root,root/'shared.lock')
            self.assertEqual({r['file'] for r in removed},{'ckpt-000011.tmp','model-best.tmp'})
            self.assertTrue((root/'ckpt-000010.pt').exists());self.assertTrue((root/'other.tmp').exists())

    def test_scoped_fork_preserves_counters_and_rejects_deadline_or_data_changes(self):
        import tempfile,json,hashlib
        from pathlib import Path
        from agent_rl.prepare import canonical,sha
        from agent_rl.train import adopt_resume
        with tempfile.TemporaryDirectory() as tmp:
            parent={'data':'original','hard_deadline':123,'source_hashes':{'/src/agent_rl/train.py':'old','/src/model.py':'same'},'checkpoint_every':20}
            p=Path(tmp)/'parent.json';p.write_text(json.dumps(parent))
            old_hash=hashlib.sha256(canonical(parent).encode()).hexdigest()
            config=dict(parent,checkpoint_min_seconds=300,resume_parent_config=str(p),resume_parent_config_sha256=sha(p),
                        resume_parent_policy_hash=old_hash,resume_change='measured cadence')
            state={'step':10,'counts':{'examples':20},'policy_hash':old_hash}
            updated=adopt_resume(state,config,'new')
            self.assertEqual(updated['counts'],state['counts']);self.assertEqual(updated['step'],10)
            self.assertEqual(state['policy_hash'],old_hash);self.assertEqual(updated['policy_hash'],'new')
            for change in ({'hard_deadline':124},{'data':'other'},
                           {'source_hashes':{'/src/agent_rl/train.py':'new','/src/model.py':'changed'}}):
                with self.assertRaises(ValueError):adopt_resume(state,config|change,'new')


class AssistantMaskTests(unittest.TestCase):
    def test_tool_observations_are_context_but_receive_no_loss(self):
        # Tokens 7/8 are injected tool observations between two assistant spans.
        record={'ids':[0,3,4,5,7,8,6,1],'loss_spans':[[2,4],[6,8]]}
        row=pack([record],12)[0]
        self.assertEqual(row['targets'][row['mask']].tolist(),[4,5,6,1])
        self.assertTrue(np.all(row['targets'][~row['mask']]==-100))
        self.assertFalse(row['mask'][3]);self.assertFalse(row['mask'][4])

    def test_sampled_decisions_keep_their_own_prefix_and_logp(self):
        records=[{'ids':[0,3,4,1],'loss_spans':[[2,4]],'logp':[-.2,-.3],'advantage':.5},
                 {'ids':[0,9,8,7,6,1],'loss_spans':[[4,6]],'logp':[-.4,-.5],'advantage':-.5}]
        row=pack(records,12)[0]
        self.assertEqual(row['targets'][row['mask']].tolist(),[6,1,4,1])
        np.testing.assert_allclose(row['sampler_logp'][row['mask']],[-.4,-.5,-.2,-.3])
        self.assertEqual(row['positions'][5],0)
        self.assertNotEqual(row['segments'][0],row['segments'][5])

    def test_misaligned_sampler_or_overlapping_spans_fail(self):
        for record in ({'ids':[0,3,1],'loss_spans':[[1,3]],'logp':[-.2]},
                       {'ids':[0,3,1],'loss_spans':[[1,3],[2,3]]}):
            with self.assertRaises(ValueError):pack([record],8)


if __name__=='__main__':unittest.main()
