import unittest
import numpy as np
from agent_rl.packing import pack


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
