import copy
import unittest
from agent_rl.response_limits import response_caps,completion_cap,reset_monitor_for_caps


class ResponseLimits(unittest.TestCase):
    def test_requested_modes_and_context_clipping(self):
        caps=response_caps(8192,16384)
        for mode,limit in [('off',8192),('low',16384),('high',16384)]:
            self.assertEqual(completion_cap(mode,100,32768,caps,256),limit)
            self.assertEqual(completion_cap(mode,30000,32768,caps,256),2769)
        self.assertEqual(completion_cap('off',100,32768,None,256),256)
        self.assertIsNone(response_caps())
        for values in [(8192,None),(None,16384),(0,16384),(8192,-1)]:
            with self.assertRaises(ValueError):response_caps(*values)

    def test_budget_change_resets_quality_baseline_preserves_training_state(self):
        state=dict(step=400,cursor={'code/low':256},lr_scale=.25,seconds=20000,
            target_budget={'code':20},baseline={'old':True},best={'step':280},
            best_report={'old':True},strikes=1,restores=2,retention_anchor={'ce':.65})
        old=copy.deepcopy(state)
        self.assertTrue(reset_monitor_for_caps(state,None,response_caps(8192,16384)))
        for key in ('step','cursor','lr_scale','seconds','target_budget','retention_anchor'):
            self.assertEqual(state[key],old[key])
        self.assertIsNone(state['baseline']);self.assertIsNone(state['best'])
        self.assertEqual(state['restores'],0);self.assertNotIn('best_report',state)
        self.assertEqual(state['monitor_protocol_change']['previous_best'],{'step':280})
        self.assertFalse(reset_monitor_for_caps(state,response_caps(8192,16384),response_caps(8192,16384)))


if __name__=='__main__':unittest.main()
