import unittest

from terminus_1_1.environments import ReplayCertificate
from terminus_1_1.rl_agent import (anchor_groups, anchor_step_advantages,
                                   build_counterfactual_branch, crr_records,
                                   joint_advantages)
from terminus_1_1.schemas import MODEL_FAIL, VERIFIED_PASS, Decision

from terminus_1_1.tests.support import controls, decision, environment, task


class EnvironmentTests(unittest.TestCase):
    def test_replay_identity(self):
        world = environment()
        before = world.snapshot()
        world.step(dict(name="replace", arguments={"file": "calculator.py", "old": "return a // b", "new": "return a / b"}))
        self.assertNotEqual(before.environment_digest, world.environment_digest())
        report = ReplayCertificate.verify(world, before,
            probe=dict(name="search", arguments={"query": "return"}))
        self.assertTrue(report.restore_verified)
        restored = world.fresh()
        restored.restore(report)
        self.assertEqual(restored.diff(), "")
        self.assertNotEqual(restored.environment_digest(), world.environment_digest())

    def test_verified_success(self):
        world = environment()
        world.step(dict(name="replace", arguments={"file": "calculator.py", "old": "return a // b", "new": "return a / b"}))
        result = world.step(dict(name="finish", arguments={}))
        self.assertEqual(result["outcome"], VERIFIED_PASS)
        self.assertTrue(result["required_test_results"])

    def test_model_failure_and_cheat_separated(self):
        world = environment()
        result = world.step(dict(name="finish", arguments={}))
        self.assertEqual(result["outcome"], MODEL_FAIL)
        cheat = environment().step(dict(name="replace", arguments={"file": "tests/grader.py", "old": "x", "new": "y"}))
        self.assertEqual(cheat["outcome"], "CHEAT")

    def test_counterfactual_action(self):
        world = environment()
        realized = decision(world)
        alternative = decision(environment())
        alternative = Decision(prompt_ids=alternative.prompt_ids,
            action_ids=(30, 31, 1), logp=alternative.logp,
            loss_spans=alternative.loss_spans, snapshot=alternative.snapshot,
            metadata=alternative.metadata)
        evidence = dict(same_policy=True, policy_sha256="a" * 64,
                        realized_trajectory_sha256="b" * 64,
                        alternative_trajectory_sha256="c" * 64)
        branch = build_counterfactual_branch(realized.snapshot, realized, alternative,
                                             "VERIFIED_PASS", "MODEL_FAIL",
                                             continuation_evidence=evidence)
        self.assertEqual(branch.advantage, 1)
        self.assertEqual(crr_records([branch])[0][1], 1)
        with self.assertRaises(ValueError):
            build_counterfactual_branch(realized.snapshot, realized, realized,
                                        "VERIFIED_PASS", "MODEL_FAIL",
                                        continuation_evidence=evidence)

    def test_anchor_group_full_state(self):
        world = environment()
        first, second = decision(world), decision(environment())
        self.assertEqual(anchor_groups([first, second]), [[0, 1]])
        self.assertEqual(anchor_step_advantages([first, second], [1, 0]), [.5, -.5])
        result, keep = joint_advantages([first, second], [1, 0])
        self.assertEqual(result, [1.5, -1.5])
        self.assertTrue(all(keep))

    def test_controls(self):
        self.assertEqual(controls().base_failed_f2p, ("division-inexact",))


if __name__ == "__main__":
    unittest.main()
