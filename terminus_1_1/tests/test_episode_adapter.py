"""Native raw-episode admission and exact-prefix conversion tests."""
import unittest

from terminus_1_1.admission import admit_trajectory
from terminus_1_1.episode_adapter import convert_episode
from terminus_1_1.tests.support import environment, task


def raw_episode(world, outcome="MODEL_FAIL"):
    prompt = [10, 11]
    snapshot = world.snapshot()
    return dict(outcome=outcome,
        decisions=[dict(ids=prompt + [20, 21, 1],
                        loss_spans=[[len(prompt), len(prompt) + 3]],
                        logp=[-.2, -.3, -.1])],
        pre_action_snapshots=[snapshot],
        decision_certificates=[dict(eos_finished=True, structured_action_valid=True)])


class EpisodeAdapterTests(unittest.TestCase):
    def test_exact_prompt_and_certified_pre_action(self):
        world = environment()
        trajectory = convert_episode(task(), raw_episode(world), world)
        item = trajectory.decisions[0]
        self.assertEqual(item.prompt_ids, (10, 11))
        self.assertEqual(item.action_ids, (20, 21, 1))
        self.assertEqual(item.logp, (-.2, -.3, -.1))
        self.assertTrue(item.snapshot.restore_verified)
        self.assertTrue(admit_trajectory(trajectory, for_rl=True))

    def test_incomplete_decision_is_not_rl_target(self):
        world = environment()
        raw = raw_episode(world)
        raw["decision_certificates"][0]["eos_finished"] = False
        trajectory = convert_episode(task(), raw, world)
        self.assertEqual(trajectory.decisions, ())
        self.assertEqual(trajectory.metadata["excluded_decisions"], 1)
        self.assertEqual(trajectory.outcome, "MODEL_FAIL")
        with self.assertRaises(ValueError):
            admit_trajectory(trajectory, for_rl=True)

    def test_malformed_action_is_not_rl_target(self):
        world = environment()
        raw = raw_episode(world)
        raw["decision_certificates"][0]["structured_action_valid"] = False
        trajectory = convert_episode(task(), raw, world)
        self.assertEqual(trajectory.decisions, ())
        self.assertEqual(trajectory.outcome, "MODEL_FAIL")

    def test_invalid_measurement_is_representable_not_trainable(self):
        world = environment()
        raw = raw_episode(world, outcome="INVALID_ENV")
        trajectory = convert_episode(task(), raw, world)
        self.assertEqual(trajectory.outcome, "INVALID_ENV")
        with self.assertRaises(ValueError):
            admit_trajectory(trajectory, for_rl=True)

    def test_missing_snapshot_evidence_rejected(self):
        world = environment()
        raw = raw_episode(world)
        del raw["pre_action_snapshots"]
        with self.assertRaises(ValueError):
            convert_episode(task(), raw, world)


if __name__ == "__main__":
    unittest.main()
