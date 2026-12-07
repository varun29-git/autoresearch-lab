import unittest

from terminus_1_1.admission import (admit_task, admit_trajectory,
                                    receipt_for_tasks, task_from_metadata,
                                    text_fingerprint, verify_receipt)
from terminus_1_1.curation import patch_locations, repeated_actions, supervise_action
from terminus_1_1.schemas import Decision, Trajectory

from terminus_1_1.tests.support import controls, decision, environment, task


class AdmissionTests(unittest.TestCase):
    def test_task_metadata_does_not_render_gold_into_prompt(self):
        raw = dict(instance_id="owner/repo-1", repo="owner/repo", commit_hash="abc",
                   image_name="img", problem_statement="Use exact division",
                   patch="--- a/calculator.py\n+++ b/calculator.py\n@@\n-return a // b\n+return a / b",
                   FAIL_TO_PASS=["division-inexact"], PASS_TO_PASS=["division-exact"],
                   expected_output_json="division-inexact")
        item = task_from_metadata(raw, domain="repo", source="test", revision="v1", license="test")
        self.assertNotIn("return a / b", item.metadata["issue"])
        self.assertIn("reference_patch", item.metadata)
        self.assertEqual(item.family, "owner/repo")

    def test_receipt_binding_and_family_exclusion(self):
        item = task()
        receipt = receipt_for_tasks([item], evaluator_revision="v1", scaffold_revision="s1")
        self.assertTrue(verify_receipt(receipt, [item], evaluator_revision="v1", scaffold_revision="s1"))
        item = task(metadata=dict(task().metadata, controls=controls(),
                                  tests_digest="tests-v1", resource_policy="cpu-only",
                                  replay_certificate="replay-v1"))
        self.assertIs(admit_task(item, forbidden_families=(), forbidden_texts=()), item)
        with self.assertRaises(ValueError):
            admit_task(item, forbidden_families={"example"}, forbidden_texts=())
        with self.assertRaises(ValueError):
            admit_task(item, forbidden_families=(),
                       forbidden_texts={"Use exact division instead of floor division."})

    def test_trajectory_admission_rejects_invalid(self):
        trajectory = Trajectory(task=task(), decisions=(decision(environment()),), outcome="INVALID_ENV")
        with self.assertRaises(ValueError):
            admit_trajectory(trajectory)


class CurationTests(unittest.TestCase):
    def test_reference_patch_symbols(self):
        locations = patch_locations("--- a/calculator.py\n+++ b/calculator.py\n@@\n+def divide(a,b):\n")
        self.assertEqual(locations[0]["file"], "calculator.py")
        self.assertIn("divide", locations[0]["symbols"])

    def test_error_masking_preserves_reproduction(self):
        milestones = [dict(kind="read", file="calculator.py"), dict(kind="edit", file="calculator.py"), dict(kind="test")]
        self.assertTrue(supervise_action(dict(name="run_tests", arguments={}),
                                         {"all_passed": False}, milestones,
                                         final_success=False)[0])
        self.assertFalse(supervise_action(dict(name="finish", arguments={}), {}, milestones,
                                          final_success=False)[0])
        self.assertTrue(supervise_action(dict(name="replace", arguments={"file": "calculator.py"}),
                                         {"ok": True}, milestones, final_success=True)[0])
        self.assertFalse(supervise_action(dict(name="replace", arguments={"file": "calculator.py"}),
                                         {"ok": False}, milestones, final_success=True)[0])

    def test_repetition(self):
        actions = [dict(name="search", arguments={"query": "x"}),
                   dict(name="search", arguments={"query": "x"})]
        self.assertEqual(repeated_actions(actions), [1])


if __name__ == "__main__":
    unittest.main()
