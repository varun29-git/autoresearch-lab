"""Synthetic joint-group, CRR, source-adapter, and retention tests."""
import json
from pathlib import Path
import tempfile
import unittest

from terminus_1_1.evaluation import MEASURED, support_from_outcomes
from terminus_1_1.pipeline import (OutcomeBudget, group_outcome,
                                   group_policy_records, merge_crr_records)
from terminus_1_1.rl_agent import build_counterfactual_branch
from terminus_1_1.schemas import Decision, Trajectory
from terminus_1_1.sources import math_task, solver_task_view, write_external_jsonl
from terminus_1_1.tests.support import decision, environment, task


def trajectory(outcome="MODEL_FAIL"):
    return Trajectory(task=task(), decisions=(decision(environment()),), outcome=outcome)


def alternative_like(realized):
    return Decision(prompt_ids=realized.prompt_ids, action_ids=(30, 31, 1),
        logp=realized.logp, loss_spans=realized.loss_spans,
        snapshot=realized.snapshot, metadata=realized.metadata)


def branch_for(realized, realized_outcome="MODEL_FAIL", alternative_outcome="VERIFIED_PASS"):
    evidence = dict(same_policy=True, policy_sha256="a" * 64,
                    realized_trajectory_sha256="b" * 64,
                    alternative_trajectory_sha256="c" * 64)
    return build_counterfactual_branch(realized.snapshot, realized, alternative_like(realized),
        realized_outcome, alternative_outcome, continuation_evidence=evidence)


class PipelineTests(unittest.TestCase):
    def test_mixed_group_centered_without_std(self):
        rows, report = group_policy_records([trajectory(), trajectory("VERIFIED_PASS")])
        self.assertEqual(report["records"], 2)
        self.assertEqual([row["advantage"] for row in rows], [-1., 1.])
        self.assertFalse(report["zero_variance"])

    def test_flat_and_invalid_groups_have_no_gradient(self):
        rows, report = group_policy_records([trajectory(), trajectory()])
        self.assertEqual(rows, [])
        self.assertTrue(report["zero_variance"])
        rows, report = group_policy_records([trajectory(), trajectory("INVALID_ENV")])
        self.assertEqual(rows, [])
        self.assertTrue(report["invalid"])
        self.assertEqual(report["reason"], "invalid_measurement")

    def test_crr_replaces_not_duplicates_decision(self):
        first, second = trajectory(), trajectory("VERIFIED_PASS")
        branch = branch_for(first.decisions[0])
        rows, report = merge_crr_records([first, second], [branch])
        self.assertEqual(len(rows), 2)
        self.assertEqual(report["crr_decisions"], 1)
        self.assertEqual(report["ordinary_records"], 1)
        credit = [row for row in rows if row.get("credit") == "CRR_REALIZED_MINUS_COUNTERFACTUAL"]
        self.assertEqual(len(credit), 1)
        self.assertEqual(credit[0]["advantage"], -1.)

    def test_invalid_counterfactual_rejected(self):
        realized = decision(environment())
        with self.assertRaises(ValueError):
            branch_for(realized, alternative_outcome="INVALID_VERIFIER")

    def test_support_requires_paired_family_validity(self):
        row = dict(domain="math", lang="en", mode="high", family="a", outcome="MODEL_FAIL")
        candidate = dict(row, outcome="VERIFIED_PASS")
        report = support_from_outcomes([row], [candidate])
        self.assertEqual(report["gained"], [("math", "en", "high", "a")])
        invalid = support_from_outcomes([dict(row, outcome="INVALID_ENV")], [candidate])
        self.assertEqual(invalid["status"], "MISSING_EVIDENCE")

    def test_cost_ledger(self):
        total = OutcomeBudget(sampled_tokens=5) + OutcomeBudget(counterfactual_tokens=3,
                                                               wall_seconds=1.5)
        self.assertEqual(total.as_dict()["counterfactual_tokens"], 3)
        with self.assertRaises(ValueError):
            OutcomeBudget(wall_seconds=-1).validate()


class SourceTests(unittest.TestCase):
    def test_math_answer_is_privileged_not_solver_input(self):
        item = math_task(dict(question="2+2?", final_answer="4"),
                         source_name="deepmath", revision="abcdef123456")
        self.assertEqual(item.metadata["authoritative_answer"], "4")
        self.assertNotIn("authoritative_answer", solver_task_view(item))
        self.assertNotIn("answer", solver_task_view(item))

    def test_external_output_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rows.jsonl"
            write_external_jsonl(path, [{"id": "x"}])
            self.assertEqual(json.loads(path.read_text()), {"id": "x"})
        with self.assertRaises(ValueError):
            write_external_jsonl(Path(__file__).parents[2] / "should-not-exist.jsonl", [])


if __name__ == "__main__":
    unittest.main()
