"""Adversarial tests for repository trajectory acceptance and curriculum."""
import unittest

from terminus_1_1.environments import tools
from terminus_1_1.repository_data import (audit_patch_paths, cap_repository_diversity,
    certify_native_actions, execution_certificate, history_leaks, pilot_sizes,
    recovery_supervision, turn_aligned_prefix)
from terminus_1_1.tests.support import task


class RepositorySafetyTests(unittest.TestCase):
    def test_source_only_patch_and_new_test_shadowing(self):
        self.assertEqual(audit_patch_paths(["src/calculator.py"], ["src/calculator.py"]),
                         ["src/calculator.py"])
        with self.assertRaises(ValueError):
            audit_patch_paths(["tests/test_calculator.py"], ["tests/test_calculator.py"])
        with self.assertRaises(ValueError):
            audit_patch_paths(["src/new_test_helper.py"], ["src/new_test_helper.py"])
        with self.assertRaises(ValueError):
            audit_patch_paths(["src/new_file.py"], ["src/new_file.py"],
                              test_patch_files=["src/new_file.py"])
        with self.assertRaises(ValueError):
            audit_patch_paths(["../secret.py"], ["../secret.py"])

    def test_history_and_network_mining(self):
        actions = [dict(name="bash", arguments={"command": "git log --all --oneline"}),
                   dict(name="bash", arguments={"command": "git show fix-commit"}),
                   dict(name="bash", arguments={"command": "git reflog"}),
                   dict(name="shell", arguments={"command": "curl https://example.com/patch"}),
                   dict(name="read", arguments={"file": "src/a.py"})]
        reasons = history_leaks(actions)
        self.assertEqual(len(reasons), 4)
        self.assertEqual(history_leaks([actions[-1]]), [])
        reasons = history_leaks([dict(name="browser", arguments={"url": "https://fix"})])
        self.assertEqual(reasons[0]["reason"], "external_answer_retrieval")

    def test_complete_execution_controls(self):
        item = task()
        evidence = execution_certificate(task=item, changed_files=["calculator.py"],
            allowed_source_files=["calculator.py"], test_patch_files=[],
            clean_apply=True, required_tests_discovered=True,
            base_failed_f2p=["division-inexact"], base_passed_p2p=["division-exact"],
            gold_passed=["division-exact", "division-inexact"],
            noop_failed_f2p=["division-inexact"], candidate_f2p=["division-inexact"],
            candidate_p2p=["division-exact"])
        self.assertIn("evidence_sha256", evidence)
        with self.assertRaises(ValueError):
            execution_certificate(task=item, changed_files=["calculator.py"],
                allowed_source_files=["calculator.py"], test_patch_files=[],
                clean_apply=True, required_tests_discovered=True,
                base_failed_f2p=["division-inexact"], base_passed_p2p=["division-exact"],
                gold_passed=["division-exact"], noop_failed_f2p=["division-inexact"],
                candidate_f2p=["division-inexact"], candidate_p2p=["division-exact"])
        with self.assertRaises(ValueError):
            execution_certificate(task=item, changed_files=["calculator.py"],
                allowed_source_files=["calculator.py"], test_patch_files=[],
                clean_apply=True, required_tests_discovered=True,
                base_failed_f2p=["division-inexact"], base_passed_p2p=["division-exact"],
                gold_passed=["division-exact", "division-inexact"],
                noop_failed_f2p=[], candidate_f2p=["division-inexact"],
                candidate_p2p=["division-exact"])

    def test_production_grammar_and_required_arguments(self):
        call = '<tool_call>read<arg_key>file</arg_key><arg_value>calculator.py</arg_value></tool_call>'
        parsed = certify_native_actions([call], tools())
        self.assertEqual(parsed[0]["arguments"]["file"], "calculator.py")
        with self.assertRaises(ValueError):
            certify_native_actions(['<tool_call>read<arg_key>start</arg_key><arg_value>1</arg_value></tool_call>'], tools())
        with self.assertRaises(ValueError):
            certify_native_actions(['<tool_call>unknown<arg_key>x</arg_key><arg_value>y</arg_value></tool_call>'], tools())


class CurriculumTests(unittest.TestCase):
    def render(self, messages, indices=None):
        # Small fake renderer only for the retention/index contract. Real
        # admission injects the production Spark renderer.
        selected = set(range(len(messages))) if indices is None else set(indices)
        ids, spans = [0, 0], []
        for index, message in enumerate(messages):
            length = message.get("length", 2)
            if message["role"] == "assistant" and index in selected:
                spans.append([len(ids), len(ids) + length])
            ids.extend([index + 1] * length)
        return dict(ids=ids + [1], loss_spans=spans)

    def test_complete_turn_prefix_retention(self):
        messages = [dict(role="user", length=5), dict(role="assistant", length=5),
                    dict(role="tool", length=2), dict(role="assistant", length=10)]
        row = turn_aligned_prefix(messages, self.render, min_message_retention=.5,
                                  min_token_retention=.1)
        self.assertTrue(row["complete"])
        self.assertEqual(row["message_retention"], 1.)
        self.assertEqual(row["token_retention"], 1.)

    def test_prefix_does_not_cut_inside_assistant_turn(self):
        messages = [dict(role="user", length=1),
                    dict(role="assistant", length=32760),
                    dict(role="assistant", length=100)]
        with self.assertRaises(ValueError):
            turn_aligned_prefix(messages, self.render)
        messages[1]["length"] = 10000
        messages[2]["length"] = 30000
        row = turn_aligned_prefix(messages, self.render, min_message_retention=.5,
                                  min_token_retention=.1)
        self.assertFalse(row["complete"])
        self.assertEqual(row["retained_messages"], 2)

    def test_retention_rejects_very_short_prefix(self):
        messages = [dict(role="user", length=1), dict(role="assistant", length=1000),
                    dict(role="assistant", length=40000)]
        with self.assertRaises(ValueError):
            turn_aligned_prefix(messages, self.render, min_message_retention=.5,
                                min_token_retention=.88)

    def test_recovery_only_new_assistant_turns(self):
        messages = [dict(role="assistant", length=2), dict(role="tool", length=1),
                    dict(role="assistant", length=3), dict(role="assistant", length=4)]
        evidence = dict(state_restored=True, guidance_removed=True, verified=True)
        row = recovery_supervision(messages, 2, source="open_artifact", evidence=evidence,
                                   render=self.render)
        self.assertEqual(row["supervised_message_indices"], [2, 3])
        with self.assertRaises(ValueError):
            recovery_supervision(messages, 2, source="new_external_teacher",
                                 evidence=evidence, render=self.render)
        with self.assertRaises(ValueError):
            recovery_supervision(messages, 2, source="parent",
                                 evidence=dict(evidence, state_restored=False), render=self.render)

    def test_diversity_and_pilot_ladder(self):
        records = [dict(repository="a", task_id=str(i), trajectory_sha256=f"{i:064d}")
                   for i in range(5)]
        records += [dict(repository="b", task_id=str(i), trajectory_sha256=f"{i+5:064d}")
                    for i in range(2)]
        capped = cap_repository_diversity(records)
        self.assertEqual(len([row for row in capped if row["repository"] == "a"]), 3)
        self.assertEqual(len(capped), 5)
        self.assertEqual(pilot_sizes(2500), [500, 1000, 2000])


if __name__ == "__main__":
    unittest.main()
