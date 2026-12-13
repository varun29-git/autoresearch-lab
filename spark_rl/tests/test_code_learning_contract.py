"""Reward/curriculum contract tests that do not execute generated code."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from spark_rl.code_learning import code_group_signal
from spark_rl.remote_verifier import InvalidCodeVerdict, validate_verdict, install_client, install_from_environment


def outcome(score, correct=False):
    return SimpleNamespace(score=score, correct=correct)


class CodeLearningContract(unittest.TestCase):
    def test_all_wrong_different_formatting_is_not_outcome_learning(self):
        result = code_group_signal([outcome(0), outcome(0)])
        self.assertEqual(result['learning_groups'], 0)
        self.assertEqual(result['all_wrong_groups'], 1)

    def test_correct_program_without_termination_needs_repair(self):
        result = code_group_signal([outcome(1), outcome(0)])
        self.assertEqual(result['semantic_passes'], 1)
        self.assertEqual(result['learning_groups'], 0)

    def test_mixed_closed_success_has_a_learning_signal(self):
        result = code_group_signal([outcome(1, True), outcome(0)])
        self.assertEqual(result['learning_groups'], 1)
        self.assertEqual(result['closed_correct'], 1)

    def test_all_successful_tasks_leave_the_rl_curriculum(self):
        result = code_group_signal([outcome(1, True), outcome(1, True)])
        self.assertEqual(result['learning_groups'], 0)
        self.assertEqual(result['all_correct_groups'], 1)

    def test_partial_test_credit_is_not_full_success(self):
        with self.assertRaises(ValueError):
            code_group_signal([outcome(.5), outcome(0)])

    def test_inconsistent_correct_outcome_is_rejected(self):
        with self.assertRaises(ValueError):
            code_group_signal([outcome(0, True), outcome(0)])

    def test_complete_verified_result(self):
        result = dict(score_valid=True, passed=5, total=5, attempted=5, success=True, error=None)
        self.assertEqual(validate_verdict(result, 5), (5, 5, ''))

    def test_valid_model_failure_remains_a_failure(self):
        result = dict(score_valid=True, passed=2, total=5, attempted=3, success=False, error='wrong_answer')
        self.assertEqual(validate_verdict(result, 5), (2, 5, 'wrong_answer'))

    def test_unavailable_and_forged_inconsistent_verdicts_raise(self):
        valid = dict(score_valid=True, passed=5, total=5, attempted=5, success=True, error=None)
        for change in [dict(score_valid=False), dict(passed=True), dict(total=4),
                       dict(attempted=4), dict(success=False), dict(error='execution_timeout')]:
            with self.subTest(change=change), self.assertRaises(InvalidCodeVerdict):
                validate_verdict({**valid, **change}, 5)

    def test_specialist_harness_routes_to_remote_without_local_execution(self):
        from spark_rl import harness
        calls = []
        class Client:
            def capabilities(self):
                return dict(code_check=True)
            def check_code(self, source, gold):
                calls.append((source, gold))
                return dict(score_valid=True, passed=1, total=1, attempted=1, success=True, error=None)
        gold = dict(tests=[dict(input='', output='5')])
        with patch.object(harness, '_REMOTE_CODE_RUNNER', None), patch.object(
            harness.tempfile, 'TemporaryDirectory', side_effect=AssertionError('local execution attempted')):
            install_client(Client())
            self.assertEqual(harness.run_code_with_feedback('```python\nprint(5)\n```', gold), (1, 1, ''))
        self.assertEqual(calls, [('print(5)\n', gold)])

    def test_unavailable_remote_outcome_never_falls_back_to_local_runner(self):
        from spark_rl import harness
        class Client:
            def capabilities(self):
                return dict(code_check=True)
            def check_code(self, source, gold):
                return dict(score_valid=False)
        with patch.object(harness, '_REMOTE_CODE_RUNNER', None), patch.object(
            harness.tempfile, 'TemporaryDirectory', side_effect=AssertionError('local execution attempted')):
            install_client(Client())
            with self.assertRaises(InvalidCodeVerdict):
                harness.run_code_with_feedback('```python\nprint(5)\n```', dict(tests=[dict(input='', output='5')]))

    def test_code_campaign_requires_explicit_connection_configuration(self):
        with patch.dict('os.environ', {}, clear=True), self.assertRaises(InvalidCodeVerdict):
            install_from_environment()


if __name__ == '__main__':
    unittest.main()
