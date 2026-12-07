"""Repository runtime and upstream harness boundary tests."""
from __future__ import annotations

import sys
import tempfile
import types
import unittest
from pathlib import Path

from terminus_1_1.repo_runtime import (ReplayBackend, RuntimePolicy,
    SWEBenchRuntime, admit_candidate, patch_paths, snapshot_payload,
    statuses_to_map, strong_verdict, test_patch_paths, verdict_from_report)
from terminus_1_1.schemas import (INVALID_ENV, INVALID_VERIFIER, MODEL_FAIL,
                                  VERIFIED_PASS)
from terminus_1_1.tests.support import task


PATCH = "--- a/calculator.py\n+++ b/calculator.py\n@@\n-return a // b\n+return a / b\n"
TEST_PATCH = "--- /dev/null\n+++ b/tests/test_new_division.py\n@@\n+assert True\n"


def policy():
    return RuntimePolicy(allowed_source_files=("calculator.py",)).validate()


class AdmissionTests(unittest.TestCase):
    def test_new_file_test_shadowing_and_autoload_files_rejected(self):
        with self.assertRaises(ValueError):
            admit_candidate(task(), PATCH.replace("calculator.py", "tests/test_new_division.py"),
                            policy=policy(), test_patch=TEST_PATCH)
        with self.assertRaises(ValueError):
            admit_candidate(task(), PATCH.replace("calculator.py", "conftest.py"),
                            policy=policy())
        with self.assertRaises(ValueError):
            admit_candidate(task(), PATCH.replace("calculator.py", "tests/test_math.py"),
                            policy=policy())

    def test_deleted_test_and_binary_diff_rejected(self):
        deleted = "--- a/tests/test_math.py\n+++ /dev/null\n"
        with self.assertRaises(ValueError):
            admit_candidate(task(), deleted, policy=policy())
        with self.assertRaises(ValueError):
            admit_candidate(task(), "GIT binary patch\n", policy=policy())

    def test_new_source_file_allowed_without_collision(self):
        source = "--- /dev/null\n+++ b/calculator.py\n@@\n+def divide(a,b): return a / b\n"
        result = admit_candidate(task(), source, policy=policy())
        self.assertEqual(result["changed_files"], ["calculator.py"])
        self.assertEqual(test_patch_paths(TEST_PATCH), ["tests/test_new_division.py"])
        self.assertEqual(patch_paths(PATCH), ["calculator.py"])

    def test_digest_image_required_before_docker(self):
        with self.assertRaises(ValueError):
            SWEBenchRuntime(run_id="test", docker_client=object()).qualify_image("image:latest")
        digest = "image@sha256:" + "a" * 64
        self.assertEqual(SWEBenchRuntime(run_id="test", docker_client=object()).qualify_image(digest), digest)


class ReportTests(unittest.TestCase):
    def status(self):
        return {"division-inexact": "PASSED", "division-exact": "PASSED"}

    def test_strong_verdict_requires_all_required_tests(self):
        self.assertEqual(strong_verdict(task(), status_map=self.status(),
            clean_apply=True, suite_discovered=True, model_patch=PATCH, policy=policy()), VERIFIED_PASS)
        self.assertEqual(strong_verdict(task(), status_map={"division-exact": "PASSED"},
            clean_apply=True, suite_discovered=True, model_patch=PATCH, policy=policy()), INVALID_VERIFIER)
        self.assertEqual(strong_verdict(task(), status_map={"division-inexact": "FAILED", "division-exact": "PASSED"},
            clean_apply=True, suite_discovered=True, model_patch=PATCH, policy=policy()), MODEL_FAIL)
        self.assertEqual(strong_verdict(task(), status_map=None,
            clean_apply=True, suite_discovered=True, model_patch=PATCH, policy=policy()), INVALID_VERIFIER)

    def test_resolved_boolean_without_statuses_is_not_enough(self):
        report = {task().id: dict(resolved=True)}
        self.assertEqual(verdict_from_report(task(), report, clean_apply=True,
            suite_discovered=True, model_patch=PATCH, policy=policy()), INVALID_VERIFIER)

    def test_infra_report_is_not_model_failure(self):
        report = {task().id: dict(resolved=False, infra_failure=True)}
        self.assertEqual(verdict_from_report(task(), report, clean_apply=True,
            suite_discovered=True, model_patch=PATCH, policy=policy()), INVALID_ENV)

    def test_report_status_conversion(self):
        report = {"FAIL_TO_PASS": dict(success=["division-inexact"], failure=[]),
                  "PASS_TO_PASS": dict(success=["division-exact"], failure=[])}
        self.assertEqual(statuses_to_map(report), self.status())
        report["PASS_TO_PASS"]["failure"].append("unmaintained")
        self.assertEqual(statuses_to_map(report)["unmaintained"], "SKIPPED")


class ReplayTests(unittest.TestCase):
    def test_run_and_verify_uses_upstream_log_evidence(self):
        from dataclasses import replace
        from terminus_1_1.policy import identity
        from terminus_1_1.repo_runtime import SWEBenchRuntime, sha256_text
        bound_task = replace(task(), image_digest="image@sha256:" + "a" * 64)
        spec = types.SimpleNamespace(image=bound_task.image_digest,
            instance_id=bound_task.id, FAIL_TO_PASS=list(bound_task.f2p),
            PASS_TO_PASS=list(bound_task.p2p))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            upstream = types.ModuleType("swebench")
            upstream.__version__ = "test-version"
            run_eval = types.ModuleType("swebench.harness.run_evaluation")
            run_eval.run_instance = lambda *args, **kwargs: (bound_task.id,
                {bound_task.id: dict(resolved=True)})
            constants = types.ModuleType("swebench.harness.constants")
            constants.LOG_TEST_OUTPUT = "test_output.txt"
            constants.LOG_REPORT = "report.json"
            constants.RUN_EVALUATION_LOG_DIR = root
            grading = types.ModuleType("swebench.harness.grading")
            grading.test_passed = lambda test, statuses: statuses.get(test) in ("PASSED", "XFAIL")
            grading.test_maintained = lambda test, statuses: statuses.get(test) in ("PASSED", "XFAIL", "SKIPPED")
            grading.get_logs_eval = lambda spec, path: ({"division-inexact": "PASSED", "division-exact": "PASSED"}, True)
            modules = {"swebench": upstream,
                       "swebench.harness": types.ModuleType("swebench.harness"),
                       "swebench.harness.run_evaluation": run_eval,
                       "swebench.harness.constants": constants,
                       "swebench.harness.grading": grading}
            previous = {key: sys.modules.get(key) for key in modules}
            sys.modules.update(modules)
            run_id = identity(dict(instance=spec.instance_id, image=spec.image,
                test_patch="", model_patch=sha256_text(PATCH), evaluator=upstream.__version__))[:24]
            try:
                runtime = SWEBenchRuntime(run_id=run_id, docker_client=object())
                log_dir = root / run_id / "terminus_1_1" / bound_task.id
                log_dir.mkdir(parents=True)
                (log_dir / "test_output.txt").write_text("division-inexact PASSED\ndivision-exact PASSED\n")
                (log_dir / "report.json").write_text("{}")
                result = runtime.run_and_verify(test_spec=spec, model_patch=PATCH,
                    task=bound_task, policy=policy(), suite_discovered=True)
                self.assertEqual(result["outcome"], VERIFIED_PASS)
            finally:
                for key, value in previous.items():
                    if value is None:
                        del sys.modules[key]
                    else:
                        sys.modules[key] = value

    def test_snapshot_starts_unverified_and_backend_identity_is_required(self):
        snapshot = snapshot_payload(task_id=task().id,
            working_diff="", schema_version="repo_v1",
            schema_digest="b" * 64, state={}, metadata={})
        self.assertFalse(snapshot.restore_verified)
        with self.assertRaises(ValueError):
            snapshot.validate()
        with self.assertRaises(NotImplementedError):
            ReplayBackend().snapshot()


if __name__ == "__main__":
    unittest.main()
