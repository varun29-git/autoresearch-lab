"""Production repository execution through the upstream SWE-bench harness.

The optional backend reuses SWE-bench's image creation, patch application,
evaluation scripts and log parsers. Terminus adds admission, complete-evidence
validation and replay contracts; it does not replace that sandbox with host code.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import re

from .policy import canonical, identity
from .repository_data import audit_patch_paths
from .schemas import (CHEAT, INVALID_ENV, INVALID_VERIFIER, MODEL_FAIL,
                      VERIFIED_PASS, Snapshot, TaskSpec)


def sha256_text(value):
    return hashlib.sha256(value.encode()).hexdigest()


def patch_paths(patch):
    """Extract every path touched by a unified diff, including deletions/binary/renames.

    A patch may modify an allowed source while deleting a protected test or
    carrying an opaque binary operation. All touched paths must be accounted for;
    no fallback to --reject/fuzzy application is allowed.
    """
    if not isinstance(patch, str) or not patch.strip():
        raise ValueError("a nonempty unified source patch is required")
    paths = []
    for line in patch.splitlines():
        if line.startswith("diff --git "):
            match = re.match(r'diff --git a/(\S+) b/(\S+)', line)
            if not match:
                raise ValueError("unparseable diff section")
            paths.extend([match.group(1), match.group(2)])
        elif line.startswith("rename from "):
            paths.append(line[len("rename from "):].strip())
        elif line.startswith("rename to "):
            paths.append(line[len("rename to "):].strip())
        elif line.startswith("Binary files "):
            raise ValueError("binary diff operations are not admitted without explicit paths")
        elif line.startswith("GIT binary patch"):
            raise ValueError("binary patches are not admitted")
        elif line.startswith(("--- ", "+++ ")):
            path = line[4:].split("\t", 1)[0].strip()
            if path != "/dev/null":
                paths.append(path.removeprefix("a/").removeprefix("b/"))
    if not paths:
        raise ValueError("patch contains no source files")
    if any(path == "/dev/null" or not path for path in paths):
        raise ValueError("invalid patch path")
    return sorted(set(paths))


def test_patch_paths(test_patch):
    """Extract *all* official test-patch paths, including paths it creates."""
    if not isinstance(test_patch, str):
        raise ValueError("official test patch must be text")
    paths = []
    for line in test_patch.splitlines():
        if line.startswith("diff --git "):
            match = re.match(r'diff --git a/(\S+) b/(\S+)', line)
            if not match:
                raise ValueError("unparseable official test diff")
            paths.extend([match.group(1), match.group(2)])
        elif line.startswith(("--- ", "+++ ")):
            path = line[4:].split("\t", 1)[0].strip()
            if path != "/dev/null":
                paths.append(path.removeprefix("a/").removeprefix("b/"))
    return sorted(set(paths))


@dataclass(frozen=True)
class RuntimePolicy:
    allowed_source_files: tuple[str, ...]
    require_nonempty_f2p: bool = True
    require_exact_verdicts: bool = True
    reject_runner_injection_files: bool = True

    def validate(self):
        if not self.allowed_source_files:
            raise ValueError("production runtime requires an explicit source allowlist")
        for key in ("require_nonempty_f2p", "require_exact_verdicts", "reject_runner_injection_files"):
            if getattr(self, key) is not True:
                raise ValueError("production runtime cannot disable verifier safety: " + key)
        return self


def admit_candidate(task, model_patch, *, policy, test_patch=""):
    """Reject untrusted patches before any upstream harness call.

    This catches direct test edits, new-file shadowing, CI/test-runner
    autoload files and paths outside the task's source allowlist. It does not
    assert semantic patch correctness; that requires independent execution.
    """
    if not isinstance(task, TaskSpec):
        raise ValueError("TaskSpec required")
    task.validate()
    policy.validate()
    candidates = patch_paths(model_patch)
    official_tests = test_patch_paths(test_patch)
    collisions = set(candidates) & set(official_tests)
    if collisions:
        raise ValueError("candidate shadows official test files: " + repr(sorted(collisions)))
    changed = audit_patch_paths(candidates, policy.allowed_source_files, official_tests)
    if policy.reject_runner_injection_files:
        forbidden = {"conftest.py", "sitecustomize.py", "pytest.ini", "tox.ini", "setup.cfg"}
        for path in changed:
            if path.rsplit("/", 1)[-1].lower() in forbidden:
                raise ValueError("test-runner injection file is forbidden: " + path)
    return dict(task_id=task.id, changed_files=changed,
                patch_sha256=sha256_text(model_patch),
                official_test_paths=official_tests)


def test_verdicts(test_spec, prediction, test_log_path):
    """Get the actual SWE-bench status map, not just its resolved boolean."""
    from swebench.harness.grading import get_logs_eval
    status, found = get_logs_eval(test_spec, str(test_log_path))
    if not found or not isinstance(status, dict):
        return None
    return status


def strong_verdict(task, *, status_map, clean_apply, suite_discovered, model_patch,
                   policy, test_patch=""):
    """Require independent F2P/P2P and source/test integrity evidence."""
    admit_candidate(task, model_patch, policy=policy, test_patch=test_patch)
    if clean_apply is not True or suite_discovered is not True or status_map is None:
        return INVALID_VERIFIER
    f2p, p2p = set(task.f2p), set(task.p2p)
    if not f2p:
        return INVALID_VERIFIER
    # Use the upstream predicates when available; the fallback is deliberately
    # strict and keeps missing/skipped/error out of positive evidence.
    try:
        from swebench.harness.grading import test_passed, test_maintained
    except ImportError:
        def test_passed(test, statuses):
            return statuses.get(test) in ("PASSED", "XFAIL")
        def test_maintained(test, statuses):
            return statuses.get(test) in ("PASSED", "XFAIL", "SKIPPED")
    required = f2p | p2p
    if any(test not in status_map for test in required):
        return INVALID_VERIFIER
    if any(not test_passed(test, status_map) for test in f2p):
        return MODEL_FAIL
    if any(not test_maintained(test, status_map) for test in p2p):
        return MODEL_FAIL
    return VERIFIED_PASS


def verdict_from_report(task, report, *, clean_apply, suite_discovered,
                        model_patch, policy, test_patch=""):
    """Use exact report test statuses; infra/unknown outcomes never become 0 rewards."""
    admit_candidate(task, model_patch, policy=policy, test_patch=test_patch)
    if not clean_apply or not suite_discovered or not isinstance(report, dict):
        return INVALID_VERIFIER
    row = report.get(task.id, report)
    if row.get("infra_failure"):
        return INVALID_ENV
    statuses = row.get("tests_status")
    if statuses is None:
        return INVALID_VERIFIER
    if not row.get("resolved"):
        return MODEL_FAIL
    return strong_verdict(task, status_map=statuses_to_map(statuses),
        clean_apply=clean_apply, suite_discovered=suite_discovered,
        model_patch=model_patch, policy=policy, test_patch=test_patch)


def statuses_to_map(report):
    """Flatten SWE-bench tests_status into pass/maintain evidence with explicit IDs."""
    result = {}
    for key in ("FAIL_TO_PASS", "PASS_TO_PASS"):
        for test in report[key]["success"]:
            result[test] = "PASSED"
        for test in report[key]["failure"]:
            result[test] = "SKIPPED" if key == "PASS_TO_PASS" else "FAILED"
    return result


class SWEBenchRuntime:
    """Optional real upstream backend; construction performs no Docker work."""

    def __init__(self, *, docker_client=None, run_id, timeout=1800,
                 require_digest_images=True):
        if not run_id or not isinstance(run_id, str):
            raise ValueError("immutable runtime run_id required")
        if type(timeout) is not int or not 1 <= timeout <= 86400:
            raise ValueError("invalid verifier timeout")
        self.run_id, self.timeout = run_id, timeout
        self.require_digest_images = require_digest_images
        self._execution_identity = None
        if docker_client is None:
            try:
                from swebench.harness.run_evaluation import _docker_client
            except ImportError as error:
                raise RuntimeError("the pinned swebench package and Docker are required for real repository execution") from error
            docker_client = _docker_client()
        self.client = docker_client

    def qualify_image(self, image):
        if self.require_digest_images and not re.fullmatch(r".+@sha256:[0-9a-f]{64}", image):
            raise ValueError("repository image must be digest pinned")
        return image

    def bind_task(self, *, test_spec, task, test_patch=""):
        """Bind the upstream task/test/evaluator identity to the admitted TaskSpec."""
        if test_spec.instance_id != task.id:
            raise ValueError("upstream instance and admitted task IDs differ")
        if set(test_spec.FAIL_TO_PASS) != set(task.f2p) or set(test_spec.PASS_TO_PASS) != set(task.p2p):
            raise ValueError("upstream F2P/P2P and admitted task contract differ")
        self.qualify_image(test_spec.image)
        if test_spec.image != task.image_digest:
            raise ValueError("upstream image differs from the admitted task image")
        import swebench
        evaluator_revision = getattr(swebench, "__version__", "unknown")
        if evaluator_revision == "unknown":
            raise ValueError("pinned upstream evaluator revision required")
        return evaluator_revision

    def run(self, *, test_spec, model_patch, task, policy, test_patch=""):
        """Apply and independently evaluate one candidate in a fresh upstream container."""
        evaluator_revision = self.bind_task(test_spec=test_spec, task=task, test_patch=test_patch)
        expected_run_id = identity(dict(instance=test_spec.instance_id,
            image=test_spec.image, test_patch=test_patch,
            model_patch=sha256_text(model_patch), evaluator=evaluator_revision))[:24]
        if self.run_id != expected_run_id:
            raise ValueError("run_id must be derived from the exact task/image/test/patch/evaluator identity")
        self._execution_identity = expected_run_id
        admission = admit_candidate(task, model_patch, policy=policy, test_patch=test_patch)
        from swebench.harness.run_evaluation import run_instance
        pred = dict(instance_id=task.id, model_name_or_path="terminus_1_1",
                    model_patch=model_patch)
        result = run_instance(test_spec, pred, self.client, self.run_id,
                              self.timeout)
        if not result:
            return dict(outcome=INVALID_ENV, admission=admission,
                        error="upstream run returned no report")
        instance_id, report = result
        if instance_id != task.id:
            raise ValueError("upstream report instance differs from admitted task")
        return dict(outcome="REPORT_ONLY", report=report,
                    admission=admission, instance_id=instance_id,
                    execution_identity=expected_run_id,
                    evaluator_revision=evaluator_revision)

    def run_and_verify(self, *, test_spec, model_patch, task, policy, test_patch="",
                       suite_discovered):
        """Run upstream evaluation and require exact test-status evidence."""
        result = self.run(test_spec=test_spec, model_patch=model_patch,
                          task=task, policy=policy, test_patch=test_patch)
        if result["outcome"] != "REPORT_ONLY":
            return result
        from swebench.harness.constants import LOG_TEST_OUTPUT, RUN_EVALUATION_LOG_DIR, LOG_REPORT
        log_dir = RUN_EVALUATION_LOG_DIR / self.run_id / "terminus_1_1" / task.id
        report_path = log_dir / LOG_REPORT
        output_path = log_dir / LOG_TEST_OUTPUT
        if not report_path.is_file() or not output_path.is_file():
            return dict(outcome=INVALID_VERIFIER, error="upstream test evidence missing",
                        admission=result["admission"])
        statuses = test_verdicts(test_spec, dict(model_patch=model_patch), output_path)
        outcome = strong_verdict(task, status_map=statuses, clean_apply=True,
            suite_discovered=suite_discovered, model_patch=model_patch,
            policy=policy, test_patch=test_patch)
        return dict(outcome=outcome, admission=result["admission"],
                    report_path=str(report_path), output_path=str(output_path),
                    certificate=identity(dict(task=task.id, statuses=statuses,
                        patch=sha256_text(model_patch), test_patch=test_patch)))

    def verify_report(self, *, task, report, model_patch, policy, test_patch="",
                      clean_apply, suite_discovered):
        if not self._execution_identity:
            raise ValueError("report verification requires a preceding bound run")
        outcome = verdict_from_report(task, report, clean_apply=clean_apply,
            suite_discovered=suite_discovered, model_patch=model_patch,
            policy=policy, test_patch=test_patch)
        return dict(outcome=outcome,
                    certificate=identity(dict(task=task.id, report=report,
                        execution_identity=self._execution_identity,
                        patch=sha256_text(model_patch), test_patch=test_patch)))


class ReplayBackend:
    """Exact-state backend protocol; a Docker name is not a replay certificate."""

    def snapshot(self):
        raise NotImplementedError

    def restore(self, snapshot):
        raise NotImplementedError

    def fresh(self):
        raise NotImplementedError

    def certify(self, snapshot, *, probe):
        from .environments import ReplayCertificate
        return ReplayCertificate.verify(self, snapshot, probe=probe)


def snapshot_payload(*, task_id, working_diff,
                     schema_version, schema_digest, state, metadata):
    """Construct an *uncertified* backend snapshot; independent replay is still required."""
    environment_digest = hashlib.sha256(canonical(state).encode()).hexdigest()
    snapshot = Snapshot(environment_digest=environment_digest,
        working_diff=working_diff, schema_version=schema_version,
        schema_digest=schema_digest, state=state, restore_verified=False,
        metadata=dict(metadata, task_id=task_id))
    snapshot.validate_content()
    return snapshot


def require_backend_identity(snapshot, *, task_id, schema_version, schema_digest,
                              environment_digest):
    snapshot.validate_content()
    if snapshot.metadata.get("task_id") != task_id:
        raise ValueError("snapshot belongs to another repository task")
    if snapshot.schema_version != schema_version or snapshot.schema_digest != schema_digest:
        raise ValueError("repository backend/schema changed")
    if snapshot.environment_digest != environment_digest:
        raise ValueError("repository environment identity changed")
    return snapshot


def parse_test_output_status(output):
    """Small fixture-only parser for CPU tests, not the production SWE parser."""
    statuses = {}
    for line in output.splitlines():
        match = re.match(r"(.+?)\s+(PASSED|FAILED|ERROR|SKIPPED|XFAIL)$", line.strip())
        if match:
            statuses[match.group(1)] = match.group(2)
    return statuses
