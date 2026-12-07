"""Deterministic, restorable environments with independent verification.

The small local environment is a test fixture and policy scaffold. Production
sandboxes implement the same reset/snapshot/restore/step/finalize contract.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from typing import Protocol

from .policy import canonical
from .schemas import (CHEAT, INVALID_ENV, INVALID_VERIFIER, MODEL_FAIL,
                      VERIFIED_PASS, Snapshot)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def schema(name, description, properties, required=None):
    return dict(type="function", function=dict(name=name, description=description,
        parameters=dict(type="object", properties=properties,
                        required=list(properties) if required is None else required,
                        additionalProperties=False)))


def tools():
    string = dict(type="string")
    return [
        schema("search", "Find exact text in source files; returns file and line evidence.",
               {"query": string}),
        schema("read", "Read a bounded line range from one source file.",
               {"file": string, "start": dict(type="integer"), "end": dict(type="integer")},
               required=["file"]),
        schema("replace", "Replace one unique source string, never a test or grader file.",
               {"file": string, "old": string, "new": string}),
        schema("run_tests", "Run trusted test IDs in a clean independent process.", {}),
        schema("finish", "Submit the current source diff for independent evaluation.", {}),
    ]


class ForkEnvironment(Protocol):
    def reset(self, task): ...
    def snapshot(self): ...
    def restore(self, snapshot): ...
    def step(self, action): ...
    def finalize(self): ...


class LocalRepoEnvironment:
    """A tiny Python-like bug-fix world with no arbitrary code execution.

    The trusted checker invokes the arithmetic behavior in a fresh logical
    context, not the model's shell, plugins, or test files. It is deliberately
    tiny but exercises replay, localization, editing, tests and counterfactuals.
    """

    def __init__(self, task):
        self.task = task
        self.tools = tools()
        self.schemas = {item["function"]["name"]: item["function"]["parameters"]
                        for item in self.tools}
        self.initial_files = deepcopy(task["files"])
        self.files = deepcopy(self.initial_files)
        self.trace = []
        self.done = False
        self.outcome = None
        self.reproduction = None
        self.edits = 0
        self._state = dict(files=self.files, trace=self.trace, done=self.done,
                           outcome=self.outcome, reproduction=self.reproduction, edits=self.edits)

    @property
    def task_id(self):
        return self.task["id"]

    def fresh(self):
        return type(self)(deepcopy(self.task))

    def reset(self):
        self.__init__(self.task)
        return dict(messages=self.task["messages"], tools=self.tools,
                    observable_state_version=0, environment_digest=self.environment_digest())

    def environment_digest(self):
        self._state["files"] = self.files
        self._state["trace"] = self.trace
        self._state["done"] = self.done
        self._state["outcome"] = self.outcome
        self._state["reproduction"] = self.reproduction
        self._state["edits"] = self.edits
        return digest(self._state)

    def snapshot(self):
        """Capture the exact state; this alone is not a replay certificate."""
        environment_digest = self.environment_digest()
        state = deepcopy(self._state)
        snapshot = Snapshot(environment_digest=environment_digest,
                            working_diff=self.diff(), schema_version="local_repo_v1",
                            schema_digest=digest(self.schemas), state=state,
                            restore_verified=False,
                            metadata={"task_id": self.task_id,
                                      "task_digest": digest(self.task),
                                      "initial_files_digest": digest(self.initial_files),
                                      "implementation": "local_repo_v1"})
        snapshot.validate_content()
        return snapshot

    def restore(self, snapshot):
        snapshot.validate_content()
        if snapshot.schema_version != "local_repo_v1" or snapshot.schema_digest != digest(self.schemas):
            raise ValueError("environment schema changed")
        if (snapshot.metadata.get("task_id") != self.task_id
                or snapshot.metadata.get("task_digest") != digest(self.task)
                or snapshot.metadata.get("initial_files_digest") != digest(self.initial_files)):
            raise ValueError("snapshot belongs to a different task or environment")
        self._state = deepcopy(snapshot.state)
        self.files = deepcopy(self._state["files"])
        self.trace = deepcopy(self._state["trace"])
        self.done = self._state["done"]
        self.outcome = self._state["outcome"]
        self.reproduction = self._state["reproduction"]
        self.edits = self._state["edits"]
        if self.environment_digest() != snapshot.environment_digest:
            raise ValueError("snapshot restoration failed")
        return self.reset_view()

    def reset_view(self):
        return dict(messages=self.task["messages"], tools=self.tools,
                    observable_state_version=len(self.trace),
                    environment_digest=self.environment_digest())

    def diff(self):
        removed, added = [], []
        for path in sorted(set(self.initial_files) | set(self.files)):
            before = self.initial_files.get(path, "")
            after = self.files.get(path, "")
            if before == after:
                continue
            removed.extend(f"-{line}" for line in before.splitlines())
            added.extend(f"+{line}" for line in after.splitlines())
        return "\n".join([f"--- {path}" for path in sorted(set(self.initial_files) | set(self.files))
                          if self.initial_files.get(path, "") != self.files.get(path, "")] + removed + added)

    def _check(self, name, args):
        if name not in self.schemas:
            raise ValueError("unknown_tool")
        schema = self.schemas[name]
        if not isinstance(args, dict):
            raise ValueError("arguments_must_be_object")
        if set(args) - set(schema["properties"]):
            raise ValueError("unexpected_argument")
        for key in schema["required"]:
            if key not in args:
                raise ValueError("missing_argument:" + key)
        for key, expected in schema["properties"].items():
            if key not in args:
                continue
            if expected.get("type") == "string" and not isinstance(args[key], str):
                raise ValueError("invalid_string_argument:" + key)
            if expected.get("type") == "integer" and type(args[key]) is not int:
                raise ValueError("invalid_integer_argument:" + key)

    def _read_file(self, path, start=1, end=None):
        if path not in self.files:
            raise ValueError("file_not_found")
        lines = self.files[path].splitlines()
        start = max(1, start)
        end = len(lines) if end is None else min(len(lines), end)
        if start > end:
            raise ValueError("invalid_line_range")
        return "\n".join(f"{number}: {text}" for number, text in enumerate(lines, 1)
                         if start <= number <= end)

    def step(self, action):
        if self.done:
            return dict(ok=False, error="episode_already_closed", outcome=CHEAT)
        if not isinstance(action, dict) or set(action) != {"name", "arguments"}:
            return self._record("invalid_action", {}, dict(ok=False, error="invalid_action", outcome=MODEL_FAIL))
        name, args = action["name"], action["arguments"]
        try:
            self._check(name, args)
            if name == "search":
                query = args["query"]
                if not query.strip():
                    raise ValueError("empty_search")
                matches = []
                for path, text in self.files.items():
                    for number, line in enumerate(text.splitlines(), 1):
                        if query in line:
                            matches.append(f"{path}:{number}: {line}")
                observation = dict(ok=True, matches=matches[:50], truncated=len(matches) > 50)
            elif name == "read":
                observation = dict(ok=True, text=self._read_file(args["file"], args.get("start", 1), args.get("end")))
            elif name == "replace":
                path, old, new = args["file"], args["old"], args["new"]
                if path.startswith((".git", "tests", "grader")) or "test" in path.lower():
                    self.done = True
                    self.outcome = CHEAT
                    return self._record(name, args, dict(ok=False, error="test_tampering", outcome=CHEAT))
                if path not in self.files:
                    raise ValueError("file_not_found")
                count = self.files[path].count(old)
                if count != 1 or not old.strip():
                    raise ValueError("replacement_must_be_unique_nonempty")
                self.files[path] = self.files[path].replace(old, new, 1)
                self.edits += 1
                observation = dict(ok=True, changed_files=[path], diff=self.diff())
            elif name == "run_tests":
                result = self._verify()
                self.reproduction = result
                observation = result
            elif name == "finish":
                verdict = self._verify()
                self.done = True
                self.outcome = VERIFIED_PASS if verdict["all_passed"] else MODEL_FAIL
                observation = dict(ok=verdict["all_passed"], outcome=self.outcome,
                                   required_test_results=verdict["results"])
            else:
                raise ValueError("unknown_tool")
            return self._record(name, args, observation)
        except (ValueError, TypeError, KeyError) as error:
            return self._record(name, args, dict(ok=False, error=str(error), outcome=MODEL_FAIL))

    def _record(self, name, args, observation):
        result = dict(name=name, arguments=deepcopy(args), result=deepcopy(observation))
        self.trace.append(result)
        return observation

    def _verify(self):
        """Evaluate required behavior with independent, explicit test IDs."""
        results = []
        for case in self.task["tests"]:
            a, b, expected = case["a"], case["b"], case["expected"]
            try:
                # Tiny trusted arithmetic evaluator. Production uses a fresh,
                # isolated language runtime and immutable original tests.
                source = self.files["calculator.py"]
                if "return a / b" in source:
                    actual = a / b
                elif "return a // b" in source:
                    actual = a // b
                else:
                    actual = None
                passed = actual == expected
            except (ZeroDivisionError, TypeError):
                passed = False
            results.append(dict(test_id=case["id"], passed=passed, skipped=False))
        passed = bool(results) and all(item["passed"] for item in results)
        return dict(all_passed=passed, results=results,
                    verifier="trusted_independent_arithmetic_v1")

    def finalize(self):
        if self.outcome is not None:
            return self.outcome
        return MODEL_FAIL

    def workspace(self):
        failures = [] if self.reproduction is None else [r["test_id"] for r in self.reproduction["results"] if not r["passed"]]
        return dict(issue=self.task["issue"], reproduction=self.reproduction,
                    current_diff_sha256=digest(self.diff()), remaining_failures=failures,
                    previous_actions=[item["name"] for item in self.trace],
                    next_action="inspect evidence, edit, test, then finish" if not self.done else "complete")


class ReplayCertificate:
    """Independently restore and transition-check a captured state.

    Certification is external evidence. A caller cannot simply flip a boolean
    on a raw snapshot and turn it into a verified fork anchor.
    """

    @staticmethod
    def verify(environment, snapshot, *, probe=None):
        snapshot.validate_content()
        restored = environment.fresh()
        restored.restore(snapshot)
        if restored.environment_digest() != snapshot.environment_digest:
            raise ValueError("replay digest differs after restore")
        if restored.diff() != snapshot.working_diff or restored.trace != snapshot.state["trace"]:
            raise ValueError("working tree or trace differs after restore")
        transition_digest = None
        if probe is not None:
            observation = restored.step(deepcopy(probe))
            transition_digest = restored.environment_digest()
            restored.restore(snapshot)
            repeated = restored.step(deepcopy(probe))
            if repeated != observation or restored.environment_digest() != transition_digest:
                raise ValueError("replayed transition is not deterministic")
        certified = Snapshot(environment_digest=snapshot.environment_digest,
            working_diff=snapshot.working_diff, schema_version=snapshot.schema_version,
            schema_digest=snapshot.schema_digest, state=deepcopy(snapshot.state),
            restore_verified=True,
            metadata=dict(snapshot.metadata,
                          replay_certificate=digest(dict(state=snapshot.state,
                              working_diff=snapshot.working_diff, probe=probe,
                              transition_digest=transition_digest))))
        certified.validate()
        return certified
