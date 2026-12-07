"""Small deterministic fixtures; no external data, model, or GPU."""
from __future__ import annotations

from terminus_1_1.environments import LocalRepoEnvironment, ReplayCertificate
from terminus_1_1.schemas import ControlResults, Decision, TaskSpec


def task(domain="repo", lang="en", mode="low", metadata=None):
    return TaskSpec(id="example/calculator-division",
        family="example", domain=domain, lang=lang, mode=mode,
        source="synthetic", revision="v1", commit="base-1", image_digest="local-v1",
        license="test-only", f2p=("division-inexact",), p2p=("division-exact",),
        test_command="independent-arithmetic", gold_sha256="a" * 64,
        metadata=metadata if metadata is not None else dict(
                      issue="Use exact division instead of floor division.",
                      reference_patch="--- a/calculator.py\n+++ b/calculator.py\n@@\n-return a // b\n+return a / b",
                      files=["calculator.py"]))


def environment():
    return LocalRepoEnvironment(dict(task().__dict__,
        messages=[{"role": "user", "content": "Use exact division instead of floor division."}],
        files={"calculator.py": "def divide(a, b):\n    return a // b\n"},
        tests=[dict(id="division-exact", a=6, b=3, expected=2),
               dict(id="division-inexact", a=7, b=2, expected=3.5)]))


def decision(environment, *, capability=("repo", "en", "low", "example")):
    snapshot = ReplayCertificate.verify(environment, environment.snapshot())
    action = dict(name="search", arguments={"query": "return a // b"})
    environment.step(action)
    return Decision(prompt_ids=(10, 11), action_ids=(20, 21, 1), logp=(-.2, -.3, -.1),
                    loss_spans=((2, 5),), snapshot=snapshot,
                    metadata={"capability_cell": capability,
                              "eos_finished": True,
                              "structured_action_valid": True})


def controls():
    return ControlResults(base_failed_f2p=("division-inexact",),
                          base_passed_p2p=("division-exact",),
                          gold_passed=("division-exact", "division-inexact"),
                          noop_failed_f2p=("division-inexact",),
                          negative_failed=("division-inexact",),
                          alternative_passed=True, repeated_gold_passes=3)
