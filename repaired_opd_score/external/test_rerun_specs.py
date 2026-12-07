"""Tests for the external rerun spec and the template-mode adapter.

Run from the repository root:

    python -m pytest repaired_opd_score/external/test_rerun_specs.py -q
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "repaired_opd_score"))
sys.path.insert(0, str(HERE))

import plan_rerun  # noqa: E402
from clean_eval import ProtocolError, render_prompt  # noqa: E402


class FakeTokenizer:
    def __init__(self, text: str = "thinking_effort=high\n<think>"):
        self.text = text
        self.calls: list[dict] = []

    def apply_chat_template(self, messages, **kwargs):
        self.calls.append(kwargs)
        return self.text


def test_spec_is_valid() -> None:
    spec = plan_rerun.load()
    assert plan_rerun.validate(spec) == []


def test_no_h100_and_no_training() -> None:
    constraints = plan_rerun.load()["constraints"]
    assert constraints["no_h100"] is True
    assert constraints["no_training"] is True
    assert "h100" not in constraints["instance_type"].lower()


def test_contexts_match_policy() -> None:
    contexts = plan_rerun.load()["constraints"]["contexts"]
    assert contexts["math500"] == 32768
    assert contexts["thinking"] == 16384
    assert contexts["code"] == 8192


def test_expand_covers_every_model_task() -> None:
    spec = plan_rerun.load()
    runs = plan_rerun.expand(spec)
    expected = sum(len(spec["task_sets"][m["task_set"]]) for m in spec["models"])
    assert len(runs) == expected
    assert len({(r["model"], r["task"]) for r in runs}) == expected


def test_bfcl_runs_need_an_adapter() -> None:
    runs = plan_rerun.expand(plan_rerun.load())
    bfcl = [r for r in runs if r["task"] == "bfcl_v3"]
    assert bfcl
    assert not any(r["readiness"] == "ready" for r in bfcl)
    unblocked = [r for r in bfcl if r["readiness"] not in {"blocked-gated", "needs-multi-gpu", "needs-quantization"}]
    assert unblocked
    assert all(r["readiness"] == "needs-adapter" for r in unblocked)


def test_gated_models_are_blocked() -> None:
    runs = plan_rerun.expand(plan_rerun.load())
    gated = [r for r in runs if r["gated"]]
    assert gated
    assert all(r["readiness"] == "blocked-gated" for r in gated)


def test_render_command_has_template_mode_and_no_h100() -> None:
    spec = plan_rerun.load()
    run = next(r for r in plan_rerun.expand(spec) if r["model"] == "qwen3.5-2b")
    command = plan_rerun.render_command(run, spec)
    assert "CLEAN_TEMPLATE_MODE=thinking" in command
    assert "h100" not in command.lower()
    assert "python -u /root/w/runner_suite.py" in command


def test_spark_thinking_passes_both_flags() -> None:
    tokenizer = FakeTokenizer()
    render_prompt(tokenizer, "math500", {"problem": "x"}, "spark_thinking")
    assert tokenizer.calls[0]["enable_thinking"] is True
    assert tokenizer.calls[0]["reasoning_effort"] == "high"


def test_thinking_passes_only_enable_thinking() -> None:
    tokenizer = FakeTokenizer()
    render_prompt(tokenizer, "math500", {"problem": "x"}, "thinking")
    assert tokenizer.calls[0]["enable_thinking"] is True
    assert "reasoning_effort" not in tokenizer.calls[0]


def test_reasoning_passes_only_reasoning_effort() -> None:
    tokenizer = FakeTokenizer()
    render_prompt(tokenizer, "math500", {"problem": "x"}, "reasoning")
    assert tokenizer.calls[0]["reasoning_effort"] == "high"
    assert "enable_thinking" not in tokenizer.calls[0]


def test_plain_passes_no_flags() -> None:
    tokenizer = FakeTokenizer()
    render_prompt(tokenizer, "math500", {"problem": "x"}, "plain")
    assert tokenizer.calls[0] == {"tokenize": False, "add_generation_prompt": True}


def test_completion_skips_chat_template() -> None:
    tokenizer = FakeTokenizer()
    text = render_prompt(tokenizer, "math500", {"problem": "x"}, "completion")
    assert tokenizer.calls == []
    assert "Put the final answer" in text


def test_spark_thinking_requires_the_marker() -> None:
    tokenizer = FakeTokenizer(text="<think>\n")
    with pytest.raises(ProtocolError):
        render_prompt(tokenizer, "math500", {"problem": "x"}, "spark_thinking")


def test_thinking_does_not_require_the_marker() -> None:
    tokenizer = FakeTokenizer(text="<think>\n")
    assert render_prompt(tokenizer, "math500", {"problem": "x"}, "thinking") == "<think>\n"


def test_spec_matches_tokenizer_probe() -> None:
    spec = plan_rerun.load()
    probe = {
        record["model"]: record
        for record in json.loads((HERE / "tokenizer_probe.json").read_text())["models"]
    }
    for model in spec["models"]:
        record = probe[model["id"]]
        if model["gated"]:
            assert record["gated"], model["id"]
            continue
        if model["arch"] != "unknown (gated)":
            assert record["arch"] == model["arch"], model["id"]
        flags = set(record["template_flags"])
        if model["template_mode"] == "thinking":
            assert "enable_thinking" in flags, model["id"]
        elif model["template_mode"] == "reasoning":
            assert "reasoning_effort" in flags, model["id"]
        elif model["template_mode"] == "plain":
            assert not flags, model["id"]
        elif model["template_mode"] == "completion":
            assert not flags, model["id"]
