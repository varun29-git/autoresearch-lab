"""CPU unit tests for the BFCL v4 adapter and harness helpers."""
from __future__ import annotations

import json

from spark_cpt.bfcl_v4_adapter import (
    format_tool_result,
    from_openai_tool_calls,
    parse_model_calls,
    to_official_calls,
    to_openai_tool_calls,
)
from spark_cpt.bfcl_v4_harness import _summary


def test_parse_single_call():
    text = (
        "reasoning</think>"
        "<tool_call>GorillaFileSystem.mv"
        "<arg_key>source</arg_key><arg_value>final_report.pdf</arg_value>"
        "<arg_key>destination</arg_key><arg_value>temp</arg_value>"
        "</tool_call>"
    )
    calls = parse_model_calls(text)
    assert calls == [{"name": "GorillaFileSystem.mv",
                      "args": {"source": "final_report.pdf", "destination": "temp"}}]


def test_parse_parallel_calls():
    text = (
        "</think>"
        "<tool_call>spotify.play<arg_key>artist</arg_key><arg_value>Taylor Swift</arg_value></tool_call>"
        "<tool_call>spotify.play<arg_key>artist</arg_key><arg_value>Maroon 5</arg_value></tool_call>"
    )
    calls = parse_model_calls(text)
    assert len(calls) == 2
    assert calls[0]["args"]["artist"] == "Taylor Swift"
    assert calls[1]["args"]["artist"] == "Maroon 5"


def test_parse_no_call():
    assert parse_model_calls("just an answer</think>no tools here") == []


def test_to_official_calls():
    calls = [{"name": "cd", "args": {"folder": "document"}},
             {"name": "mkdir", "args": {"dir_name": "temp"}}]
    assert to_official_calls(calls) == ["cd(folder='document')", "mkdir(dir_name='temp')"]


def test_openai_round_trip():
    calls = [{"name": "f", "args": {"a": 1, "b": "x"}}]
    openai = to_openai_tool_calls(calls)
    assert openai[0]["function"]["name"] == "f"
    assert json.loads(openai[0]["function"]["arguments"]) == {"a": 1, "b": "x"}
    assert from_openai_tool_calls(openai) == calls


def test_format_tool_result():
    assert "hello" in format_tool_result("f", "hello")
    assert '"a": 1' in format_tool_result("f", {"a": 1})


def test_summary_accuracy():
    items = [{"correct": True}, {"correct": False}, {"valid": True}]
    summary = _summary("x", items)
    assert summary["n"] == 3
    assert summary["accuracy"] == 0.6667


def test_summary_empty():
    summary = _summary("x", [])
    assert summary["n"] == 0
    assert summary["accuracy"] == 0.0
