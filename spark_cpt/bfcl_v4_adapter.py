"""Tool-call format adapters for BFCL v4.

Our checkpoint emits ``<tool_call>`` blocks with ``<arg_key>``/``<arg_value>``
pairs. BFCL's official evaluator expects Python-style call strings such as
``["GorillaFileSystem.mv(source='a', destination='b')"]``. This module converts
between the two, and also produces OpenAI-style ``tool_calls`` for serving.
"""
from __future__ import annotations

import json
import re
from typing import Any

CALL = re.compile(r"<tool_call>(.*?)</tool_call>", re.S)
ARG = re.compile(r"<arg_key>(.*?)</arg_key><arg_value>(.*?)</arg_value>", re.S)


def _value(text: str) -> Any:
    text = text.strip()
    try:
        return json.loads(text)
    except Exception:
        return text


def parse_model_calls(text: str) -> list[dict]:
    """Parse ``<tool_call>`` blocks after the thinking trace."""
    body = text.split("</think>")[-1]
    calls = []
    for block in CALL.findall(body):
        head = block.split("<arg_key>", 1)[0].strip().strip('"\'')
        args = {key.strip(): _value(value) for key, value in ARG.findall(block)}
        calls.append({"name": head, "args": args})
    return calls


def _render_arg(value: Any) -> str:
    if isinstance(value, str):
        return repr(value)
    return repr(value)


def to_official_calls(calls: list[dict]) -> list[str]:
    """Convert parsed calls to BFCL's Python-style call strings."""
    out = []
    for call in calls:
        args = ", ".join(f"{key}={_render_arg(value)}" for key, value in call["args"].items())
        out.append(f"{call['name']}({args})")
    return out


def to_openai_tool_calls(calls: list[dict]) -> list[dict]:
    """Convert parsed calls to OpenAI ``tool_calls`` objects."""
    out = []
    for index, call in enumerate(calls):
        out.append({
            "id": f"call_{index}",
            "type": "function",
            "function": {
                "name": call["name"],
                "arguments": json.dumps(call["args"], ensure_ascii=False),
            },
        })
    return out


def from_openai_tool_calls(tool_calls: list[dict]) -> list[dict]:
    """Convert OpenAI ``tool_calls`` back to parsed calls."""
    out = []
    for call in tool_calls:
        fn = call.get("function") or {}
        args = fn.get("arguments") or "{}"
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                args = {}
        out.append({"name": fn.get("name", ""), "args": args})
    return out


def format_tool_result(name: str, result: Any) -> str:
    """Render a tool result as a message the model can read."""
    if isinstance(result, str):
        body = result
    else:
        body = json.dumps(result, ensure_ascii=False, default=str)
    return f"<tool_response>\n{body}\n</tool_response>"
