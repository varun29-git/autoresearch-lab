"""CPU unit tests for the BFCL multi-call scorer (no GPU, no network)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from repaired_opd_score.bfcl_extra import grade, match_all, parse_calls  # noqa: E402


def tool(name: str, **args: str) -> str:
    parts = "".join(f"<arg_key>{key}</arg_key><arg_value>{value}</arg_value>"
                    for key, value in args.items())
    return f"<tool_call>{name}{parts}</tool_call>"


def main() -> None:
    multi_gold = [{"triangle_properties.get": {"side1": [5], "side2": [4], "side3": [3]}}]
    text = "<think>thinking</think>" + tool("triangle_properties.get", side1="5", side2="4", side3="3")
    calls = parse_calls(text)
    assert len(calls) == 1 and calls[0]["name"] == "triangle_properties.get", calls
    assert grade(calls, "multiple", multi_gold)[0]
    print("multiple single-call: ok")

    parallel_gold = [{"spotify.play": {"artist": ["Taylor Swift"], "duration": [20]}},
                     {"spotify.play": {"artist": ["Maroon 5"], "duration": [15]}}]
    text = "<think>t</think>" + tool("spotify.play", artist="Taylor Swift", duration="20") + \
        tool("spotify.play", artist="Maroon 5", duration="15")
    calls = parse_calls(text)
    assert len(calls) == 2 and grade(calls, "parallel", parallel_gold)[0], calls
    reversed_text = "<think>t</think>" + tool("spotify.play", artist="Maroon 5", duration="15") + \
        tool("spotify.play", artist="Taylor Swift", duration="20")
    assert grade(parse_calls(reversed_text), "parallel", parallel_gold)[0]
    assert not grade(parse_calls("<think>t</think>" + tool("spotify.play", artist="Taylor Swift",
                                                           duration="20")), "parallel", parallel_gold)[0]
    print("parallel order-insensitive + missing call: ok")

    assert grade([], "irrelevance", None)[0]
    assert not grade(parse_calls("<think>t</think>" + tool("spotify.play", artist="x")),
                     "irrelevance", None)[0]
    print("irrelevance no-call / false-call: ok")

    assert not grade(calls, "multiple", [{"other.fn": {}}])[0]
    assert not match_all([{"name": "a", "args": {"x": 1, "extra": 2}}],
                         [{"name": "a", "args": {"x": [1]}}])[0]
    print("wrong name / extra argument: ok")


if __name__ == "__main__":
    main()
