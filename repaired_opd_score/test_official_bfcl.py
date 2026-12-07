"""Differential tests for the official BFCL checker integration."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from repaired_opd_score.official_bfcl import score  # noqa: E402


def main() -> None:
    fn = {
        "name": "triangle_properties.get",
        "description": "test",
        "parameters": {
            "type": "dict",
            "properties": {
                "side1": {"type": "integer", "description": ""},
                "side2": {"type": "integer", "description": ""},
                "side3": {"type": "integer", "description": ""},
                "get_area": {"type": "boolean", "description": "", "optional": True},
            },
            "required": ["side1", "side2", "side3"],
        },
    }
    answer = [{"triangle_properties.get": {"side1": [5], "side2": [4], "side3": [3],
                                           "get_area": ["", True]}}]
    good = [{"triangle_properties.get": {"side1": 5, "side2": 4, "side3": 3}}]
    result = score("multiple", [fn], good, answer)
    assert result["valid"], result
    print("multiple valid: ok")

    bad = [{"triangle_properties.get": {"side1": True, "side2": 4, "side3": 3}}]
    result = score("multiple", [fn], bad, answer)
    assert not result["valid"]
    print("multiple bool/int rejection: ok")

    extra = [{"triangle_properties.get": {"side1": 5, "side2": 4, "side3": 3, "extra": 1}}]
    result = score("multiple", [fn], extra, answer)
    assert not result["valid"]
    print("unexpected argument rejection: ok")

    # Gold-first matching: the second gold call can only use output index 1.
    parallel_answer = [
        {"triangle_properties.get": {"side1": [5], "side2": [4], "side3": [3]}},
        {"triangle_properties.get": {"side1": [6], "side2": [7], "side3": [8]}},
    ]
    parallel_output = [
        {"triangle_properties.get": {"side1": 6, "side2": 7, "side3": 8}},
        {"triangle_properties.get": {"side1": 5, "side2": 4, "side3": 3}},
    ]
    result = score("parallel", [fn], parallel_output, parallel_answer)
    assert result["valid"], result
    print("parallel order-insensitive: ok")

    result = score("parallel", [fn], parallel_output[:1], parallel_answer)
    assert not result["valid"]
    print("parallel missing call: ok")


if __name__ == "__main__":
    main()
