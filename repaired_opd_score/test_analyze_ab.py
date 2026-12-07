"""CPU tests for the paired A/B analyzer."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from repaired_opd_score import analyze_ab as A  # noqa: E402


def main() -> None:
    base = {(0, 0): True, (1, 0): False, (2, 0): False, (3, 0): True}
    repair = {(0, 0): True, (1, 0): True, (2, 0): False, (3, 0): False}
    result = A.mcnemar(base, repair)
    assert result["gained"] == 1 and result["lost"] == 1
    assert result["z"] == 0.0 and result["p"] == 1.0
    print("mcnemar: ok")

    trans = A.transitions(base, repair)
    assert trans["unchanged_correct"] == 1
    assert trans["gained_correct"] == 1
    assert trans["lost_correct"] == 1
    assert trans["unchanged_incorrect"] == 1
    print("transitions: ok")

    sample = {"raw": {"strict": True, "loose": False},
              "stop_gated": {"strict": False, "loose": False}}
    assert A.primary({"raw": {"strict": True}, "stop_gated": {"strict": True}}, "stop_gated")
    assert not A.primary(sample, "stop_gated")
    print("primary metric: ok")


if __name__ == "__main__":
    main()
