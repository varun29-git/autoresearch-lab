"""CPU tests for clean A/B accounting (no GPU, no network)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from repaired_opd_score import clean_eval as C  # noqa: E402


class Piece:
    def __init__(self, text: str, token_ids: list[int], finish_reason: str):
        self.text = text
        self.token_ids = token_ids
        self.finish_reason = finish_reason


class Output:
    def __init__(self, piece: Piece):
        self.outputs = [piece]


def item(row: int, sample: int, *, finished: bool, correct: bool, key: str = "correct") -> dict:
    return {
        "row_id": row, "sample_id": sample,
        "finished": finished, "finish_reason": "stop" if finished else "length",
        "eos_emitted": finished,
        "natural_closed": finished, "capped": not finished,
        "generated_tokens": 10, "text": "x", "token_ids": [1], "effective_cap": 10,
        "raw": {key: correct}, "stop_gated": {key: correct and finished},
    }


def main() -> None:
    assert C.answer_text("think</think> answer ") == "answer"
    assert C.answer_text("unfinished think") == "unfinished think"
    assert C.last_number("think</think> 1,234") == "1234"
    assert C.gsm_gold({"answer": "#### 42"}) == "42"
    print("extraction: ok")

    record = C.termination_record(Output(Piece("<think>x</think>42", [3, 4, 1], "stop")),
                                  2, 4, 1)
    assert record["finished"] and record["eos_emitted"] and record["natural_closed"]
    assert not record["capped"]
    print("termination accounting: ok")

    items = [item(0, 0, finished=True, correct=True),
             item(1, 0, finished=False, correct=True)]
    summary = C.summarize("gsm8k", items, 1)
    assert summary["raw_correct"] == 1.0
    assert summary["stop_gated_correct"] == 0.5
    assert summary["finished_rate"] == 0.5
    print("raw vs stop-gated: ok")

    items = [item(0, 0, finished=True, correct=True),
             item(0, 1, finished=False, correct=True),
             item(1, 0, finished=True, correct=False),
             item(1, 1, finished=True, correct=True)]
    summary = C.summarize("math500", items, 2)
    assert summary["n_complete_groups"] == 2
    assert summary["any_correct_at_2"] == 1.0
    print("sampled grouping: ok")

    C.validate(items, [{}, {}], 2)
    try:
        C.validate(items + [item(0, 1, finished=True, correct=False)], [{}, {}], 2)
        raise AssertionError("duplicate item accepted")
    except C.ProtocolError:
        pass
    try:
        C.validate(items[:3], [{}, {}], 2)
        raise AssertionError("incomplete group accepted")
    except C.ProtocolError:
        pass
    print("validation: ok")


if __name__ == "__main__":
    main()
