"""CPU tests for the verified-math pool filters."""
import json

from spark_cpt.rl_extract import grams
from spark_cpt.rl_mathx import Seen, gold_of, strip_instruction, why_not

PROBLEM = ("A rectangular garden is twice as long as it is wide, and a path one metre wide runs around "
           "its outside. The path has area 64 square metres. Find the width of the garden in metres.")


def row(problem=PROBLEM, truth='["9"]', misses=(5, 2, 1)):
    names = ("DeepSeek-R1-Distill-Qwen-1.5B", "DeepSeek-R1-Distill-Qwen-7B", "DeepSeek-R1-Distill-Qwen-32B")
    return {"data_source": "train-math-deepscaler", "prompt": [{"role": "user", "content": problem}],
            "reward_model": {"ground_truth": truth}, "extra_info": {"index": 3, "model_difficulty": dict(zip(names, misses))}}


def test_gold_needs_one_checkable_answer():
    assert gold_of(row()) == "9"
    assert gold_of(row(truth='["\\\\frac{13}{4}"]')) == "\\frac{13}{4}"
    assert gold_of(row(truth='["x > 2"]')) is None
    assert gold_of(row(truth='["3", "4"]')) is None


def test_filters():
    seen = Seen()
    assert why_not(row(), set(), seen) is None
    mcq = PROBLEM + "\n(A) 4\n(B) 6\n(C) 9\n(D) 12"
    assert why_not(row(problem=mcq), set(), seen) == "multiple_choice"
    assert why_not(row(problem="Prove that the width is nine metres. " + PROBLEM), set(), seen) == "proof"
    assert why_not(row(misses=(16, 9, 3)), set(), seen) == "small_model_never_solves"
    assert why_not(row(misses=(0, 0, 0)), set(), seen) == "every_model_always_solves"
    assert why_not(row(), {hash(g) for g in grams(PROBLEM)}, seen) == "contaminated"


def test_seen_catches_sft_copies_not_new_problems():
    seen = Seen()
    seen.add(strip_instruction("Solve the following math problem. Make sure to put the answer (and only answer) "
                               "inside \\boxed{}.\n\n" + PROBLEM))
    assert why_not(row(problem=PROBLEM.replace("metres", "meters", 1)), set(), seen) == "seen_in_sft"
    assert why_not(row(problem=PROBLEM.upper()), set(), seen) == "seen_in_sft"
    fresh = ("Three friends share a pizza cut into twelve slices so that each friend eats a different whole "
             "number of slices and nobody eats more than six. How many ways can they share it?")
    assert why_not(row(problem=fresh), set(), seen) is None


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok  ", name)
