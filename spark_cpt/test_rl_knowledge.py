"""Checks of the short-answer reward (spark_cpt.rl_knowledge).

    PYTHONPATH=. python3 spark_cpt/test_rl_knowledge.py
"""
from __future__ import annotations

from spark_cpt.rl_knowledge import WRONG, abstained, closed_book_reward, f1, mode_of, short_answer_reward


def test_f1_normalizes_case_punctuation_and_articles():
    assert f1("The Sinclair Lewis.", "sinclair lewis") == 1.0
    assert f1("Lewis", "Sinclair Lewis") == 2 * (1 * 0.5) / 1.5
    assert f1("", "x") == 0.0 and f1("Paris", "London") == 0.0


def test_indic_answer_exact_and_partial():
    gold = ["१६४ मिलियन वर्ष पूर्व"]
    assert short_answer_reward("</think>१६४ मिलियन वर्ष पूर्व।", gold) == 1.0
    assert 0 < short_answer_reward("</think>लगभग १६४ मिलियन वर्ष पहले", gold) < 1.0


def test_answer_is_first_line_after_think_and_best_alias():
    text = "<think>maybe Harry</think>Sinclair Lewis\nHe won in 1930 for Babbitt and more."
    assert short_answer_reward(text, ["Harry Sinclair Lewis", "Sinclair Lewis"]) == 1.0
    assert short_answer_reward("<think>never closed", ["x"]) == 0.0


def test_closed_book_reward_pays_abstaining_over_guessing():
    gold = ["Harry Sinclair Lewis", "Sinclair Lewis"]
    assert closed_book_reward("</think>Sinclair Lewis", gold) == 1.0
    assert closed_book_reward("</think>Lewis", gold) == WRONG
    assert closed_book_reward("</think>Upton Sinclair", gold) == WRONG
    assert closed_book_reward("</think>", gold) == WRONG
    for text in ("</think>I don't know.", "I do not know", "</think>मुझे नहीं पता।", "</think>আমি জানি না",
                 "</think>எனக்குத் தெரியாது", "</think>ನನಗೆ ಗೊತ್ತಿಲ್ಲ"):
        assert abstained(text) and closed_book_reward(text, gold) == 0.0, text
    assert not abstained("</think>I don't know, maybe Upton Sinclair")
    assert closed_book_reward("</think>I don't know, maybe Upton Sinclair", gold) == WRONG


def test_modes_split_off_and_low():
    modes = {mode_of(f"k{i}") for i in range(50)}
    assert modes == {"off", "low"}


if __name__ == "__main__":
    import sys
    failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            try:
                fn(); print("ok  ", name)
            except Exception:
                import traceback
                failed += 1; print("FAIL", name); traceback.print_exc()
    sys.exit(1 if failed else 0)
