"""Checks of the instruction-following pool helpers. The reward test needs IFEvalG on the path
(IFEVALG_ROOT) with langdetect, nltk (punkt_tab), absl and immutabledict, as on the pod."""
from __future__ import annotations

from collections import Counter
import importlib.util

from spark_cpt.rl_if import SINGLE_TURN, constraints, if_reward, mode_of


def test_constraints_parse_python_literal():
    ids, kwargs = constraints("[{'instruction_id': ['detectable_format:sentence_hyphens', 'last_word:last_word_answer'], "
                              "'kwargs': [None, {'last_word': 'brief'}]}]")
    assert ids == ["detectable_format:sentence_hyphens", "last_word:last_word_answer"]
    assert kwargs == [{}, {"last_word": "brief"}]


def test_task_text_drops_constraint_sentences():
    from spark_cpt.rl_if import task_text
    user = "Write a poem about rain. Your entire response should be in lowercase. End with the word brief."
    constraint = "Your entire response should be in lowercase.\tEnd with the word brief."
    assert task_text(user, constraint).split() == ["Write", "a", "poem", "about", "rain."]
    assert task_text(user, None) == user


def test_modes_split_in_thirds():
    counts = Counter(mode_of(f"k{i}") for i in range(3000))
    assert all(900 < counts[m] < 1100 for m in ("off", "low", "high")), counts


def test_single_turn_pattern():
    off = ("<｜start▁of▁sentence｜><|System|>\nyou are a helpful assistant.<｜end▁of▁sentence｜><｜start▁of▁sentence｜>"
           "<|User|>Hi there<｜end▁of▁sentence｜><｜start▁of▁sentence｜><|Bot|></think>")
    high = ("<｜start▁of▁sentence｜><|System|>\nyou are a helpful assistant.\n`thinking_effort` guides on how much to think."
            "\nNow the system is invoked with `thinking_effort=high`.<｜end▁of▁sentence｜><｜start▁of▁sentence｜>"
            "<|User|>Q?<｜end▁of▁sentence｜><｜start▁of▁sentence｜><|Bot|><think>")
    m = SINGLE_TURN.match(off)
    assert m and m.group(1) is None and m.group(2) == "Hi there" and m.group(3) == "</think>"
    m = SINGLE_TURN.match(high)
    assert m and m.group(1) == "high" and m.group(2) == "Q?" and m.group(3) == "<think>"


def test_if_reward_partial_credit():
    try:
        from spark_cpt.rl_if import registry
        registry()
    except Exception:
        print("SKIP test_if_reward_partial_credit: IFEvalG not importable")
        return
    ids = ["change_case:english_lowercase", "last_word:last_word_answer"]
    kwargs = [{}, {"last_word": "brief"}]
    prompt = "Describe the monsoon. All lowercase. The last word should be brief."
    assert if_reward(prompt, "</think>the monsoon comes in june and it is brief", ids, kwargs) == 1.0
    assert if_reward(prompt, "</think>The monsoon comes in June and it is brief", ids, kwargs) == 0.5
    assert if_reward(prompt, "</think>", ids, kwargs) == 0.0
    assert if_reward(prompt, "the monsoon comes in june, brief", ids, kwargs) == 1.0


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok  ", name)
