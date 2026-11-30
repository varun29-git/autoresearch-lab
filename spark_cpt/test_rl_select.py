"""CPU tests for the RL prompt selection helpers."""
from types import SimpleNamespace

import numpy as np

from spark_cpt.rl_extract import gold_for, math_gold
from spark_cpt.rl_select import cap_for, held_quota, quota, trained_turn, without_tools

END = "<｜end▁of▁sentence｜>"
START = "<｜start▁of▁sentence｜>"


class CharTokenizer:
    def decode(self, ids, skip_special_tokens=False):
        return "".join(map(chr, ids))

    def encode(self, text, add_special_tokens=False):
        return SimpleNamespace(ids=[ord(c) for c in text])


def ids(text):
    return np.asarray([ord(c) for c in text], dtype=np.int64)


SYSTEM = "<|System|>\nyou are a helpful assistant.\n`thinking_effort=high`."
TOOLS = ("\n\n## Tools\nYou have access to the following functions:\n<tools>\n{\"name\":\"python\"}\n</tools>")
USER = f"{START}<|User|>What is 2+2?{END}{START}<|Bot|><think>"


def test_math_gold_reads_nested_boxes_and_keeps_commas():
    assert math_gold(r"So \boxed{\frac{5}{2}}.") == r"\frac{5}{2}"
    assert math_gold(r"\boxed{(-3,2)}") == "(-3,2)"
    assert math_gold(r"\boxed{1,234,567}") == "1234567"
    assert math_gold(r"\boxed{\,24\sqrt{3}\,}") == r"24\sqrt{3}"
    assert math_gold(r"\boxed{90^\circ}") == "90"
    assert math_gold(r"\boxed{x = \dfrac{1}{3}}") == r"\dfrac{1}{3}"
    assert math_gold(r"first \boxed{4} then \boxed{7}") == "7"
    assert math_gold(r"\boxed{12\text{ cm}}") == r"12\text{ cm}"
    assert math_gold(r"উত্তর \boxed{১২}") == "12" and math_gold(r"\boxed{\frac{३}{४}}") == r"\frac{3}{4}"


def test_math_gold_drops_uncheckable_answers():
    for answer in (r"\boxed{2m-n=1}", r"\boxed{\min P=60,\qquad \max P=276}", r"\boxed{x \in (0, 2)}",
                   r"\boxed{\approx 0.2135}", r"\boxed{1, 2, \ldots, n}", r"\boxed{x > 4}",
                   r"\boxed{\begin{pmatrix}1\\2\end{pmatrix}}", r"\boxed{\text{yes for } n \text{ even}}",
                   r"\boxed{\text{কোনো বাস্তব সমাধান নেই}}", r"\boxed{१२ मीटर}",
                   "The answer is 42.", r"\boxed{}"):
        assert math_gold(answer) is None, answer
    assert gold_for("math", "The answer is 42.") == (None, None)


def test_science_gold_needs_a_real_letter():
    assert gold_for("science", r"\boxed{C}") == ("letter", "C")
    assert gold_for("science", r"Answer: \boxed{}  so B") == ("letter", "B")


def test_without_tools_strips_only_the_tool_block():
    tok = CharTokenizer()
    plain = START + SYSTEM + END + USER
    assert tok.decode(without_tools(tok, ids(START + SYSTEM + TOOLS + END + USER)).tolist()) == plain
    assert tok.decode(without_tools(tok, ids(plain)).tolist()) == plain


def test_without_tools_drops_prompts_that_used_a_tool():
    tok = CharTokenizer()
    history = (START + SYSTEM + TOOLS + END + f"{START}<|User|>Compute it.{END}{START}<|Bot|></think>"
               f"<tool_call>python</tool_call>{END}{START}<|Tool|>4{END}{START}<|Bot|><think>")
    assert without_tools(tok, ids(history)) is None


def test_trained_turn_picks_the_last_call_for_tool_pools():
    tok = CharTokenizer()
    row = ids("aaaa<tool_call>x</tool_call>bbbbcccc")
    spans = [[4, 28], [28, 32], [32, 36]]
    assert tuple(trained_turn(tok, row, spans, "tools")) == (4, 28)
    assert tuple(trained_turn(tok, row, spans, "math")) == (32, 36)
    assert trained_turn(tok, row, [[28, 32]], "customer") is None


def test_caps_and_quotas():
    assert cap_for("math", "high", 1000) == 3000
    assert cap_for("math", "high", 9000) is None
    assert cap_for("math", "off", 100) == 512
    assert cap_for("translation", "off", 300) == 600
    assert cap_for("translation", "off", 3000) is None
    assert quota("math", "en", "high") == 8000 and quota("math", "en", "off") == 4000
    assert quota("translation", "hi", "off") == 1750
    assert held_quota("math", "high") == 12 and held_quota("translation", "off") == 25


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok  ", name)
