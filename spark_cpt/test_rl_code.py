"""Checks of the code sandbox and reward (spark_cpt.rl_code).

    PYTHONPATH=. python3 spark_cpt/test_rl_code.py
"""
from __future__ import annotations

import json
import time

from spark_cpt import rl_code
from spark_cpt.rl_code import code_reward, code_rewards, extract_code, normalize_tests, run_program

STDIN = {"tests": [{"input": "2 3\n", "output": "5\n"}, {"input": "10 -4\n", "output": "6"}], "fn_name": None}
CALL = {"tests": [{"args": [[1, 2, 3]], "output": 6}, {"args": [[]], "output": 0}], "fn_name": "total"}


def answer(code, think=True):
    return ("<think>let me add</think>" if think else "") + f"Here it is:\n```python\n{code}\n```\n"


def test_extract_takes_last_block_after_think():
    text = "<think>```python\nprint(0)\n```</think>first\n```python\nprint(1)\n```\nthen\n```py\nprint(2)\n```"
    assert extract_code(text).strip() == "print(2)"
    assert extract_code("<think>```python\nprint(0)\n```</think>no code") is None


def test_stdin_program_pass_and_fail():
    good = "a, b = map(int, input().split())\nprint(a + b)"
    assert code_reward(answer(good), STDIN) == 1.0
    assert code_reward(answer("a, b = map(int, input().split())\nprint(a * b)"), STDIN) == 0.0
    assert code_reward("no code at all", STDIN) == 0.0
    assert run_program("", STDIN)[0] == 0


def test_stdin_buffer_and_fd_reads():
    for program in ("import sys\na, b = map(int, sys.stdin.buffer.read().split())\nprint(a + b)",
                    "a, b = map(int, open(0).read().split())\nprint(a + b)"):
        assert code_reward(answer(program), STDIN) == 1.0, program


def test_float_tolerance_and_whitespace():
    gold = {"tests": [{"input": "", "output": "0.3333333333\n1 2  \n\n"}], "fn_name": None}
    assert run_program("print(1/3)\nprint('1 2')", gold)[0] == 1
    assert run_program("print(0.34)\nprint('1 2')", gold)[0] == 0


def test_call_problem_function_and_class():
    assert code_reward(answer("def total(xs):\n    return sum(xs)"), CALL) == 1.0
    assert code_reward(answer("class Solution:\n    def total(self, xs):\n        return sum(xs)"), CALL) == 1.0
    assert code_reward(answer("def total(xs):\n    return len(xs)"), CALL) == 0.0


def test_exit_and_crash_and_timeout():
    assert code_reward(answer("import sys\na, b = map(int, input().split())\nprint(a + b)\nsys.exit(0)"), STDIN) == 1.0
    assert code_reward(answer("raise ValueError()"), STDIN) == 0.0
    begin = time.time()
    assert code_reward(answer("while True:\n    pass"), STDIN) == 0.0
    assert time.time() - begin < rl_code.PROGRAM_SECONDS + 5


def test_environment_is_clean():
    gold = {"tests": [{"input": "", "output": "clean"}], "fn_name": None}
    probe = "import os\nprint('clean' if not any(k.startswith(('HF', 'AWS', 'KUBE')) for k in os.environ) else 'dirty')"
    assert run_program(probe, gold)[0] == 1


def test_root_runs_programs_as_nobody():
    import os, tempfile
    if os.getuid() != 0:
        return
    with tempfile.TemporaryDirectory() as tmp:
        target = os.path.join(tmp, "probe")
        os.chmod(tmp, 0o755)
        gold = {"tests": [{"input": "", "output": "blocked"}], "fn_name": None}
        probe = f"try:\n    open({target!r}, 'w').write('x')\n    print('wrote')\nexcept OSError:\n    print('blocked')"
        assert run_program(probe, gold)[0] == 1 and not os.path.exists(target)


def test_parallel_rewards_keep_order():
    good, bad = answer("a, b = map(int, input().split())\nprint(a + b)"), answer("print(0)")
    assert code_rewards([(good, STDIN), (bad, STDIN), (good, STDIN)], workers=3) == [1.0, 0.0, 1.0]


def test_normalize_both_formats():
    taco = json.dumps({"inputs": ["1 2\n", "3 4\n"], "outputs": ["3\n", "7\n"]})
    tests, fn = normalize_tests(taco)
    assert fn is None and tests[1] == {"input": "3 4\n", "output": "7\n"}
    call = json.dumps({"fn_name": "f", "inputs": [[1, 2], [3, 4]], "outputs": [[3], [7]]})
    tests, fn = normalize_tests(call)
    assert fn == "f" and tests[0] == {"args": [1, 2], "output": [3]}
    prime = json.dumps([{"type": "stdin_stdout", "input": "5\n", "output": "25\n"}])
    tests, fn = normalize_tests(prime)
    assert fn is None and tests == [{"input": "5\n", "output": "25\n"}]
    # A one-element expected list matches a bare return value (TACO wraps call outputs in a list).
    assert code_reward(answer("def f(a, b):\n    return a + b"), {"tests": tests_call(), "fn_name": "f"}) == 1.0


def tests_call():
    return normalize_tests(json.dumps({"fn_name": "f", "inputs": [[1, 2], [3, 4]], "outputs": [[3], [7]]}))[0]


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
