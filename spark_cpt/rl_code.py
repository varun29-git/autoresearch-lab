"""Code RL pool and its test-running reward (RL_PLAN §3, code specialist).

Problems: ``agentica-org/DeepCoder-Preview-Dataset`` (MIT), the ``primeintellect`` and ``taco``
configs, which carry reference solutions. The LiveCodeBench and Codeforces configs are left out:
they overlap the code benchmarks' windows. Every kept problem passes two checks in our own harness:
one of its reference solutions passes all kept tests, and an empty program fails them. Problems are
13-gram decontaminated against HumanEval and MBPP. With ``--records``, problems the SFT code records
already hold (exact or sampled 13-gram match, ``rl_mathx.Seen``) are dropped too.

Reward: the last fenced code block of the answer (text after ``</think>``) passes every kept test
(at most ``MAX_TESTS``, smallest inputs first), else 0. No partial credit: a share of passed tests
pays programs that special-case the visible examples.

Sandbox: one ``python3 -I`` subprocess per program with a clean environment (no tokens, no paths
of ours), run as ``nobody`` when the caller is root, in its own session, with a temporary directory
it cannot write, CPU-seconds, address-space and file-size limits, and a wall timeout that kills
the whole process group. Inside it every test runs the compiled program with ``sys.stdin`` / ``sys.stdout``
swapped (standard-input problems) or calls the named function (call problems), under a per-test
alarm. Output comparison: exact after trimming trailing whitespace per line and trailing blank
lines; otherwise token by token with floats equal within 1e-6 (relative or absolute).

    rl_code.py build --raw DIR --template JINJA --tokenizer JSON --out DIR
"""
from __future__ import annotations

import argparse
import base64
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import numpy as np

MAX_TESTS = 12
TEST_SECONDS = 4
PROGRAM_SECONDS = 30
MEMORY_BYTES = 2 * 2 ** 30
NOBODY = 65534
PYTHON = "/usr/bin/python3" if Path("/usr/bin/python3").exists() else "python3"
CAP = {"off": 3072, "low": 4096, "high": 8192}
MAX_PROMPT = 3072
HELDOUT = 200
SOURCES = ("primeintellect", "taco")
FENCE = re.compile(r"```[ \t]*(?:python3?|py)?[ \t]*\n(.*?)```", re.S | re.I)

HARNESS = r'''
import io, json, math, resource, signal, subprocess, sys
for limit, value in ((resource.RLIMIT_AS, MEMORY), (resource.RLIMIT_FSIZE, 1 << 24), (resource.RLIMIT_NPROC, 256)):
    try:
        resource.setrlimit(limit, (value, value))
    except (ValueError, OSError):
        pass
spec = json.load(open("spec.json"))
source = open("program.py").read()
sys.setrecursionlimit(100000)

class Timeout(BaseException):
    pass

def alarm(*_):
    raise Timeout()

signal.signal(signal.SIGALRM, alarm)

def same(out, expected):
    a = [l.rstrip() for l in out.rstrip().split("\n")]
    b = [l.rstrip() for l in expected.rstrip().split("\n")]
    if a == b:
        return True
    ta, tb = out.split(), expected.split()
    if len(ta) != len(tb):
        return False
    for x, y in zip(ta, tb):
        if x == y:
            continue
        try:
            fx, fy = float(x), float(y)
        except ValueError:
            return False
        if not math.isclose(fx, fy, rel_tol=1e-6, abs_tol=1e-6):
            return False
    return True

def equal(got, want):
    if isinstance(got, tuple):
        got = list(got)
    if got == want:
        return True
    if isinstance(want, list) and len(want) == 1 and got == want[0]:
        return True
    if isinstance(got, float) and isinstance(want, (int, float)):
        return math.isclose(got, want, rel_tol=1e-6, abs_tol=1e-6)
    return False

try:
    code = compile(source, "program.py", "exec")
except BaseException:
    print(json.dumps({"passed": 0, "error": "compile"})); sys.exit(0)

passed = 0
real_stdout, real_stdin = sys.stdout, sys.stdin
for test in spec["tests"]:
    signal.alarm(TEST_SECONDS)
    ok = False
    try:
        if spec.get("fn_name"):
            env = {"__name__": "program"}
            sys.stdin, sys.stdout = io.StringIO(""), io.StringIO()
            exec(code, env)
            fn = env.get(spec["fn_name"])
            if fn is None and "Solution" in env:
                fn = getattr(env["Solution"](), spec["fn_name"], None)
            if fn is not None:
                ok = equal(fn(*test["args"]), test["output"])
        else:
            signal.alarm(0)
            run = subprocess.run([sys.executable, "-I", "program.py"], input=test["input"].encode(),
                                 stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=TEST_SECONDS)
            ok = same(run.stdout.decode("utf-8", "replace"), test["output"])
    except BaseException:
        ok = False
    finally:
        signal.alarm(0)
        sys.stdin, sys.stdout = real_stdin, real_stdout
    if not ok:
        break
    passed += 1
print(json.dumps({"passed": passed}))
'''


def extract_code(text):
    """The last fenced code block of the answer (text after ``</think>`` when there is one)."""
    answer = text.rsplit("</think>", 1)[-1]
    blocks = FENCE.findall(answer)
    return blocks[-1] if blocks else None


def run_program(source, gold, python=PYTHON):
    """Number of tests passed in order (stops at the first failure) and the number of tests."""
    tests = gold["tests"]
    with tempfile.TemporaryDirectory(prefix="rlcode-") as tmp:
        Path(tmp, "program.py").write_text(source)
        Path(tmp, "spec.json").write_text(json.dumps({"tests": tests, "fn_name": gold.get("fn_name")}))
        harness = HARNESS.replace("MEMORY", str(MEMORY_BYTES)).replace("TEST_SECONDS", str(TEST_SECONDS))
        Path(tmp, "harness.py").write_text(harness)
        # Root (the pods) runs programs as nobody: they can read the directory but not touch /data.
        drop = os.getuid() == 0
        if drop:
            os.chmod(tmp, 0o755)
            for name in ("program.py", "spec.json", "harness.py"): os.chmod(Path(tmp, name), 0o644)

        def limits():
            import resource
            os.setsid()
            cpu = PROGRAM_SECONDS + 5
            resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
            os.nice(10)
            if drop:
                os.setgroups([]); os.setgid(NOBODY); os.setuid(NOBODY)

        process = subprocess.Popen([python, "-I", "harness.py"], cwd=tmp, stdout=subprocess.PIPE,
                                   stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL, text=True,
                                   env={"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "HOME": tmp},
                                   preexec_fn=limits)
        try:
            out, _ = process.communicate(timeout=PROGRAM_SECONDS)
            line = out.strip().rsplit("\n", 1)[-1] if out.strip() else ""
            passed = json.loads(line)["passed"] if line.startswith("{") else 0
        except subprocess.TimeoutExpired:
            passed = 0
        except (ValueError, KeyError):
            passed = 0
        finally:
            if process.poll() is None:
                try: os.killpg(process.pid, 9)
                except ProcessLookupError: pass
                process.wait()
    return passed, len(tests)


def code_reward(text, gold, python=PYTHON):
    source = extract_code(text)
    if not source or not source.strip():
        return 0.0
    passed, total = run_program(source, gold, python)
    return float(total > 0 and passed == total)


_POOL = None


def code_rewards(pairs, workers=32, python=PYTHON):
    """``code_reward`` over (text, gold) pairs, ``workers`` sandboxes at a time."""
    global _POOL
    if _POOL is None:
        _POOL = ThreadPoolExecutor(workers)
    return list(_POOL.map(lambda pair: code_reward(pair[0], pair[1], python), pairs))


# ---- pool building ------------------------------------------------------------------------------
_BAD = object()


def value(raw):
    """A test value: already structured, or a JSON / Python literal string."""
    if not isinstance(raw, str):
        return raw
    import ast
    for parse in (json.loads, ast.literal_eval):
        try:
            return parse(raw)
        except Exception:
            pass
    return _BAD


def normalize_tests(raw):
    """(tests, fn_name) in harness form from DeepCoder's ``tests`` JSON, or None."""
    data = json.loads(raw) if isinstance(raw, str) else raw
    if isinstance(data, dict) and "inputs" in data:
        fn = data.get("fn_name")
        pairs = list(zip(data["inputs"], data["outputs"]))
        if fn:
            tests = [{"args": i if isinstance(i, list) else [i], "output": o} for i, o in pairs]
        else:
            tests = [{"input": i if isinstance(i, str) else "\n".join(map(str, i)),
                      "output": o if isinstance(o, str) else "\n".join(map(str, o))} for i, o in pairs]
        return tests, fn
    if isinstance(data, list) and data and isinstance(data[0], dict):
        fn = None
        tests = []
        for t in data:
            kind = t.get("testtype") or t.get("type") or "stdin_stdout"
            if kind in ("functional", "function_call"):
                fn = t.get("fn_name") or fn
                args, out = value(t["input"]), value(t["output"])
                if args is _BAD or out is _BAD:
                    return None
                tests.append({"args": args if isinstance(args, list) else [args], "output": out})
            else:
                tests.append({"input": t["input"], "output": t["output"]})
        if fn and any("input" in t for t in tests):
            return None
        return tests, fn
    return None


def select_tests(tests):
    def size(t):
        return len(json.dumps(t))
    tests = [t for t in tests if size(t) < 200_000]
    if not tests:
        return []
    return sorted(tests, key=size)[:MAX_TESTS]


def instruction(problem, fn_name, source=""):
    if source == "primeintellect":
        return problem.strip() + "\n\nGive the final code in one ```python block."
    if fn_name:
        tail = (f"\n\nWrite a Python 3 solution that defines `{fn_name}` (a top-level function, or a method of "
                f"class `Solution`). Give the final code in one ```python block.")
    else:
        tail = ("\n\nWrite a Python 3 program that reads from standard input and writes to standard output. "
                "Give the final code in one ```python block.")
    return problem.strip() + tail


def benchmark_grams(raw):
    from spark_cpt.rl_extract import grams
    import pyarrow.parquet as pq
    banned = set()
    for path in sorted(Path(raw).glob("openai_humaneval/**/*.parquet")):
        for row in pq.read_table(path, columns=["prompt"]).to_pylist():
            banned.update(hash(g) for g in grams(row["prompt"]))
    for path in sorted(Path(raw).glob("mbpp/**/*.parquet")):
        table = pq.read_table(path)
        column = "text" if "text" in table.column_names else "prompt"
        for row in table.select([column]).to_pylist():
            banned.update(hash(g) for g in grams(row[column]))
    return banned


def sft_code_problems(root):
    """``rl_mathx.Seen`` over the user turns of the English SFT code records (competitive programming and
    Nemotron post-training code), so RL keeps only problems SFT did not train on."""
    from spark_cpt.rl_mathx import Seen
    seen = Seen()
    for pattern in ("en_cp*.jsonl", "en_ptcode*.jsonl"):
        for path in sorted(Path(root).glob(pattern)):
            for line in open(path):
                user = next((t["content"] for t in json.loads(line)["turns"] if t["role"] == "user"), None)
                if user:
                    seen.add(user.strip())
    print(json.dumps({"sft_code_problems": seen.problems}), flush=True)
    return seen


def build(a):
    import pyarrow.parquet as pq
    from spark_cpt.rl_extract import grams
    from spark_cpt.rl_if import mode_of, render_ids
    from spark_cpt.rl_select import unit_hash
    from spark_cpt.sft_render import Renderer
    renderer = Renderer(a.template, a.tokenizer, MAX_PROMPT)
    banned = benchmark_grams(a.raw)
    if len(banned) < 1000:
        raise SystemExit("HumanEval / MBPP grams missing; refusing to build without decontamination")
    seen = sft_code_problems(a.records) if a.records else None
    dropped, candidates = Counter(), []
    for source in SOURCES:
        for path in sorted(Path(a.raw, "deepcoder", source).glob("*.parquet")):
            for n, row in enumerate(pq.read_table(path).to_pylist()):
                key = f"{source}/{path.stem}/{n}"
                parsed = normalize_tests(row["tests"]) if row.get("tests") else None
                if not parsed:
                    dropped["bad_tests"] += 1; continue
                tests, fn = parsed
                tests = select_tests(tests)
                if not tests:
                    dropped["no_tests"] += 1; continue
                if renderer.forged(row["problem"]):
                    dropped["special_token_in_text"] += 1; continue
                if any(hash(g) in banned for g in grams(row["problem"])):
                    dropped["contaminated"] += 1; continue
                if seen is not None and row["problem"].strip() in seen:
                    dropped["seen_in_sft"] += 1; continue
                solutions = [s for s in (row.get("solutions") or []) if s and s.strip()][:3]
                if not solutions:
                    dropped["no_solution"] += 1; continue
                candidates.append((unit_hash(key), key, source, row["problem"], {"tests": tests, "fn_name": fn},
                                   solutions))
    candidates.sort()
    if a.limit: candidates = candidates[:a.limit]

    def verified(c):
        gold, solutions = c[4], c[5]
        if run_program("", gold, a.python)[0] == len(gold["tests"]):
            return "empty_program_passes"
        for s in solutions:
            if run_program(extract_code(s) or s, gold, a.python)[0] == len(gold["tests"]):
                return None
        return "reference_fails"

    with ThreadPoolExecutor(a.workers) as pool:
        verdicts = list(pool.map(verified, candidates))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    written, modes, sources = Counter(), Counter(), Counter()
    with (out / "train.jsonl").open("w") as train, (out / "heldout.jsonl").open("w") as held:
        for c, verdict in zip(candidates, verdicts):
            if verdict:
                dropped[verdict] += 1; continue
            _, key, source, problem, gold, _ = c
            mode = mode_of(key)
            user = instruction(problem, gold["fn_name"], source)
            prompt = render_ids(renderer, user, mode)
            if len(prompt) > MAX_PROMPT:
                dropped["long_prompt"] += 1; continue
            item = {"id": f"deepcoder/{key}", "pool": "code", "lang": "en", "target": "en", "source": source,
                    "mode": mode, "check": "code", "gold": gold, "user": user, "teacher_tokens": 0,
                    "cap": CAP[mode], "prompt_tokens": len(prompt),
                    "prompt": base64.b64encode(np.asarray(prompt, dtype="<u2").tobytes()).decode()}
            split = "heldout" if written["heldout"] < HELDOUT else "train"
            (held if split == "heldout" else train).write(json.dumps(item) + "\n")
            written[split] += 1
            if split == "train": modes[mode] += 1; sources[source] += 1
    manifest = {"source": "agentica-org/DeepCoder-Preview-Dataset (primeintellect, taco)", "written": dict(written),
                "modes": dict(modes), "sources": dict(sources), "dropped": dict(dropped), "caps": CAP,
                "max_tests": MAX_TESTS, "checks": "reference solution passes all kept tests; empty program fails",
                "decontamination": "13-gram overlap with HumanEval prompts and MBPP texts",
                "sft_problems_checked": seen.problems if seen is not None else None}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps(manifest, indent=1), flush=True)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["build"])
    p.add_argument("--raw", required=True); p.add_argument("--template", required=True)
    p.add_argument("--tokenizer", required=True); p.add_argument("--out", required=True)
    p.add_argument("--python", default=PYTHON); p.add_argument("--workers", type=int, default=32)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--records", help="English SFT record directory; problems SFT trained on are dropped")
    build(p.parse_args(argv))


if __name__ == "__main__":
    main()
