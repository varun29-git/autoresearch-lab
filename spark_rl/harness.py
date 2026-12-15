"""Execution verifiers, rich SDPO feedback builders, reward shaping, and JET closures."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile

from spark_cpt import rl_rewards as R
from spark_cpt.rl_code import extract_code

CORRECT_THRESHOLD = 0.999
PYTHON = "/usr/bin/python3" if Path("/usr/bin/python3").exists() else sys.executable
_MEMORY_BYTES = 2 * (1 << 30)
_TEST_SECONDS = 4
_PROGRAM_SECONDS = 25
_REMOTE_CODE_RUNNER = None

_SANDBOX_HARNESS = r'''
import io, json, math, signal, subprocess, sys, traceback
spec = json.load(open("spec.json"))
source = open("program.py").read()
sys.setrecursionlimit(50000)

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
except BaseException as exc:
    print(json.dumps({"passed": 0, "error": f"Syntax/Compile error: {type(exc).__name__}: {exc}"}))
    sys.exit(0)

passed = 0
error_msg = ""
real_stdout, real_stdin = sys.stdout, sys.stdin
for idx, test in enumerate(spec["tests"]):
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
            if fn is None:
                error_msg = f"Function `{spec['fn_name']}` not found."
            else:
                got = fn(*test["args"])
                ok = equal(got, test["output"])
                if not ok:
                    error_msg = f"Test {idx} failed for args={repr(test['args'])[:120]}: expected {repr(test['output'])[:120]}, got {repr(got)[:120]}."
        else:
            signal.alarm(0)
            run = subprocess.run(
                [sys.executable, "-I", "program.py"],
                input=test["input"].encode(),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=TEST_SECONDS,
            )
            if run.returncode != 0:
                err = run.stderr.decode("utf-8", "replace").strip().splitlines()[-3:]
                error_msg = f"Test {idx} exited with code {run.returncode}: {' | '.join(err)[:280]}"
            else:
                out_str = run.stdout.decode("utf-8", "replace")
                ok = same(out_str, test["output"])
                if not ok:
                    error_msg = f"Test {idx} stdout mismatch: expected {test['output'][:120]!r}, got {out_str[:120]!r}."
    except Timeout:
        error_msg = f"Test {idx} timed out after {TEST_SECONDS}s."
    except BaseException as exc:
        tb = traceback.format_exc().strip().splitlines()[-2:]
        error_msg = f"Test {idx} raised {type(exc).__name__}: {' | '.join(tb)[:260]}"
    finally:
        signal.alarm(0)
        sys.stdin, sys.stdout = real_stdin, real_stdout
    if not ok:
        break
    passed += 1

print(json.dumps({"passed": passed, "error": error_msg[:480]}))
'''


@dataclass
class VerifyResult:
    score: float
    correct: bool
    lang_ok: bool
    finished: bool
    looped: bool
    format_bonus: float = 0.0
    feedback: str = ""
    details: dict = field(default_factory=dict)


def run_code_with_feedback(text: str, gold: dict, *, python: str = PYTHON) -> tuple[int, int, str]:
    """Use the explicitly installed remote verifier for admitted code campaigns.

    The legacy subprocess below is retained for offline compatibility only. It
    is not a security boundary: code specialist construction requires the
    remote verifier before allocating a model or generating any candidate.
    """
    source = extract_code(text)
    tests = gold.get("tests") or []
    if not source or not source.strip():
        return 0, len(tests), "No valid Python code block found after </think>."
    if not tests:
        return 0, 0, "No test cases attached to problem."
    if _REMOTE_CODE_RUNNER is not None:
        if python != PYTHON:
            raise ValueError('host Python overrides are invalid for the remote sandbox')
        return _REMOTE_CODE_RUNNER(source, gold)
    with tempfile.TemporaryDirectory(prefix="sparkrl-code-") as tmp:
        Path(tmp, "program.py").write_text(source, encoding="utf-8")
        Path(tmp, "spec.json").write_text(
            json.dumps({"tests": tests, "fn_name": gold.get("fn_name")}),
            encoding="utf-8",
        )
        harness = _SANDBOX_HARNESS.replace("TEST_SECONDS", str(_TEST_SECONDS))
        Path(tmp, "harness.py").write_text(harness, encoding="utf-8")
        drop = os.getuid() == 0
        if drop:
            os.chmod(tmp, 0o755)
            for fname in ("program.py", "spec.json", "harness.py"):
                os.chmod(Path(tmp, fname), 0o644)

        def _limits():
            import resource
            os.setsid()
            cpu = _PROGRAM_SECONDS + 4
            resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
            try:
                resource.setrlimit(resource.RLIMIT_AS, (_MEMORY_BYTES, _MEMORY_BYTES))
            except (ValueError, OSError):
                pass
            if drop:
                os.setgroups([])
                os.setgid(65534)
                os.setuid(65534)

        proc = subprocess.Popen(
            [python, "-I", "harness.py"],
            cwd=tmp,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            stdin=subprocess.DEVNULL,
            text=True,
            env={"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "HOME": tmp},
            preexec_fn=_limits,
        )
        try:
            out, err = proc.communicate(timeout=_PROGRAM_SECONDS)
            line = out.strip().rsplit("\n", 1)[-1] if out.strip() else ""
            if line.startswith("{"):
                parsed = json.loads(line)
                return int(parsed.get("passed", 0)), len(tests), str(parsed.get("error", ""))
            return 0, len(tests), (err or "Sandbox execution failed cleanly.")[:320]
        except subprocess.TimeoutExpired:
            return 0, len(tests), f"Program exceeded {_PROGRAM_SECONDS}s total wall timeout."
        finally:
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, 9)
                except ProcessLookupError:
                    pass
                proc.wait()


def _check_ifeval_details(prompt: str, answer: str, instruction_ids: list[str], kwargs: list[dict]) -> tuple[float, str]:
    """Evaluate IFEval/IFEvalG rules individually and describe unmet rules for SDPO."""
    if not answer.strip() or not instruction_ids:
        return 0.0, "Empty final answer."
    try:
        from spark_cpt.rl_if import registry
        table = registry()
    except Exception:
        score = float(R.ifeval_reward(prompt, answer, instruction_ids, kwargs))
        return score, "" if score >= 1.0 else "One or more instruction formatting/content constraints were violated."
    followed = 0
    failed_rules = []
    for inst_id, raw_kw in zip(instruction_ids, kwargs):
        checker = table[inst_id](inst_id)
        checker.build_description(**{k: v for k, v in (raw_kw or {}).items() if v is not None})
        args = checker.get_instruction_args()
        if args and "prompt" in args:
            checker.build_description(prompt=prompt)
        ok = False
        try:
            ok = bool(checker.check_following(answer))
        except Exception:
            ok = False
        if ok:
            followed += 1
        else:
            failed_rules.append(f"{inst_id}({ {k: v for k, v in (raw_kw or {}).items() if v is not None} })")
    score = followed / len(instruction_ids)
    fb = "" if not failed_rules else "Violated constraints: " + "; ".join(failed_rules[:4])
    return score, fb


def _check_tool_call_details(text: str, gold, tools) -> tuple[float, float, str]:
    """Decomposed ToolRL score + exact schema/argument error feedback."""
    raw_parsed = R.parse_tool_calls(text)
    bonus = R.parse_bonus(text, tools)
    score = R.tool_call_reward(raw_parsed, gold, tools=tools)
    if score >= CORRECT_THRESHOLD:
        return score, bonus, ""
    if not raw_parsed:
        return score, bonus, "Expected <tool_call>name<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>, got none or malformed XML."
    parsed = [{"name": n, "arguments": a} for n, a in (R.as_call(c) for c in raw_parsed)]
    offered = R.tool_names(tools) if tools else set()
    bad_names = [c["name"] for c in parsed if offered and c["name"] not in offered]
    if bad_names:
        return score, bonus, f"Called unavailable tool(s) {bad_names}; allowed tools: {sorted(offered)}."
    if isinstance(gold, list):
        gold_norm = [{"name": n, "arguments": a} for n, a in (R.as_call(g) for g in gold)]
        want_names = [g["name"] for g in gold_norm]
        got_names = [c["name"] for c in parsed]
        if want_names != got_names:
            return score, bonus, f"Tool sequence mismatch: expected calls {want_names}, got {got_names}."
        if len(gold_norm) == len(parsed):
            diffs = []
            for g, c in zip(gold_norm, parsed):
                wa = g.get("arguments") or {}
                ga = c.get("arguments") or {}
                missing = [k for k in wa if k not in ga]
                extra = [k for k in ga if k not in wa]
                if missing:
                    diffs.append(f"{c['name']} missing keys {missing}")
                if extra:
                    diffs.append(f"{c['name']} unexpected keys {extra}")
            if diffs:
                return score, bonus, "; ".join(diffs)
    return score, bonus, "Tool call argument value mismatch; check types, units, and exact parameters."


def completion_language_gate(item: dict, text: str) -> bool:
    """Respect requested output script, independently of reasoning language.

    An explicit IFEval response-language instruction is checked by its official
    checker. Applying the dataset's prompt-language script gate as well would
    incorrectly reject a correctly requested foreign-language response.
    Romanized dataset views use a Latin script check, not native-script gating
    or a minimum-prose-length language heuristic.
    """
    if item.get('check') in ('ifeval', 'ifeval_g'):
        gold = item.get('gold') or {}
        if any(i == 'language:response_language' and (k or {}).get('language')
               for i, k in zip(gold.get('instruction_id_list', []), gold.get('kwargs', []))):
            return True
    target = item.get('target') or item.get('lang') or 'en'
    if item.get('script') == 'roman' and target != 'en':
        share, letters = R.script_share(text, 'en')
        return not letters or share >= R.SCRIPT_SHARE
    return bool(R.language_gate(text, target))


def verify_completion(item: dict, text: str, *, finished: bool) -> VerifyResult:
    """Verify any single-turn item and construct leakage-safe diagnostic feedback for SDPO."""
    check = item["check"]
    gold = item.get("gold")
    mode = item.get("mode", "off")
    target_lang = item.get("target") or item.get("lang") or "en"
    lang_ok = completion_language_gate(item, text)
    looped = bool(R.looped(text))

    if mode in ("low", "high") and "</think>" not in text:
        return VerifyResult(
            score=0.0,
            correct=False,
            lang_ok=lang_ok,
            finished=finished,
            looped=looped,
            feedback="Reasoning exceeded limit or never emitted </think> before providing the final answer.",
        )

    answer = R.answer_text(text).strip()
    score, fmt_bonus, feedback = 0.0, 0.0, ""

    if check == "math":
        score = float(R.math_reward(text, gold))
        if score < CORRECT_THRESHOLD:
            has_box = "\\boxed" in answer
            feedback = (
                "Final mathematical result did not match the verified solution. Re-check arithmetic/algebra and conclude with a clean \\boxed{...}."
                if has_box
                else "No final \\boxed{answer} found after </think>; verify calculations and present the exact answer in \\boxed{...}."
            )
    elif check == "letter":
        score = float(R.mcq_letter_reward(text, gold))
        if score < CORRECT_THRESHOLD:
            feedback = "Selected option or answer letter formatting was invalid or incorrect; verify elimination step-by-step and output one clear option letter."
    elif check == "tool_calls":
        score, fmt_bonus, feedback = _check_tool_call_details(text, gold, item.get("tools"))
    elif check in ("ifeval", "ifeval_g"):
        ids = gold["instruction_id_list"]
        kwargs = gold["kwargs"]
        score, feedback = _check_ifeval_details(item["user"], answer, ids, kwargs)
        # Official strict constraints determine IF correctness. Language is
        # checked separately; an arbitrary minimum prose length penalizes valid
        # concise/structured answers and is not part of the benchmark contract.
    elif check == "rlvr_if":
        from spark_cpt.antidoom_v3 import verify_rlvr_if
        score = 1.0 if verify_rlvr_if(text, gold, item["user"]) else 0.0
        if score < CORRECT_THRESHOLD:
            feedback = "Response violated one or more deterministic instruction constraints."
    elif check == "code":
        passed, total, err = run_code_with_feedback(text, gold)
        score = float(total > 0 and passed == total)
        feedback = "" if score >= CORRECT_THRESHOLD else (err or f"Passed only {passed}/{total} tests.")
    elif check == "short_answer":
        from spark_cpt.rl_knowledge import closed_book_reward, short_answer_reward
        if item.get("source") == "trivia_qa":
            score = float(closed_book_reward(text, gold["answers"]))
        else:
            score = float(short_answer_reward(text, gold["answers"]))
        if score < CORRECT_THRESHOLD:
            feedback = "Answer lacked factual match or appropriate abstention; double-check entity precision."
    elif check == "chrf":
        from spark_cpt.rl_train import chrf_pp
        score = float(chrf_pp(answer, gold))
        if score < CORRECT_THRESHOLD:
            feedback = f"Translation fidelity/fluency score ({score:.2f}) in `{target_lang}` is below target."
    else:
        raise ValueError(f"Unsupported check type: {check!r}")

    if not lang_ok and score > 0:
        feedback = (feedback + f" Final response script did not satisfy target language `{target_lang}`.").strip()
    if looped:
        feedback = (feedback + " Response contained repetitive n-gram looping; keep reasoning concise.").strip()

    ok = (score * float(lang_ok) >= CORRECT_THRESHOLD) and finished
    return VerifyResult(
        score=score,
        correct=ok,
        lang_ok=lang_ok,
        finished=finished,
        looped=looped,
        format_bonus=fmt_bonus,
        feedback=feedback,
    )


def verify_many(items: list[dict], texts: list[str], finished_flags: list[bool], *, workers: int = 16) -> list[VerifyResult]:
    """Verify a batch concurrently with per-batch deduplication for sandboxed code checks."""
    out: list[VerifyResult | None] = [None] * len(items)
    code_indices = [i for i, it in enumerate(items) if it["check"] == "code"]
    if code_indices:
        # The same code/ID can have different tests, language or thought closure.
        # Cache only identical verification contracts and complete responses.
        unique_jobs: dict[tuple[str, str, bool], list[int]] = {}
        for i in code_indices:
            contract=json.dumps(items[i],sort_keys=True,ensure_ascii=False,separators=(',',':'))
            unique_jobs.setdefault((contract,texts[i],bool(finished_flags[i])), []).append(i)
        with ThreadPoolExecutor(max_workers=min(workers, len(unique_jobs))) as pool:
            futures = {
                pool.submit(verify_completion, items[idxs[0]], texts[idxs[0]], finished=finished_flags[idxs[0]]): idxs
                for idxs in unique_jobs.values()
            }
            for fut, idxs in futures.items():
                base = fut.result()
                for idx in idxs:
                    if finished_flags[idx] == base.finished:
                        out[idx] = base
                    else:
                        out[idx] = VerifyResult(
                            score=base.score,
                            correct=(base.score * float(base.lang_ok) >= CORRECT_THRESHOLD) and bool(finished_flags[idx]),
                            lang_ok=base.lang_ok,
                            finished=bool(finished_flags[idx]),
                            looped=base.looped,
                            format_bonus=base.format_bonus,
                            feedback=base.feedback,
                            details=dict(base.details),
                        )
    for i, item in enumerate(items):
        if out[i] is None:
            out[i] = verify_completion(item, texts[i], finished=finished_flags[i])
    return [r for r in out if r is not None]


def stress_test_sandbox(*, workers: int = 8) -> dict:
    """Day-0 concurrent stress check ensuring sandbox timeouts/crashes never hang GPU workers."""
    gold_fn = {"fn_name": "add", "tests": [{"args": [2, 3], "output": 5}]}
    cases = [
        ("ok", "```python\ndef add(a, b): return a + b\n```", True),
        ("wrong", "```python\ndef add(a, b): return a - b\n```", False),
        ("syntax", "```python\ndef add(a, b)\n```", False),
        ("runtime", "```python\ndef add(a, b): raise RuntimeError('boom')\n```", False),
        ("oom_or_large", "```python\ndef add(a, b): return sum(bytearray(3 * 1024**3)[:1])\n```", False),
    ]
    batch = [({"id": f"stress/{name}/{k}", "check": "code", "gold": gold_fn, "lang": "en", "mode": "off"}, prog, want)
             for k in range(workers) for name, prog, want in cases]
    results = verify_many([x[0] for x in batch], [x[1] for x in batch], [True] * len(batch), workers=workers)
    mismatches = sum(1 for r, (_, _, want) in zip(results, batch) if r.correct != want)
    feedbacks = sum(1 for r in results if not r.correct and r.feedback)
    return {
        "cases": len(batch),
        "mismatches": mismatches,
        "diagnostics_captured": feedbacks,
        "ok": mismatches == 0,
    }


def shape_group_rewards(
    results: list[VerifyResult],
    token_counts: list[int],
    cap: int,
    *,
    length_weight: float = 0.0,
    outcome_only: bool = False,
) -> list[float]:
    """Binary code outcomes, or bounded auxiliary shaping with correctness dominance."""
    if len(results) != len(token_counts) or cap <= 0:
        raise ValueError('reward results, lengths and positive cap must agree')
    if not math.isfinite(length_weight) or length_weight < 0:
        raise ValueError('length weight must be finite and nonnegative')
    if outcome_only:
        return [float(r.correct and r.finished) for r in results]
    corrects = [r.correct for r in results]
    bonuses = [0.0] * len(results)
    if length_weight > 0:
        valid_lens = [t for t, ok, r in zip(token_counts, corrects, results) if ok and r.finished]
        if len(valid_lens) >= 2:
            mean_len = sum(valid_lens) / len(valid_lens)
            std_len = max((sum((x - mean_len) ** 2 for x in valid_lens) / len(valid_lens)) ** 0.5, 1.0)
            for i, (t, ok, r) in enumerate(zip(token_counts, corrects, results)):
                if ok and r.finished:
                    z = max(-1.0, min(1.0, (mean_len - t) / std_len))
                    bonuses[i] = 0.5 * length_weight * z
    rewards = []
    for r, n_tok, l_bonus in zip(results, token_counts, bonuses):
        shaped = R.combine(
                r.score,
                lang_ok=r.lang_ok,
                fmt_bonus=r.format_bonus,
                repetition=R.REPETITION_COST if r.looped else 0.0,
                truncated=not r.finished,
                overlong=R.overlong_penalty(n_tok, cap),
                length=l_bonus,
            )
        # Repetition + overlong + length penalties previously let a correct
        # closed answer fall below a short wrong answer. Preserve a strict gap.
        rewards.append(max(0.75, min(1.25, shaped)) if r.correct
                       else max(-0.75, min(0.25, shaped)))
    return rewards


def select_jet_cuts(
    items: list[dict],
    rollout_results: list[dict],
    *,
    think_close_id: int,
    break_ids: set[int],
    group: int,
    seed_str: str,
) -> list[tuple[int, int, int]]:
    """Select truncated thinking traces at 25-75% newline boundaries for JET closure."""
    rng = random.Random(seed_str)
    cuts = []
    for idx, res in enumerate(rollout_results):
        item = items[idx // group]
        ids = res["ids"]
        if item.get("mode") not in ("low", "high") or res["finished"] or think_close_id in ids or len(ids) < 2:
            continue
        at = max(1, int(len(ids) * rng.uniform(0.25, 0.75)))
        for j in range(at, max(0, at - 64), -1):
            if ids[j - 1] in break_ids:
                at = j
                break
        budget = min(int(item["cap"]) - at - 1, max(1, int(item["cap"]) // 4))
        if budget >= 1:
            cuts.append((idx, at, budget))
    return cuts
