"""Clean, unassisted evaluation harness for NVIDIA / AI4Bharat Indic-LLM-Eval-Suite.

Covers all deterministic/programmatic Indic benchmarks in
``ai4bharat/Indic-LLM-Eval-Suite`` across the 7 supported languages
(hi, bn, ta, te, mr, gu, kn) with natural completion (no forced </think>,
no repetition detector) and full raw + stop-gated accounting:

- MCQ: ``milu_1_5``, ``bhashabench``, ``indic_mmlu_pro``, ``indic_arc_challenge``,
  ``indic_gpqa`` (auto-gated), ``indic_jee_bench``
- Math: ``indic_gsm8k``, ``indic_math_500``, ``indic_aime_2026``,
  ``indic_frontier_math``
- Instruction Following: ``indic_ifeval``
- Code: ``indic_humaneval``, ``indic_mbpp``
- Translation: ``wmt24pp``, ``in22_gen`` (auto-gated), ``in22_conv`` (auto-gated)

Benchmarks requiring an external LLM judge (indivibe, indic-alpaca-eval,
indic-arena-hard-v2, indic-biggenbench, IndicQuest-v2) or Docker SWE-bench
execution (indic-swe-bench) are explicitly listed in ``EXTERNAL_ONLY_TASKS``.
"""
from __future__ import annotations

import ast
import json
import os
import random
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

WORK = Path("/root/w")
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
SEED = 42

LANG_NAMES = {
    "hi": "Hindi",
    "bn": "Bengali",
    "ta": "Tamil",
    "te": "Telugu",
    "mr": "Marathi",
    "gu": "Gujarati",
    "kn": "Kannada",
}

WMT_CODES = {
    "hi": "en-hi_IN",
    "bn": "en-bn_IN",
    "ta": "en-ta_IN",
    "te": "en-te_IN",
    "mr": "en-mr_IN",
    "gu": "en-gu_IN",
    "kn": "en-kn_IN",
}

IN22_CODES = {
    "hi": "hin_Deva",
    "bn": "ben_Beng",
    "ta": "tam_Taml",
    "te": "tel_Telu",
    "mr": "mar_Deva",
    "gu": "guj_Gujr",
    "kn": "kan_Knda",
}

EXTERNAL_ONLY_TASKS = {
    "indivibe": "requires external LLM judge",
    "indic-alpaca-eval": "requires external LLM judge",
    "indic-arena-hard-v2": "requires external LLM judge",
    "indic-biggenbench": "requires external LLM judge",
    "IndicQuest-v2": "requires external LLM judge",
    "indic-swe-bench": "requires Docker SWE-bench harness",
    "indic-hle": "auto-gated frontier benchmark; requires HF access + judge for free-form",
}

CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def _strip_think(text: str) -> str:
    if "</think>" in text:
        return text.split("</think>", 1)[1].strip()
    return text.strip()


def _parse_maybe_literal(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    s = value.strip()
    if not s:
        return value
    try:
        return json.loads(s)
    except Exception:
        pass
    try:
        return ast.literal_eval(s)
    except Exception:
        return value


def _pred_letter(text: str, n_opts: int) -> str | None:
    try:
        from spark_cpt.indic_letter_eval import pred_letter
        return pred_letter(text, n_opts)
    except Exception:
        body = _strip_think(text)
        m = re.findall(r"\\boxed\{([A-Za-z])\}", body)
        if m:
            ch = m[-1].upper()
            if ch in LETTERS[:n_opts]:
                return ch
        m2 = re.findall(r"\b([A-Za-z])\b", body)
        for ch in reversed(m2):
            u = ch.upper()
            if u in LETTERS[:n_opts]:
                return u
        return None


def extract_python_code(text: str) -> str | None:
    body = _strip_think(text)
    blocks = CODE_BLOCK_RE.findall(body)
    if blocks:
        return blocks[-1].strip()
    if "def " in body:
        idx = body.find("def ")
        return body[idx:].strip()
    return None


def run_python_tests(program: str, timeout_s: float = 10.0) -> bool:
    if not program or not program.strip():
        return False
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(program)
        path = tf.name
    try:
        proc = subprocess.run(
            [sys.executable, path],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=timeout_s,
            check=False,
        )
        return proc.returncode == 0
    except Exception:
        return False
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


def _format_mcq_prompt(question: str, options: list[str]) -> str:
    lines = [question.strip(), ""]
    for idx, opt in enumerate(options):
        lines.append(f"{LETTERS[idx]}. {str(opt).strip()}")
    lines.append("")
    lines.append("Give the letter of the correct choice, and put that letter in \\boxed{}.")
    return "\n".join(lines)


def _normalize_milu_1_5(lang: str, limit: int | None) -> list[dict[str, Any]]:
    from datasets import load_dataset
    lang_name = LANG_NAMES[lang]
    ds = load_dataset("ai4bharat/MILU-1.5", lang_name, split="test")
    rows = list(ds)
    random.Random(SEED).shuffle(rows)
    if limit:
        rows = rows[:limit]
    out = []
    for i, r in enumerate(rows):
        opts = [r[f"option{k}"] for k in (1, 2, 3, 4) if r.get(f"option{k}") is not None]
        target = str(r["target"]).strip().lower()
        idx = int(target.replace("option", "")) - 1
        out.append({
            "row_id": i, "task": "milu_1_5", "kind": "mcq", "lang": lang,
            "prompt": _format_mcq_prompt(str(r["question"]), opts),
            "gold": LETTERS[idx], "n_opts": len(opts),
        })
    return out


def _normalize_bhashabench(lang: str, limit: int | None) -> list[dict[str, Any]]:
    from datasets import load_dataset
    lang_name = LANG_NAMES[lang]
    rows = []
    for cfg in ("BBA", "BBF", "BBK", "BBL"):
        ds = load_dataset("bharatgenai/BhashaBench-Multi", cfg, split=lang_name)
        for r in ds:
            q = r.get("question_translated") or r.get("question")
            opts = [
                r.get(f"option_{c}_translated") or r.get(f"option_{c}")
                for c in ("a", "b", "c", "d")
            ]
            ca = str(r.get("correct_answer") or "").strip().upper()
            if not q or ca not in "ABCD" or any(not str(o or "").strip() for o in opts):
                continue
            rows.append({"q": str(q), "opts": [str(o) for o in opts], "gold": ca, "_cfg": cfg})
    random.Random(SEED).shuffle(rows)
    if limit:
        rows = rows[:limit]
    return [
        {
            "row_id": i, "task": "bhashabench", "kind": "mcq", "lang": lang,
            "prompt": _format_mcq_prompt(r["q"], r["opts"]),
            "gold": r["gold"], "n_opts": 4,
        }
        for i, r in enumerate(rows)
    ]


def _normalize_indic_mcq_translated(
    dataset_id: str, task: str, lang: str, limit: int | None, *, split: str = "test"
) -> list[dict[str, Any]]:
    from datasets import load_dataset
    lang_name = LANG_NAMES[lang]
    ds = load_dataset(dataset_id, split=split)
    rows = list(ds)
    random.Random(SEED).shuffle(rows)
    if limit:
        rows = rows[:limit]
    out = []
    for i, r in enumerate(rows):
        q = r.get(f"question_{lang_name}_translation") or r.get("question")
        if task == "indic_arc_challenge":
            raw_choices = r.get(f"choices_text_{lang_name}_translation")
            opts = _parse_maybe_literal(raw_choices)
            if not isinstance(opts, list):
                choices = _parse_maybe_literal(r["choices"])
                opts = list(choices["text"])
            labels = _parse_maybe_literal(r["choices"])["label"]
            ans_key = str(r["answerKey"]).strip()
            if ans_key in labels:
                gold = LETTERS[labels.index(ans_key)]
            else:
                gold = ans_key.upper()
        else:
            raw_opts = r.get(f"options_{lang_name}_translation") or r.get("options")
            opts = _parse_maybe_literal(raw_opts)
            if "answer_index" in r and r["answer_index"] is not None:
                gold = LETTERS[int(r["answer_index"])]
            else:
                gold = str(r["answer"]).strip().upper()
        out.append({
            "row_id": i, "task": task, "kind": "mcq", "lang": lang,
            "prompt": _format_mcq_prompt(str(q), list(opts)),
            "gold": gold, "n_opts": len(opts),
        })
    return out


def _normalize_indic_jee_bench(lang: str, limit: int | None) -> list[dict[str, Any]]:
    from datasets import load_dataset
    lang_name = LANG_NAMES[lang]
    ds = load_dataset("ai4bharat/indic-jee-bench", split="test")
    rows = [
        dict(r)
        for r in ds
        if str(r.get("type", "")).strip() in ("MCQ", "MCQ(multiple)", "Numeric", "Integer")
    ]
    random.Random(SEED).shuffle(rows)
    if limit:
        rows = rows[:limit]
    out = []
    for i, r in enumerate(rows):
        q = r.get(f"question_{lang_name}_translation") or r.get("question")
        qtype = str(r.get("type", "")).strip()
        if qtype == "MCQ":
            prompt = str(q).strip() + "\nGive the letter of the correct choice, and put that letter in \\boxed{}."
            kind = "mcq"
            gold = str(r["gold"]).strip().upper()
        elif qtype == "MCQ(multiple)":
            prompt = str(q).strip() + "\nGive all correct option letters (e.g. AB or ACD), and put those letters in \\boxed{}."
            kind = "mcq_multi"
            gold = "".join(sorted({ch for ch in str(r["gold"]).upper() if ch in "ABCD"}))
        else:
            prompt = str(q).strip() + "\nPut the final answer in \\boxed{}."
            kind = "math"
            gold = str(r["gold"]).strip()
        out.append({
            "row_id": i, "task": "indic_jee_bench", "kind": kind, "lang": lang,
            "prompt": prompt, "gold": gold, "n_opts": 4,
        })
    return out


def _normalize_indic_math(
    dataset_id: str, task: str, lang: str, limit: int | None, *, split: str = "test"
) -> list[dict[str, Any]]:
    from datasets import load_dataset
    lang_name = LANG_NAMES[lang]
    ds = load_dataset(dataset_id, split=split)
    rows = list(ds)
    if limit:
        rows = rows[:limit]
    out = []
    for i, r in enumerate(rows):
        if task == "indic_gsm8k":
            q = r.get(f"question_{lang_name}_translation") or r.get("question")
            prompt = str(q).strip() + "\nGive the final answer as a number on the last line."
            gold = str(r["answer"]).split("####")[-1].strip()
            kind = "gsm8k"
        else:
            q = r.get(f"problem_{lang_name}_translation") or r.get("problem")
            prompt = str(q).strip() + "\nPut the final answer in \\boxed{}."
            gold = str(r["answer"]).strip()
            kind = "math"
        out.append({
            "row_id": i, "task": task, "kind": kind, "lang": lang,
            "prompt": prompt, "gold": gold,
        })
    return out


def _normalize_indic_ifeval(lang: str, limit: int | None) -> list[dict[str, Any]]:
    from datasets import load_dataset
    rows = []
    for cfg in ("indicifeval-ground", "indicifeval-trans"):
        try:
            ds = load_dataset("ai4bharat/IndicIFEval", cfg, split=lang, verification_mode="no_checks")
        except TypeError:
            ds = load_dataset("ai4bharat/IndicIFEval", cfg, split=lang)
        for r in ds:
            if cfg == "indicifeval-trans" and "correct" not in (r.get("tags") or []):
                continue
            item = dict(r)
            item["_subset"] = cfg
            rows.append(item)
    if limit:
        rows = rows[:limit]
    out = []
    for i, r in enumerate(rows):
        raw_kwargs = _parse_maybe_literal(r.get("kwargs", []))
        if not isinstance(raw_kwargs, list):
            raw_kwargs = []
        kwargs = [dict(item) if isinstance(item, dict) else {} for item in raw_kwargs]
        out.append({
            "row_id": i, "key": r.get("key", i), "task": "indic_ifeval", "kind": "ifeval", "lang": lang,
            "prompt": str(r["prompt"]),
            "instruction_id_list": list(r["instruction_id_list"]),
            "kwargs": kwargs,
            "subset": r["_subset"],
        })
    return out


def _normalize_indic_code(
    dataset_id: str, task: str, lang: str, limit: int | None
) -> list[dict[str, Any]]:
    from datasets import load_dataset
    lang_name = LANG_NAMES[lang]
    ds = load_dataset(dataset_id, split="test")
    rows = list(ds)
    if limit:
        rows = rows[:limit]
    out = []
    for i, r in enumerate(rows):
        if task == "indic_humaneval":
            prompt_text = r.get(f"prompt_{lang_name}_translation") or r["prompt"]
            prompt = f"Complete the following Python function:\n\n```python\n{prompt_text}\n```\nReply with the complete Python solution in one ```python code block."
            tests = f"{r['test']}\n\ncheck({r['entry_point']})\n"
        else:
            desc = r.get(f"text_{lang_name}_translation") or r["text"]
            test_list = _parse_maybe_literal(r["test_list"]) or []
            setup = r.get("test_setup_code") or ""
            prompt = f"{desc}\n\nYour code should pass these tests:\n" + "\n".join(test_list) + "\n\nReply with the Python solution in one ```python code block."
            tests = (setup + "\n" if setup else "") + "\n".join(test_list) + "\n"
        out.append({
            "row_id": i, "task": task, "kind": "code", "lang": lang,
            "prompt": prompt, "tests": tests,
        })
    return out


def _normalize_translation(
    dataset_id: str, task: str, lang: str, limit: int | None
) -> list[dict[str, Any]]:
    from datasets import load_dataset
    lang_name = LANG_NAMES[lang]
    if task == "wmt24pp":
        ds = load_dataset(dataset_id, WMT_CODES[lang], split="train")
        rows = [dict(r) for r in ds if not r.get("is_bad_source")]
        src_key, tgt_key = "source", "target"
    else:
        ds = load_dataset(dataset_id, f"eng_Latn-{IN22_CODES[lang]}", split="test")
        rows = list(ds)
        src_key, tgt_key = "source", "target"
    if limit:
        rows = rows[:limit]
    out = []
    for i, r in enumerate(rows):
        src = str(r[src_key]).strip()
        tgt = str(r[tgt_key]).strip()
        prompt = f"Translate the following English text into {lang_name}. Output only the {lang_name} translation.\n\n{src}"
        out.append({
            "row_id": i, "task": task, "kind": "translation", "lang": lang,
            "prompt": prompt, "gold": tgt,
        })
    return out


BELEBELE_CODES = {
    "hi": "hin_Deva",
    "bn": "ben_Beng",
    "ta": "tam_Taml",
    "te": "tel_Telu",
    "mr": "mar_Deva",
    "gu": "guj_Gujr",
    "kn": "kan_Knda",
}


def _normalize_belebele(lang: str, limit: int | None) -> list[dict[str, Any]]:
    from datasets import load_dataset
    ds = load_dataset("facebook/belebele", BELEBELE_CODES[lang], split="test")
    rows = list(ds)
    if limit:
        rows = rows[:limit]
    out = []
    for i, r in enumerate(rows):
        opts = [r[f"mc_answer{k}"] for k in (1, 2, 3, 4)]
        gold = LETTERS[int(r["correct_answer_num"]) - 1]
        prompt = _format_mcq_prompt(f"{r['flores_passage']}\n\n{r['question']}", opts)
        out.append({
            "row_id": i, "task": "belebele", "kind": "mcq", "lang": lang,
            "prompt": prompt, "gold": gold, "n_opts": 4,
        })
    return out


def _load_indicgenbench_json(repo: str, filename: str) -> list[dict[str, Any]]:
    """Download and parse an IndicGenBench JSON file (wrapped in a canary/examples object)."""
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(repo, filename, repo_type="dataset")
    with open(path, encoding="utf-8") as fh:
        blob = json.load(fh)
    return list(blob.get("examples") or [])


def _normalize_xorqa_in(lang: str, limit: int | None) -> list[dict[str, Any]]:
    lang_name = LANG_NAMES[lang]
    rows = _load_indicgenbench_json("google/IndicGenBench_xorqa_in", f"xorqa_{lang}_test.json")
    if limit:
        rows = rows[:limit]
    out = []
    for i, r in enumerate(rows):
        context = str(r.get("context") or "").strip()
        question = str(r.get("question") or "").strip()
        answers = r.get("translated_answers") or r.get("answers") or []
        gold = ""
        if answers:
            first = answers[0]
            gold = str(first.get("text") if isinstance(first, dict) else first).strip()
        if not context or not question or not gold:
            continue
        prompt = (
            f"Context:\n{context}\n\n"
            f"Question: {question}\n\n"
            f"Answer the question in {lang_name} using the context. Give a short answer."
        )
        out.append({
            "row_id": i, "task": "xorqa_in", "kind": "qa", "lang": lang,
            "prompt": prompt, "gold": gold,
        })
    return out


def _normalize_crosssum_in(lang: str, limit: int | None) -> list[dict[str, Any]]:
    lang_name = LANG_NAMES[lang]
    rows = _load_indicgenbench_json(
        "google/IndicGenBench_crosssum_in", f"crosssum_english-{lang}_test.json"
    )
    if limit:
        rows = rows[:limit]
    out = []
    for i, r in enumerate(rows):
        text = str(r.get("text") or "").strip()
        summary = str(r.get("summary") or "").strip()
        if not text or not summary:
            continue
        prompt = (
            f"Summarize the following article in {lang_name}. "
            f"Output only the {lang_name} summary.\n\n{text}"
        )
        out.append({
            "row_id": i, "task": "crosssum_in", "kind": "summarization", "lang": lang,
            "prompt": prompt, "gold": summary,
        })
    return out


TASK_LOADERS = {
    "milu_1_5": lambda lang, limit: _normalize_milu_1_5(lang, limit),
    "bhashabench": lambda lang, limit: _normalize_bhashabench(lang, limit),
    "indic_mmlu_pro": lambda lang, limit: _normalize_indic_mcq_translated("ai4bharat/indic-mmlu-pro", "indic_mmlu_pro", lang, limit),
    "indic_arc_challenge": lambda lang, limit: _normalize_indic_mcq_translated("ai4bharat/indic-arc-challenge", "indic_arc_challenge", lang, limit),
    "indic_gpqa": lambda lang, limit: _normalize_indic_mcq_translated("ai4bharat/indic-gpqa", "indic_gpqa", lang, limit),
    "indic_jee_bench": lambda lang, limit: _normalize_indic_jee_bench(lang, limit),
    "indic_gsm8k": lambda lang, limit: _normalize_indic_math("ai4bharat/indic-gsm8k", "indic_gsm8k", lang, limit),
    "indic_math_500": lambda lang, limit: _normalize_indic_math("ai4bharat/indic-math-500", "indic_math_500", lang, limit),
    "indic_aime_2026": lambda lang, limit: _normalize_indic_math("ai4bharat/indic-aime-2026", "indic_aime_2026", lang, limit, split="train"),
    "indic_frontier_math": lambda lang, limit: _normalize_indic_math("ai4bharat/indic-frontier-math", "indic_frontier_math", lang, limit, split="sample"),
    "indic_ifeval": lambda lang, limit: _normalize_indic_ifeval(lang, limit),
    "indic_humaneval": lambda lang, limit: _normalize_indic_code("ai4bharat/indic-humaneval", "indic_humaneval", lang, limit),
    "indic_mbpp": lambda lang, limit: _normalize_indic_code("ai4bharat/indic-mbpp", "indic_mbpp", lang, limit),
    "wmt24pp": lambda lang, limit: _normalize_translation("google/wmt24pp", "wmt24pp", lang, limit),
    "in22_gen": lambda lang, limit: _normalize_translation("ai4bharat/IN22-Gen", "in22_gen", lang, limit),
    "in22_conv": lambda lang, limit: _normalize_translation("ai4bharat/IN22-Conv", "in22_conv", lang, limit),
    "xorqa_in": lambda lang, limit: _normalize_xorqa_in(lang, limit),
    "crosssum_in": lambda lang, limit: _normalize_crosssum_in(lang, limit),
    "belebele": lambda lang, limit: _normalize_belebele(lang, limit),
}


def _clean_eval():
    try:
        import clean_eval
        return clean_eval
    except ImportError:
        from repaired_opd_score import clean_eval
        return clean_eval


_SCORER_CACHE: dict[str, Any] = {}


def _fallback_math_scorer():
    def score(text: str, row: dict[str, Any]) -> dict[str, bool]:
        body = _strip_think(text)
        boxed = re.findall(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", body)
        pred = (boxed[-1] if boxed else body).strip()
        gold = str(row["answer"]).strip()
        return {"correct": pred.replace(" ", "") == gold.replace(" ", "")}
    return score


def _get_scorer(name: str):
    if name not in _SCORER_CACHE:
        ce = _clean_eval()
        if name == "gsm8k":
            _SCORER_CACHE[name] = ce.make_gsm_scorer()
        elif name == "math":
            try:
                _SCORER_CACHE[name] = ce.make_math_scorer()
            except ImportError:
                _SCORER_CACHE[name] = _fallback_math_scorer()
        elif name == "ifeval":
            _SCORER_CACHE[name] = ce.make_ifeval_scorer()
        else:
            raise ValueError(f"unknown scorer: {name}")
    return _SCORER_CACHE[name]


def _pred_multi_letters(text: str, n_opts: int = 4) -> str | None:
    body = _strip_think(text)
    valid = set(LETTERS[:n_opts])
    boxed = re.findall(r"\\boxed\{([^}]+)\}", body)
    target = boxed[-1] if boxed else body.splitlines()[-1] if body.splitlines() else ""
    letters = sorted({ch.upper() for ch in target if ch.upper() in valid})
    return "".join(letters) if letters else None


def _token_f1(pred: str, gold: str) -> float:
    """SQuAD-style token F1 for extractive QA."""
    from collections import Counter

    def norm(s: str) -> list[str]:
        s = s.lower()
        s = re.sub(r"[^\w\s]", " ", s)
        return s.split()

    p = norm(pred)
    g = norm(gold)
    if not p or not g:
        return 0.0
    common = Counter(p) & Counter(g)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(p)
    recall = num_same / len(g)
    return 2 * precision * recall / (precision + recall)


def score_item(row: dict[str, Any], text: str) -> dict[str, Any]:
    """Score a single normalized row deterministically from raw generation text."""
    kind = row["kind"]
    if kind == "mcq":
        pred = _pred_letter(text, int(row.get("n_opts", 4)))
        return {"correct": bool(pred == row["gold"]), "pred": pred}
    if kind == "mcq_multi":
        pred = _pred_multi_letters(text, int(row.get("n_opts", 4)))
        return {"correct": bool(pred == row["gold"]), "pred": pred}
    if kind == "gsm8k":
        res = _get_scorer("gsm8k")(text, {"answer": f"#### {row['gold']}"})
        return {"correct": bool(res["correct"])}
    if kind == "math":
        res = _get_scorer("math")(text, {"answer": row["gold"]})
        return {"correct": bool(res["correct"])}
    if kind == "ifeval":
        res = _get_scorer("ifeval")(text, row)
        return {"correct": bool(res["strict"]), "strict": bool(res["strict"]), "loose": bool(res["loose"])}
    if kind == "code":
        code = extract_python_code(text)
        ok = run_python_tests(f"{code}\n\n{row['tests']}") if code else False
        return {"correct": ok, "has_code": bool(code)}
    if kind == "translation":
        hyp = _strip_think(text)
        return {"correct": bool(hyp), "hyp": hyp, "gold": row["gold"]}
    if kind == "qa":
        body = _strip_think(text)
        f1 = _token_f1(body, row["gold"])
        return {"correct": f1 >= 0.5, "f1": round(f1, 4), "hyp": body, "gold": row["gold"]}
    if kind == "summarization":
        body = _strip_think(text)
        return {"correct": bool(body), "hyp": body, "gold": row["gold"]}
    raise ValueError(f"unknown kind: {kind}")


def compute_chrf_pp(hyps: list[str], refs: list[str]) -> float | None:
    if not hyps:
        return None
    try:
        import sacrebleu
        return round(float(sacrebleu.corpus_chrf(hyps, [refs], word_order=2).score) / 100.0, 4)
    except Exception:
        return None


def run(
    task: str,
    langs: list[str],
    model_dir: Path,
    out: Path,
    *,
    cap: int,
    limit: int | None = None,
    thinking: bool = True,
) -> dict[str, Any]:
    if task not in TASK_LOADERS:
        raise ValueError(f"unsupported task {task}; external-only={sorted(EXTERNAL_ONLY_TASKS)}")

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    config = {
        k: v
        for k, v in json.loads((WORK / "engine_config.json").read_text()).items()
        if v is not None
    }
    context = int(config["max_model_len"])
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    llm = LLM(model=str(model_dir), dtype="bfloat16", trust_remote_code=True, **config)

    all_items: list[dict[str, Any]] = []
    cells: dict[str, Any] = {}

    for code in langs:
        rows = TASK_LOADERS[task](code, limit)
        prompts = []
        for row in rows:
            rendered = tokenizer.apply_chat_template(
                [{"role": "user", "content": row["prompt"]}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=thinking,
                **({"reasoning_effort": "high"} if thinking else {}),
            )
            prompts.append(tokenizer(rendered, add_special_tokens=False)["input_ids"])
        caps = [max(1, min(cap, context - len(ids) - 1)) for ids in prompts]
        outputs = llm.generate(
            [TokensPrompt(prompt_token_ids=ids) for ids in prompts],
            [SamplingParams(temperature=0, max_tokens=c, seed=i) for i, c in enumerate(caps)],
            use_tqdm=True,
        )

        group = []
        for i, (row, output) in enumerate(zip(rows, outputs)):
            piece = output.outputs[0]
            text = piece.text
            finished = piece.finish_reason == "stop"
            scored = score_item(row, text)
            item = {
                "task": task,
                "lang": code,
                "row_id": row["row_id"],
                "sample_id": 0,
                "text": text,
                "token_ids": list(piece.token_ids),
                "raw": {"correct": bool(scored["correct"]), **scored},
                "stop_gated": {"correct": bool(scored["correct"]) and finished},
                "finished": finished,
                "finish_reason": piece.finish_reason,
                "eos_emitted": bool(piece.token_ids and piece.token_ids[-1] == tokenizer.eos_token_id),
                "natural_closed": "</think>" in text,
                "capped": len(piece.token_ids) >= caps[i],
                "effective_cap": caps[i],
                "generated_tokens": len(piece.token_ids),
            }
            group.append(item)
            all_items.append(item)

        cell: dict[str, Any] = {
            "n": len(group),
            "raw_correct": round(sum(x["raw"]["correct"] for x in group) / len(group), 4),
            "stop_gated_correct": round(sum(x["stop_gated"]["correct"] for x in group) / len(group), 4),
            "finished": round(sum(x["finished"] for x in group) / len(group), 4),
            "closed": round(sum(x["natural_closed"] for x in group) / len(group), 4),
            "capped": round(sum(x["capped"] for x in group) / len(group), 4),
        }
        if rows and rows[0]["kind"] in ("translation", "summarization"):
            hyps_raw = [x["raw"].get("hyp", "") for x in group]
            refs = [x["raw"].get("gold", "") for x in group]
            chrf_raw = compute_chrf_pp(hyps_raw, refs)
            hyps_sg = [x["raw"].get("hyp", "") if x["finished"] else "" for x in group]
            chrf_sg = compute_chrf_pp(hyps_sg, refs)
            if chrf_raw is not None:
                cell["raw_chrf_pp"] = chrf_raw
                cell["stop_gated_chrf_pp"] = chrf_sg
        cells[code] = cell

    summary = {
        "task": task,
        "protocol": "unassisted_indic_suite_v1",
        "langs": langs,
        "n": len(all_items),
        "raw_correct": round(sum(x["raw"]["correct"] for x in all_items) / len(all_items), 4),
        "stop_gated_correct": round(sum(x["stop_gated"]["correct"] for x in all_items) / len(all_items), 4),
        "finished": round(sum(x["finished"] for x in all_items) / len(all_items), 4),
        "closed": round(sum(x["natural_closed"] for x in all_items) / len(all_items), 4),
        "capped": round(sum(x["capped"] for x in all_items) / len(all_items), 4),
        "cells": cells,
        "model": os.environ.get("EVAL_MODEL_S3"),
        "model_sha256": os.environ.get("EVAL_MODEL_SHA256"),
        "cap": cap,
        "context": context,
        "thinking": thinking,
    }
    out.mkdir(parents=True, exist_ok=True)
    blob = json.dumps({"summary": summary, "items": all_items}, ensure_ascii=False, separators=(",", ":"))
    tmp = out / "final.json.tmp"
    tmp.write_text(blob)
    tmp.replace(out / "final.json")
    return summary
