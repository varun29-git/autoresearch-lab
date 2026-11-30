"""Verified math the SFT model has not trained on, for RL data v4 (``Skywork/Skywork-OR1-RL-Data`` math).

Skywork-OR1's math split (NuminaMath-1.5, DeepScaleR, STILL-3, Omni-MATH, AIME before 2024) carries a
rule-checkable ground truth and, per problem, how many of 16 samples three DeepSeek-R1-Distill-Qwen models
(1.5B, 7B, 32B) got wrong. A problem is kept when:

- its ground truth is one checkable answer (``rl_extract.math_gold``) and it is not multiple choice
  (option letters make the answer guessable) or a proof;
- it shares no 13-gram with a scored benchmark (``rl_select.benchmark_grams`` and ``rl_curate`` text sets);
- the SFT model has not trained on it: no exact normalized match and fewer than SEEN_HITS sampled 13-grams
  shared with any SFT math prompt (English Nemotron math records and the 32K stage's long-math rows);
- the 1.5B distill solves it at least once in 16 and not every model solves it every time.

Rows are taken in hash order up to ``--want`` plus HELDOUT held-out rows; difficulty counts ride along so
the policy pass-rate filter (``rl_score --samples``, ``rl_curate --passrates``) can be checked against them.
Thinking: high for two thirds of rows, low for the rest; caps 8192 and 4096.

    rl_mathx.py --raw PARQUET --records DIR --longmath DIR --template JINJA --tokenizer JSON \
        --bench-indic DIR --bench-text DIR --out DIR [--want N]
"""
from __future__ import annotations

import argparse
import base64
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from spark_cpt.rl_extract import grams, math_gold

INSTRUCTION = "Solve the following math problem. Make sure to put the answer (and only answer) inside \\boxed{}.\n\n"
OPTION = re.compile(r"\(\s*[A-Ea-e]\s*\)|\\textbf\s*\{\s*\(?[A-E]\)?|^\s*[A-E][.)]\s", re.M)
PROOF = re.compile(r"\b(?:prove|show that|demonstrate that)\b", re.I)
SEEN_SAMPLE = 4
SEEN_HITS = 3
CAP = {"high": 8192, "low": 4096}
HELDOUT = 200
MAX_PROMPT = 2048
SMALL = "DeepSeek-R1-Distill-Qwen-1.5B"


def stable(text):
    return int.from_bytes(hashlib.blake2b(text.encode(), digest_size=8).digest(), "little")


def sampled_grams(text):
    return {h for h in (stable(" ".join(g)) for g in grams(text)) if h % SEEN_SAMPLE == 0}


def normalized(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


class Seen:
    """Sampled 13-grams and exact normalized texts of the problems SFT trained on."""

    def __init__(self):
        self.grams, self.exact, self.problems = set(), set(), 0

    def add(self, text):
        self.problems += 1
        self.exact.add(stable(normalized(text)))
        self.grams |= sampled_grams(text)

    def __contains__(self, text):
        if stable(normalized(text)) in self.exact:
            return True
        return sum(g in self.grams for g in sampled_grams(text)) >= SEEN_HITS


def strip_instruction(text):
    return text.split("\\boxed{}.", 1)[-1].strip() if "\\boxed{}" in text[:200] else text.strip()


def seen_from_records(seen, root):
    for path in sorted(Path(root).glob("en_math2*.jsonl")) + sorted(Path(root).glob("en_ptmath*.jsonl")):
        for line in open(path):
            turns = json.loads(line)["turns"]
            user = next((t["content"] for t in turns if t["role"] == "user"), None)
            if user:
                seen.add(strip_instruction(user))


def seen_from_longmath(seen, root, tok):
    from spark_cpt.rl_curate import user_text
    rows = Path(root) / "rows"
    ids = np.memmap(rows / "ids.u16", dtype="<u2", mode="r")
    for line in open(rows / "index.jsonl"):
        r = json.loads(line)
        prompt = ids[r["o"]:r["o"] + r["spans"][0][0]].tolist()
        seen.add(strip_instruction(user_text(tok.decode(prompt, skip_special_tokens=False))))


def problem_of(row):
    return next(m["content"] for m in row["prompt"] if m["role"] == "user").strip()


def gold_of(row):
    truth = row["reward_model"]["ground_truth"]
    answers = json.loads(truth) if isinstance(truth, str) and truth.startswith("[") else [truth]
    golds = {math_gold("\\boxed{" + str(a) + "}") for a in answers}
    golds.discard(None)
    return golds.pop() if len(golds) == 1 else None


def why_not(row, banned, seen):
    problem = problem_of(row)
    if len(OPTION.findall(problem)) >= 3:
        return "multiple_choice"
    if PROOF.search(problem):
        return "proof"
    if gold_of(row) is None:
        return "gold_uncheckable"
    misses = (row.get("extra_info") or {}).get("model_difficulty") or {}
    if misses.get(SMALL, 0) >= 16:
        return "small_model_never_solves"
    if misses and all(v == 0 for v in misses.values()):
        return "every_model_always_solves"
    if any(hash(g) in banned for g in grams(problem)):
        return "contaminated"
    if problem in seen:
        return "seen_in_sft"
    return None


def build(a):
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer
    from spark_cpt.rl_curate import bench_text_grams
    from spark_cpt.rl_if import render_ids
    from spark_cpt.rl_select import benchmark_grams, unit_hash
    from spark_cpt.sft_render import Renderer
    tok = Tokenizer.from_file(a.tokenizer)
    renderer = Renderer(a.template, a.tokenizer, MAX_PROMPT)
    banned, used = benchmark_grams(a.bench_indic)
    more, names = bench_text_grams(a.bench_text)
    banned |= more; used += names
    if len(banned) < 10000:
        raise SystemExit("benchmark grams missing; refusing to build without decontamination")
    seen = Seen()
    seen_from_records(seen, a.records)
    seen_from_longmath(seen, a.longmath, tok)
    print(json.dumps({"sft_problems": seen.problems, "sampled_grams": len(seen.grams)}), flush=True)
    rows = pq.read_table(a.raw).to_pylist()
    rows.sort(key=lambda r: unit_hash("mathx:" + problem_of(r)))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    dropped, written, buckets, sources = Counter(), Counter(), Counter(), Counter()
    exact = set()
    with (out / "train.jsonl").open("w") as train, (out / "heldout.jsonl").open("w") as held:
        for row in rows:
            if written["train"] >= a.want and written["heldout"] >= HELDOUT:
                break
            reason = why_not(row, banned, seen)
            problem = problem_of(row)
            key = stable(normalized(problem))
            if reason is None and key in exact:
                reason = "duplicate"
            if reason is None and renderer.forged(problem):
                reason = "special_token_in_text"
            if reason:
                dropped[reason] += 1; continue
            exact.add(key)
            mode = "high" if unit_hash("mode:" + problem) < 2 / 3 else "low"
            prompt = render_ids(renderer, INSTRUCTION + problem, mode)
            if len(prompt) > MAX_PROMPT:
                dropped["long_prompt"] += 1; continue
            split = "heldout" if written["heldout"] < HELDOUT else "train"
            misses = (row.get("extra_info") or {}).get("model_difficulty") or {}
            source = "skywork_" + row["data_source"].replace("train-math-", "")
            item = {"id": f"{source}/{row['extra_info']['index']}", "pool": "math", "lang": "en", "target": "en",
                    "source": source, "mode": mode,
                    "check": "math", "gold": gold_of(row), "difficulty": misses, "teacher_tokens": 0,
                    "cap": CAP[mode], "prompt_tokens": len(prompt),
                    "prompt": base64.b64encode(np.asarray(prompt, dtype="<u2").tobytes()).decode()}
            (held if split == "heldout" else train).write(json.dumps(item, ensure_ascii=False) + "\n")
            written[split] += 1
            if split == "train":
                buckets[f"small_misses_{misses.get(SMALL, -1) // 4 * 4}"] += 1
                sources[item["source"]] += 1
    manifest = {"source": "Skywork/Skywork-OR1-RL-Data math", "written": dict(written), "dropped": dict(dropped),
                "small_model_miss_buckets": dict(sorted(buckets.items())), "sources": dict(sources.most_common()),
                "sft_problems_checked": seen.problems, "caps": CAP,
                "decontamination": {"benchmarks": used, "grams": len(banned)}}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    print(json.dumps(manifest, indent=1, ensure_ascii=False), flush=True)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--raw", required=True); p.add_argument("--records", required=True)
    p.add_argument("--longmath", required=True); p.add_argument("--template", required=True)
    p.add_argument("--tokenizer", required=True); p.add_argument("--bench-indic", required=True)
    p.add_argument("--bench-text", required=True); p.add_argument("--out", required=True)
    p.add_argument("--want", type=int, default=24000)
    build(p.parse_args(argv))


if __name__ == "__main__":
    main()
