"""Clean selected RL pools before training (RL data v4).

Reads selected item files (``rl_select``, ``rl_if``, ``rl_knowledge``, ``rl_code``, ``rl_mathx`` output)
and writes one train and one held-out file. In order:

1. Gold checks. Math golds must be one checkable answer (``rl_extract.math_gold``). A tool or customer
   gold must call only offered tools, pass every required argument and no argument the schema lacks.
2. Decontamination: a 13-gram of the user text shared with any scored benchmark (the Indic parquet sets
   under ``--bench-indic`` and the English sets fetched by ``rl_bench`` into ``--bench-text``). A
   benchmark 13-gram in TEMPLATE_ROWS or more input rows is shared template wording and is ignored.
   Real copied problems show up once or a handful of times; IFEval's constraint sentences, and runs of
   consecutive integers inside code problems, recur in the tens or hundreds.
3. Duplicates. Exact: the same normalized user text in a pool (tool and customer rows: the same whole
   prompt). Near: MinHash over word 5-grams, estimated Jaccard at least NEAR. Held-out rows are read
   first, so a train row that copies a held-out row is the one dropped.
4. Difficulty (``--passrates``, records from ``rl_score --samples``): rows the policy solves every time
   teach nothing; rows it never solves are dropped too unless a ``--teacher-passrates`` record shows the
   gold is reachable. Held-out rows are not filtered by difficulty.

    rl_curate.py --train A,B --heldout A,B --tokenizer JSON --bench-indic DIR --bench-text DIR --out DIR
        [--passrates FILES] [--teacher-passrates FILES]
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from spark_cpt.rl_extract import ROLE, grams, math_gold

SPECIAL = re.compile(r"<｜[^｜]*｜>")
NEAR = 0.8
SHINGLE = 5
PERMS = 64
BANDS = 16
WHOLE_PROMPT_POOLS = ("tools", "customer")
TEMPLATE_ROWS = 15
WORDS = re.compile(r"\w+", re.U)


def user_text(text):
    """The user turns of a decoded prompt, joined."""
    marks = list(ROLE.finditer(text))
    parts = []
    for i, mark in enumerate(marks):
        if mark.group(1) == "User":
            end = marks[i + 1].start() if i + 1 < len(marks) else len(text)
            parts.append(SPECIAL.sub("", text[mark.end():end]).strip())
    return "\n".join(parts)


def normalized(text):
    return " ".join(text.casefold().split())


def tool_schema(spec):
    fn = spec.get("function") or spec
    params = fn.get("parameters") or {}
    return fn.get("name"), set((params.get("properties") or {})), set(params.get("required") or [])


def tool_gold_problem(item):
    """Why a tool gold disagrees with its own tool list, or None."""
    specs = {}
    for spec in item.get("tools") or []:
        name, props, required = tool_schema(spec)
        if name:
            specs[name] = (props, required)
    for call in item["gold"]:
        name, args = call["name"], call.get("arguments") or {}
        if specs and name not in specs:
            return "gold_tool_not_offered"
        if name in specs:
            props, required = specs[name]
            if not required <= set(args):
                return "gold_missing_required"
            if props and not set(args) <= props:
                return "gold_unknown_argument"
    return None


def gold_problem(item):
    if item["check"] == "math":
        return None if math_gold("\\boxed{" + str(item["gold"]) + "}") else "math_gold_uncheckable"
    if item["check"] == "tool_calls":
        return tool_gold_problem(item)
    return None


class MinHash:
    def __init__(self, seed=0):
        rng = np.random.default_rng(seed)
        self.a = rng.integers(1, 2 ** 63 - 1, PERMS, dtype=np.uint64) | np.uint64(1)
        self.b = rng.integers(0, 2 ** 63 - 1, PERMS, dtype=np.uint64)
        self.buckets = [dict() for _ in range(BANDS)]
        self.signatures = {}

    def signature(self, text):
        words = WORDS.findall(text.casefold())
        shingles = {" ".join(words[i:i + SHINGLE]) for i in range(max(1, len(words) - SHINGLE + 1))}
        x = np.array([int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "little")
                      for s in shingles], dtype=np.uint64)
        with np.errstate(over="ignore"):
            return (x[:, None] * self.a[None, :] + self.b[None, :]).min(axis=0)

    def near(self, key, text):
        """The kept key this text nearly duplicates, or None (then the text is indexed under ``key``)."""
        sig = self.signature(text)
        rows = PERMS // BANDS
        seen = set()
        for band in range(BANDS):
            for other in self.buckets[band].get(sig[band * rows:(band + 1) * rows].tobytes(), ()):
                if other not in seen:
                    seen.add(other)
                    if float(np.mean(self.signatures[other] == sig)) >= NEAR:
                        return other
        self.signatures[key] = sig
        for band in range(BANDS):
            self.buckets[band].setdefault(sig[band * rows:(band + 1) * rows].tobytes(), []).append(key)
        return None


def bench_text_grams(root):
    """Hashed 13-grams of every text line in ``root``/*.jsonl (``rl_bench`` output) and the set names."""
    banned, used = set(), []
    for path in sorted(Path(root).glob("*.jsonl")):
        for line in open(path):
            for text in json.loads(line)["texts"]:
                banned.update(hash(g) for g in grams(text))
        used.append(path.stem)
    return banned, used


def load_passrates(paths):
    rates = {}
    for path in [p for p in str(paths or "").split(",") if p]:
        for line in open(path):
            r = json.loads(line)
            if "passes" in r:
                rates[r["id"]] = (r["passes"], r["samples"])
    return rates


def difficulty_problem(item, policy, teacher):
    if item["id"] not in policy:
        return None
    passes, n = policy[item["id"]]
    if passes >= n:
        return "always_solved"
    if passes == 0 and teacher.get(item["id"], (0, 1))[0] == 0:
        return "never_solved"
    return None


def read(paths):
    for path in [p for p in str(paths).split(",") if p]:
        for line in open(path):
            if line.strip():
                yield json.loads(line)


def curate_items(splits, decode, banned, out, policy=None, teacher=None, template_rows=TEMPLATE_ROWS):
    """Write the kept rows of each (split, items) to ``out``/split.jsonl; return the counts. ``decode`` maps
    an item to its decoded prompt text; ``banned`` holds hashed benchmark 13-grams. A benchmark 13-gram
    found in at least ``template_rows`` input rows is template wording, not a leaked problem."""
    policy, teacher = policy or {}, teacher or {}
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    splits = [(split, list(items)) for split, items in splits]
    texts, rows_with = {}, Counter()
    for _, items in splits:
        for item in items:
            prompt = decode(item)
            text = item.get("user") or user_text(prompt)
            shared = {h for h in map(hash, grams(text)) if h in banned}
            key = normalized(prompt if item["pool"] in WHOLE_PROMPT_POOLS else text)
            texts[id(item)] = (text, hashlib.sha256(key.encode()).digest(), shared)
            rows_with.update(shared)
    template = {h for h, n in rows_with.items() if n >= template_rows}
    exact, minhash = defaultdict(set), defaultdict(MinHash)
    dropped, kept, letters = Counter(), Counter(), defaultdict(Counter)
    ids = set()
    for split, items in splits:
        with (out / f"{split}.jsonl").open("w") as sink:
            for item in items:
                pool = item["pool"]

                def drop(reason):
                    dropped[f"{split}/{pool}/{reason}"] += 1
                if item["id"] in ids:
                    drop("same_id"); continue
                problem = gold_problem(item)
                if problem:
                    drop(problem); continue
                text, digest, shared = texts[id(item)]
                if shared - template:
                    drop("contaminated"); continue
                if digest in exact[pool]:
                    drop("duplicate"); continue
                if pool not in WHOLE_PROMPT_POOLS and len(WORDS.findall(text)) >= 2 * SHINGLE \
                        and minhash[pool].near(item["id"], text) is not None:
                    drop("near_duplicate"); continue
                exact[pool].add(digest)
                if split == "train":
                    problem = difficulty_problem(item, policy, teacher)
                    if problem:
                        drop(problem); continue
                ids.add(item["id"])
                sink.write(json.dumps(item, ensure_ascii=False) + "\n")
                kept[f"{split}/{pool}/{item['lang']}"] += 1
                if item["check"] == "letter":
                    letters[split][item["gold"]] += 1
    return {"kept": dict(sorted(kept.items())), "dropped": dict(sorted(dropped.items())),
            "science_gold_letters": {k: dict(sorted(v.items())) for k, v in letters.items()},
            "difficulty": {"policy_records": len(policy), "teacher_records": len(teacher)},
            "template_grams": {"min_rows": template_rows, "ignored": len(template)},
            "near_duplicate": {"jaccard": NEAR, "shingle_words": SHINGLE, "permutations": PERMS, "bands": BANDS}}


def curate(a):
    from tokenizers import Tokenizer
    from spark_cpt.rl_select import benchmark_grams, prompt_ids
    tok = Tokenizer.from_file(a.tokenizer)
    banned, used = benchmark_grams(a.bench_indic) if a.bench_indic else (set(), [])
    if a.bench_text:
        more, names = bench_text_grams(a.bench_text)
        banned |= more; used += names
    if len(banned) < 10000:
        raise SystemExit("benchmark grams missing; refusing to curate without decontamination")
    decode = lambda item: tok.decode(prompt_ids(item), skip_special_tokens=False)
    manifest = curate_items((("heldout", read(a.heldout)), ("train", read(a.train))), decode, banned, a.out,
                            load_passrates(a.passrates), load_passrates(a.teacher_passrates))
    fetched = Path(a.bench_text or "") / "fetched.json"
    manifest["decontamination"] = {"benchmarks": used, "grams": len(banned),
                                   "fetch_report": json.loads(fetched.read_text()) if a.bench_text and fetched.exists() else None}
    manifest["inputs"] = {"train": a.train, "heldout": a.heldout, "passrates": a.passrates,
                          "teacher_passrates": a.teacher_passrates}
    (Path(a.out) / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    print(json.dumps(manifest, indent=1, ensure_ascii=False), flush=True)
    return manifest


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--train", required=True); p.add_argument("--heldout", required=True)
    p.add_argument("--tokenizer", required=True); p.add_argument("--out", required=True)
    p.add_argument("--bench-indic"); p.add_argument("--bench-text")
    p.add_argument("--passrates"); p.add_argument("--teacher-passrates")
    curate(p.parse_args(argv))


if __name__ == "__main__":
    main()
