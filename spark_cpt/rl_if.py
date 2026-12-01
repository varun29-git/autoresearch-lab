"""Instruction-following RL pool and its checker (RL_PLAN §3b).

Prompts are ``allenai/IF_multi_constraints_upto5`` (ODC-BY, 95K single-turn prompts with one to
five verifiable constraints each, IFEval's and IFBench's training constraint types). The check is
AllenAI's ``IFEvalG`` registry from open-instruct (Apache-2.0), loaded from ``IFEVALG_ROOT`` or the
path; the reward is the share of a prompt's constraints the answer follows, on the text after
``</think>``, as in open-instruct's IFEval verifier. Held-out accuracy is prompt-level strict.

Kept: English and the seven Indic languages (langdetect on the user turn); a response-language
constraint outside those languages drops the prompt. Prompts are 13-gram decontaminated against the
IFEval and IFBench test prompts. Thinking mode is one third each of off, low and high by id hash,
rendered with the stock chat template through ``sft_render.Renderer`` exactly as SFT rendered a
single user turn; ``--verify`` re-renders single-turn prompts from the selected SFT pools and
refuses to write if the tokens differ. Caps: off 2048, low 3072, high 4096. Decontamination compares
the task text (the user turn without its own constraint sentences, which reuse IFEval's templates).

    rl_if.py build --data PARQUET --template JINJA --tokenizer JSON --out DIR \
        --ifeval JSONL --ifbench PARQUET [--verify SELECTED_TRAIN_JSONL]
"""
from __future__ import annotations

import argparse
import ast
import base64
from collections import Counter
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import sys

import numpy as np

from spark_cpt.rl_extract import grams
from spark_cpt.rl_select import prompt_ids, unit_hash

LANGS = ("en", "hi", "bn", "ta", "te", "kn", "mr", "gu")
CAP = {"off": 2048, "low": 3072, "high": 4096}
MAX_PROMPT = 4096
HELDOUT = 200
TRAIN = 24000
SOURCE = "if_multi_upto5"
SINGLE_TURN = re.compile(
    r"^<｜start▁of▁sentence｜><\|System\|>\nyou are a helpful assistant\.(?:\n`thinking_effort`[^\n]*\n"
    r"Now the system is invoked with `thinking_effort=(low|high)`\.)?<｜end▁of▁sentence｜>"
    r"<｜start▁of▁sentence｜><\|User\|>(.*)<｜end▁of▁sentence｜><｜start▁of▁sentence｜><\|Bot\|>(<think>|</think>)$",
    re.S)


@lru_cache(maxsize=1)
def registry():
    root = os.environ.get("IFEVALG_ROOT")
    if root and root not in sys.path:
        sys.path.insert(0, root)
    from open_instruct.IFEvalG import instructions_registry
    return instructions_registry.INSTRUCTION_DICT


def if_reward(prompt, text, instruction_ids, kwargs):
    """Share of the constraints that the answer (text after ``</think>``) follows."""
    from spark_cpt.rl_rewards import answer_text
    answer = answer_text(text).strip()
    if not answer or not instruction_ids:
        return 0.0
    table, followed = registry(), 0
    for instruction_id, raw in zip(instruction_ids, kwargs):
        checker = table[instruction_id](instruction_id)
        checker.build_description(**{k: v for k, v in (raw or {}).items() if v is not None})
        arguments = checker.get_instruction_args()
        if arguments and "prompt" in arguments:
            checker.build_description(prompt=prompt)
        try:
            followed += bool(checker.check_following(answer))
        except Exception:
            pass
    return followed / len(instruction_ids)


def constraints(raw):
    value = ast.literal_eval(raw) if isinstance(raw, str) else raw
    value = value[0] if isinstance(value, list) else value
    return list(value["instruction_id"]), [dict(k) if k else {} for k in value["kwargs"]]


def mode_of(key):
    h = unit_hash("mode:" + key)
    return "off" if h < 1 / 3 else "low" if h < 2 / 3 else "high"


def render_ids(renderer, user, mode):
    text = renderer.text([{"role": "user", "content": user}], None, mode != "off", True,
                         None if mode == "off" else mode)
    return renderer.tokenizer.encode(text, add_special_tokens=False).ids


def verify(renderer, selected_path, limit=400):
    """(checked, matched): single-turn selected SFT prompts re-rendered from their user text."""
    checked = matched = 0
    for line in open(selected_path):
        item = json.loads(line)
        if item["pool"] not in ("math", "science") or item.get("tools"):
            continue
        ids = prompt_ids(item)
        found = SINGLE_TURN.match(renderer.tokenizer.decode(ids, skip_special_tokens=False))
        if not found or "<|" in found.group(2):
            continue
        mode = found.group(1) or ("off" if found.group(3) == "</think>" else None)
        if mode is None:
            continue
        checked += 1
        matched += render_ids(renderer, found.group(2), mode) == ids
        if checked >= limit:
            break
    return checked, matched


def task_text(user, constraint_text):
    """The user turn without its constraint sentences: IFEval's instruction templates recur in every
    IF training set, so only the task itself is compared with the benchmark prompts."""
    for sentence in (constraint_text or "").split("\t"):
        if sentence.strip():
            user = user.replace(sentence.strip(), " ")
    return user


def benchmark_prompts(path):
    if str(path).endswith(".parquet"):
        import pyarrow.parquet as pq
        return [row["prompt"] for row in pq.read_table(path, columns=["prompt"]).to_pylist()]
    return [json.loads(line)["prompt"] for line in open(path) if line.strip()]


def benchmark_grams(ifeval_path, ifbench_path):
    banned = set()
    for prompt in benchmark_prompts(ifeval_path):
        banned.update(hash(g) for g in grams(prompt))
    for prompt in benchmark_prompts(ifbench_path):
        banned.update(hash(g) for g in grams(prompt))
    return banned


def build(a):
    import langdetect
    import pyarrow.parquet as pq
    from spark_cpt.sft_render import Renderer
    from spark_cpt.target_language import target_language
    langdetect.DetectorFactory.seed = 0
    renderer = Renderer(a.template, a.tokenizer, MAX_PROMPT)
    checked = matched = 0
    if a.verify:
        checked, matched = verify(renderer, a.verify)
        print(json.dumps({"render_check": {"checked": checked, "matched": matched}}), flush=True)
        if checked < 50 or matched < checked:
            raise SystemExit("re-rendered SFT prompts differ from the packed ones; refusing to write")
    banned = benchmark_grams(a.ifeval, a.ifbench)
    table = registry()
    kept, dropped, languages, counts = [], Counter(), Counter(), Counter()
    for row in pq.read_table(a.data, columns=["key", "messages", "ground_truth", "constraint"]).to_pylist():
        messages = row["messages"]
        if len(messages) != 1 or messages[0]["role"] != "user":
            dropped["not_single_user_turn"] += 1; continue
        user = messages[0]["content"]
        ids, kwargs = constraints(row["ground_truth"])
        if any(i not in table for i in ids):
            dropped["unknown_constraint"] += 1; continue
        if renderer.forged(user):
            dropped["special_token_in_text"] += 1; continue
        try:
            lang = langdetect.detect(user)
        except Exception:
            dropped["no_language"] += 1; continue
        if lang not in LANGS:
            dropped["other_language"] += 1; continue
        requested = [k.get("language") for i, k in zip(ids, kwargs) if i == "language:response_language"]
        if any(r not in LANGS for r in requested):
            dropped["response_language_not_served"] += 1; continue
        if any(hash(g) in banned for g in grams(task_text(user, row.get("constraint")))):
            dropped["contaminated"] += 1; continue
        try:
            _, target = target_language(messages, lang)
        except Exception:
            target = lang
        target = requested[-1] if requested else (target or lang)
        kept.append((unit_hash(row["key"]), row["key"], user, lang, target, ids, kwargs))
    kept.sort()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    written = {"train": 0, "heldout": 0}
    with (out / "train.jsonl").open("w") as train, (out / "heldout.jsonl").open("w") as held:
        for _, key, user, lang, target, ids, kwargs in kept:
            if written["train"] >= TRAIN:
                break
            mode = mode_of(key)
            prompt = render_ids(renderer, user, mode)
            if len(prompt) > MAX_PROMPT:
                dropped["long_prompt"] += 1; continue
            item = {"id": f"{SOURCE}/{key}", "pool": "instructions", "lang": lang, "target": target,
                    "source": SOURCE, "mode": mode, "check": "ifeval_g",
                    "gold": {"instruction_id_list": ids, "kwargs": kwargs}, "user": user, "teacher_tokens": 0,
                    "cap": CAP[mode], "prompt_tokens": len(prompt),
                    "prompt": base64.b64encode(np.asarray(prompt, dtype="<u2").tobytes()).decode()}
            split = "heldout" if written["heldout"] < HELDOUT else "train"
            (held if split == "heldout" else train).write(json.dumps(item, ensure_ascii=False) + "\n")
            written[split] += 1
            if split == "train":
                languages[lang] += 1; counts[f"{mode}/{len(ids)}"] += 1
    manifest = {"source": "allenai/IF_multi_constraints_upto5", "checker": "open-instruct IFEvalG",
                "written": written, "languages": dict(languages), "mode/constraints": dict(sorted(counts.items())),
                "dropped": dict(dropped), "eligible": len(kept), "caps": CAP,
                "render_check": {"checked": checked, "matched": matched},
                "decontamination": "13-gram overlap of the task text with the IFEval and IFBench test prompts"}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    print(json.dumps(manifest, indent=1, ensure_ascii=False), flush=True)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["build"])
    p.add_argument("--data", required=True); p.add_argument("--template", required=True)
    p.add_argument("--tokenizer", required=True); p.add_argument("--out", required=True)
    p.add_argument("--ifeval", required=True); p.add_argument("--ifbench", required=True)
    p.add_argument("--verify")
    build(p.parse_args(argv))


if __name__ == "__main__":
    main()
