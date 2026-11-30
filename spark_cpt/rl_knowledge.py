"""Indic reading and knowledge RL pool with a short-answer check (RL_PLAN §3, reading/knowledge specialist).

Reading: ``l3cube-pune/indic-squad`` (CC-BY-4.0, SQuAD translated into hi, bn, ta, te, kn, mr, gu with
spans realigned). Unanswerable questions, answers that do not occur in their passage, and answers that
fail their own language gate are dropped. Knowledge: ``mandarjoshi/trivia_qa`` rc.nocontext (English,
with answer aliases), no passage. Train rows come from the train splits, held-out rows from the
validation splits. Passages and questions are 13-gram decontaminated against the scored benchmarks
(``rl_select.benchmark_grams``: MILU, IndicMMLU-Pro, Belebele / FLORES, ARC, GSM8K, MMLU Indic).

Reward (``short_answer``): the best token F1 between the answer (text after ``</think>``, first line,
lowercased, punctuation and English articles removed) and any gold answer. Correct means F1 = 1.
Closed-book (TriviaQA) answers score three ways instead (``closed_book_reward``): 1 for an exact match,
0 for an explicit "I don't know" (``abstained``), ``WRONG`` for anything else, partial matches and empty
answers included. Partial credit and a free wrong guess both teach guessing (Reinforced Hesitation,
arXiv 2511.11500). Reading answers are in their passage and keep partial credit.
Thinking modes: half off, half low by id hash. Caps: off 1024, low 2048.

    rl_knowledge.py build --raw DIR --template JINJA --tokenizer JSON --bench DIR --out DIR
"""
from __future__ import annotations

import argparse
import base64
from collections import Counter
import json
from pathlib import Path
import re
import unicodedata

import numpy as np

LANGS = {"Hindi": "hi", "Bengali": "bn", "Tamil": "ta", "Telugu": "te", "Kannada": "kn", "Marathi": "mr",
         "Gujarati": "gu"}
PER_LANG = 3000
ENGLISH = 6000
HELDOUT_PER_LANG = 30
CAP = {"off": 1024, "low": 2048}
MAX_PROMPT = 2048
MAX_ANSWER_WORDS = 10
READING = ("{context}\n\nQuestion: {question}\n\n"
           "Answer with the exact words from the passage. Reply with the answer only.")
KNOWLEDGE = "{question}\n\nReply with the answer only: a name, number or short phrase."
ARTICLES = {"a", "an", "the"}
WRONG = -0.5
DONT_KNOW = ("I don't know", "I do not know", "I don't know the answer", "I do not know the answer",
             "I'm not sure", "I am not sure",
             "मुझे नहीं पता", "मुझे पता नहीं", "पता नहीं", "मैं नहीं जानता", "मैं नहीं जानती",
             "আমি জানি না", "জানি না", "আমি নিশ্চিত নই",
             "எனக்குத் தெரியாது", "எனக்கு தெரியாது", "தெரியாது",
             "నాకు తెలియదు", "తెలియదు",
             "मला माहीत नाही", "मला माहित नाही", "मला माहिती नाही", "माहीत नाही", "माहित नाही",
             "મને ખબર નથી", "ખબર નથી", "મને જાણ નથી",
             "ನನಗೆ ಗೊತ್ತಿಲ್ಲ", "ಗೊತ್ತಿಲ್ಲ", "ನನಗೆ ತಿಳಿದಿಲ್ಲ")


def normalize(text):
    text = unicodedata.normalize("NFC", text).lower()
    text = "".join(" " if unicodedata.category(c).startswith("P") else c for c in text)
    return [w for w in text.split() if w not in ARTICLES]


def f1(prediction, gold):
    p, g = normalize(prediction), normalize(gold)
    if not p or not g:
        return float(p == g)
    common = Counter(p) & Counter(g)
    same = sum(common.values())
    if same == 0:
        return 0.0
    precision, recall = same / len(p), same / len(g)
    return 2 * precision * recall / (precision + recall)


def first_line(text):
    from spark_cpt.rl_rewards import answer_text
    return answer_text(text).strip().split("\n", 1)[0].strip()


def short_answer_reward(text, answers):
    answer = first_line(text)
    if not answer:
        return 0.0
    return max((f1(answer, a) for a in answers), default=0.0)


ABSTAIN = {" ".join(normalize(p)) for p in DONT_KNOW}


def abstained(text):
    """True when the answer line is only "I don't know", in English or one of the seven Indic languages.
    A hedge with a guess ("I don't know, maybe Paris") is an answer."""
    return " ".join(normalize(first_line(text))) in ABSTAIN


def closed_book_reward(text, answers):
    if abstained(text):
        return 0.0
    return 1.0 if short_answer_reward(text, answers) >= 1.0 else WRONG


def mode_of(key):
    from spark_cpt.rl_select import unit_hash
    return "off" if unit_hash("mode:" + key) < 0.5 else "low"


def reading_rows(path, lang):
    from spark_cpt.rl_rewards import language_gate
    for r in json.load(open(path)):
        texts = [t.strip() for t in (r.get("answers") or {}).get("text", []) if t and t.strip()]
        texts = [t for t in texts if t in r["context"] and len(t.split()) <= MAX_ANSWER_WORDS
                 and language_gate(t, lang)]
        if not texts:
            continue
        yield r["id"], READING.format(context=r["context"].strip(), question=r["question"].strip()), \
            sorted(set(texts)), r["context"] + " " + r["question"]


def trivia_rows(path):
    import pyarrow.parquet as pq
    for r in pq.read_table(path, columns=["question", "question_id", "answer"]).to_pylist():
        aliases = sorted({a for a in r["answer"]["aliases"] + [r["answer"]["value"]] if a and len(a.split()) <= MAX_ANSWER_WORDS})
        if aliases:
            yield r["question_id"], KNOWLEDGE.format(question=r["question"].strip()), aliases, r["question"]


def build(a):
    from spark_cpt.rl_extract import grams
    from spark_cpt.rl_if import render_ids
    from spark_cpt.rl_select import benchmark_grams, unit_hash
    from spark_cpt.sft_render import Renderer
    renderer = Renderer(a.template, a.tokenizer, MAX_PROMPT)
    banned, used = benchmark_grams(a.bench)
    if len(banned) < 10000:
        raise SystemExit("benchmark grams missing; refusing to build without decontamination")
    raw = Path(a.raw)
    sources = []
    for name, lang in LANGS.items():
        sources.append((lang, "indic_squad", "train", raw / "indic-squad" / name / "train.json", PER_LANG))
        sources.append((lang, "indic_squad", "heldout", raw / "indic-squad" / name / "val.json", HELDOUT_PER_LANG))
    trivia = raw / "trivia_qa" / "rc.nocontext"
    sources.append(("en", "trivia_qa", "train", next(trivia.glob("train-*.parquet")), ENGLISH))
    sources.append(("en", "trivia_qa", "heldout", next(trivia.glob("validation-*.parquet")), HELDOUT_PER_LANG))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    files = {"train": (out / "train.jsonl").open("w"), "heldout": (out / "heldout.jsonl").open("w")}
    written, dropped = Counter(), Counter()
    for lang, source, split, path, want in sources:
        rows = reading_rows(path, lang) if source == "indic_squad" else trivia_rows(path)
        ranked = sorted(rows, key=lambda r: unit_hash(f"{source}/{lang}/{r[0]}"))
        taken = 0
        for key, user, answers, check_text in ranked:
            if taken >= want:
                break
            if renderer.forged(user):
                dropped["special_token_in_text"] += 1; continue
            if any(hash(g) in banned for g in grams(check_text)):
                dropped["contaminated"] += 1; continue
            mode = mode_of(f"{source}/{lang}/{key}")
            prompt = render_ids(renderer, user, mode)
            if len(prompt) > MAX_PROMPT:
                dropped["long_prompt"] += 1; continue
            item = {"id": f"{source}/{lang}/{key}", "pool": "knowledge", "lang": lang, "target": lang,
                    "source": source, "mode": mode, "check": "short_answer", "gold": {"answers": answers},
                    "user": user, "teacher_tokens": 0, "cap": CAP[mode], "prompt_tokens": len(prompt),
                    "prompt": base64.b64encode(np.asarray(prompt, dtype="<u2").tobytes()).decode()}
            files[split].write(json.dumps(item, ensure_ascii=False) + "\n")
            taken += 1; written[f"{split}/{lang}"] += 1
    for f in files.values(): f.close()
    manifest = {"sources": {"reading": "l3cube-pune/indic-squad", "knowledge": "mandarjoshi/trivia_qa rc.nocontext"},
                "written": dict(sorted(written.items())), "dropped": dict(dropped), "caps": CAP,
                "check": "best token F1 against the gold answers; correct at F1 = 1",
                "decontamination": "13-gram overlap with the scored benchmark test sets", "benchmarks": used}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    print(json.dumps(manifest, indent=1, ensure_ascii=False), flush=True)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["build"])
    p.add_argument("--raw", required=True); p.add_argument("--template", required=True)
    p.add_argument("--tokenizer", required=True); p.add_argument("--bench", required=True)
    p.add_argument("--out", required=True)
    build(p.parse_args(argv))


if __name__ == "__main__":
    main()
