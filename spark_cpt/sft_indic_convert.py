"""Nemotron Indic STEM-SFT and Multiple-Choice translations to SFT conversations (I1-I4).

Each translated row carries the English original (`source_text`) and its translation
(`text`) with the same paragraph structure. STEM-SFT rows are a question, a blank-line
triple, a first-person reasoning trace, then a short solution ending in a boxed answer;
Multiple-Choice rows are a question with lettered options, "Answer:", then a rationale
that opens with the letter (or names it at the end).

STEM-SFT becomes one of three modes, chosen by hash:
- deep:   Indic question; thinking = the full English trace; answer = Indic solution;
- simple: Indic question; thinking = the English solution; answer = Indic solution;
- none:   Indic question; answer = Indic solution.
Multiple-Choice becomes the Indic question with the English rationale as thinking (or
none) and the Indic rationale as the answer.

A row is kept only if its translation score is at least 90, the paragraph counts match,
the solution is found and keeps the same boxed answer (STEM) or the same final letter
(MC), and the Indic parts are mostly in the target script. Output records use the I5
schema ({id, lang, source, mode, turns}), so one SFT packer reads both.

    python3 -m spark_cpt.sft_indic_convert --input hi_stem.parquet --kind stem --output out.jsonl
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import re

SCRIPTS = {"hi": (0x0900, 0x097F), "mr": (0x0900, 0x097F), "bn": (0x0980, 0x09FF), "gu": (0x0A80, 0x0AFF),
           "ta": (0x0B80, 0x0BFF), "te": (0x0C00, 0x0C7F), "kn": (0x0C80, 0x0CFF)}
LANG_NAMES = {"hi": "Hindi", "bn": "Bengali", "ta": "Tamil", "te": "Telugu", "kn": "Kannada", "mr": "Marathi",
              "gu": "Gujarati"}
FIRST_PERSON = re.compile(r"\b(I|I'm|I'll|I've|I'd|me|my|myself|Let me|Hmm|Wait|Okay|Alternatively|Perhaps)\b")
BOXED = re.compile(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}")
FINAL_LETTER = re.compile(r"\b([A-J])\b[^A-Za-z]{0,6}$|answer is\s*\**\(?([A-J])\b|option\s*\(?([A-J])\b", re.I)
MODES = (("deep", 50), ("simple", 30), ("none", 20))


def script_share(text, lang):
    lo, hi = SCRIPTS[lang]
    letters = [c for c in re.sub(r"\$[^$]*\$|\\\w+", "", text) if c.isalpha()]
    return sum(lo <= ord(c) <= hi for c in letters) / max(1, len(letters))


def pick_mode(key, modes=MODES):
    h = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % sum(w for _, w in modes)
    for mode, weight in modes:
        if h < weight:
            return mode
        h -= weight


def stem(row, lang):
    src, hyp = row["source_text"], row["text"]
    if "\n\n\n" not in src:
        return None, "no_question_break"
    q_src, body_src = src.split("\n\n\n", 1)
    p_src = body_src.split("\n\n")
    if "\n\n\n" in hyp:
        q_hyp, body_hyp = hyp.split("\n\n\n", 1)
        p_hyp = body_hyp.split("\n\n")
    else:
        q_paras, paras = q_src.count("\n\n") + 1, re.split(r"\n\s*\n", hyp.strip())
        q_hyp, p_hyp = "\n\n".join(paras[:q_paras]), paras[q_paras:]
    if len(p_src) != len(p_hyp):
        return None, "paragraphs"
    last = max((i for i, p in enumerate(p_src) if FIRST_PERSON.search(p)), default=-1)
    if last < 0 or last == len(p_src) - 1 or len(p_src) - 1 - last > max(6, len(p_src) // 3):
        return None, "boundary"
    sol_src, sol_hyp = "\n\n".join(p_src[last + 1:]), "\n\n".join(p_hyp[last + 1:])
    trace = "\n\n".join(p_src[:last + 1])
    gold_src, gold_hyp = BOXED.findall(sol_src), BOXED.findall(sol_hyp)
    if not gold_src or gold_src[-1].replace(" ", "") != (gold_hyp[-1].replace(" ", "") if gold_hyp else None):
        return None, "boxed"
    if script_share(q_hyp, lang) < 0.5 or script_share(sol_hyp, lang) < 0.5:
        return None, "script"
    mode = pick_mode(row["uuid"])
    answer = {"role": "assistant", "content": sol_hyp}
    if mode == "deep":
        answer["think"] = trace
    elif mode == "simple":
        answer["think"] = sol_src
    return {"mode": mode, "turns": [{"role": "user", "content": q_hyp}, answer],
            "answer": gold_src[-1], "english_question": q_src}, None


HEAD_LETTER = re.compile(r"^\s*\**\(?([A-J])\)?\**\s*(?:\n|$|[.:)])")


def letter(text):
    """The answer letter: the rationale's first line if it is a bare letter, else its last mention."""
    head = HEAD_LETTER.match(text)
    if head:
        return head.group(1)
    tail = text.strip()[-300:]
    found = [g for m in FINAL_LETTER.finditer(tail) for g in m.groups() if g]
    return found[-1].upper() if found else None


def mc(row, lang):
    src, hyp = row["source_text"], row["text"]
    marker = re.compile(r"\n\s*(Answer|उत्तर|উত্তর|பதில்|సమాధానం|ಉತ್ತರ|ઉત્તર)\s*:\s*", re.I)
    m_src = re.search(r"\nAnswer:\s*", src)
    if not m_src:
        return None, "no_answer_marker"
    q_src, r_src = src[:m_src.start()], src[m_src.end():]
    gold = letter(r_src)
    if not gold:
        return None, "no_letter"
    hyp_paras, src_paras = hyp.split("\n\n"), q_src.split("\n\n")
    m_hyp = marker.search(hyp)
    if m_hyp:
        q_hyp, r_hyp = hyp[:m_hyp.start()], hyp[m_hyp.end():]
    elif len(hyp_paras) > len(src_paras):
        q_hyp, r_hyp = "\n\n".join(hyp_paras[:len(src_paras)]), "\n\n".join(hyp_paras[len(src_paras):])
    else:
        return None, "split"
    if letter(r_hyp) != gold:
        return None, "letter"
    if script_share(q_hyp, lang) < 0.5 or script_share(r_hyp, lang) < 0.5:
        return None, "script"
    mode = pick_mode(row["uuid"], (("simple", 60), ("none", 40)))
    answer = {"role": "assistant", "content": r_hyp.strip()}
    if mode == "simple":
        answer["think"] = r_src.strip()
    return {"mode": mode, "turns": [{"role": "user", "content": q_hyp.strip()}, answer], "answer": gold,
            "english_question": q_src.strip()}, None


def convert(rows, kind, lang, min_score=90):
    stats, out = Counter(), []
    for row in rows:
        stats["rows"] += 1
        if (row.get("overall_score") or 0) < min_score:
            stats["score"] += 1; continue
        made, why = (stem if kind == "stem" else mc)(row, lang)
        if why:
            stats[why] += 1; continue
        stats["kept"] += 1
        out.append({"id": f"{kind}-{row['uuid']}", "lang": lang, "source": f"nemotron-indic-{kind}",
                    "source_uuid": row["source_uuid"], **made})
    return out, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, nargs="+", help="translated parquet files of one language")
    parser.add_argument("--kind", choices=("stem", "mc"), required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--min-score", type=int, default=90)
    args = parser.parse_args()
    import pyarrow.parquet as pq
    total, written = Counter(), 0
    with open(args.output, "w") as f:
        for path in args.input:
            table = pq.read_table(path, columns=["uuid", "text", "source_text", "overall_score", "language_code",
                                                 "source_uuid"])
            lang = table.column("language_code")[0].as_py().split("-")[0]
            out, stats = convert(table.to_pylist(), args.kind, lang, args.min_score)
            total.update(stats)
            for rec in out:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            written += len(out)
    print(json.dumps({"kind": args.kind, "written": written, "stats": dict(total),
                      "yield": round(total["kept"] / max(1, total["rows"]), 3)}))


if __name__ == "__main__":
    main()
