"""Recheck translated SFT records (Bodhan I5) with checks that fit each source.

The translation worker's piece checks reject many correct translations: a price pair
("$125 ... $1,500") reads as a LaTeX span, English inside ``\\text{...}`` of a formula is
translated as it should be, an e-mail, URL or unfenced code line outweighs the Indic
words of a reply, "A \\)" or "I." reads as an option label. The worker stored the full
translation of every rejected record, but only its first failing piece, so this module
rechecks every translated turn of accepted and rejected records alike:

- code fences, math spans (Pandoc's rule: an opening ``$`` is followed by a non-space,
  a closing one is preceded by a non-space and not followed by a digit, so currency is
  not math; ``\\text{}`` prose, punctuation and lone numbers or letters aside),
  ``\\boxed{}`` answers and digit runs (native digits and digit grouping normalized)
  are kept (a dropped "Solve the following math problem ... inside \\boxed{}." prompt
  prefix is fine: the reply still boxes its answer);
- in multiple-choice sources, option labels opening a line and the answer letter
  ending one are kept (a transliterated letter on the last line, "उत्तर: डी", is
  restored to the source's "D");
- e-mails, URLs and identifiers (tokens with a digit or underscore) are kept verbatim;
- at least 60% of the remaining letter words are in the target script, and no line of
  eight or more English words is left untranslated (code lines, quoted lines and
  non-English lines copied verbatim are not counted);
- length ratio and no degenerate repetition;
- records the worker rejected as truncated or too long stay rejected.

Sources whose teacher is undisclosed or held (knowledge, tooluse, general) and RL prompt
sets are not SFT records and are not rechecked.

A tool-call argument the English dialogue copied from its context that must be copied
exactly (anything with a digit, e-mail, URL or identifier) must still appear in the
translated context the call follows, or be one of the schema's enum values; otherwise
the call would teach the model to produce a value the user never wrote, and the record
is dropped. Plain-word arguments (a name, a city, a search query) may legitimately be in
Latin script while the user wrote them in Indic script; that mapping is kept.

In tool sources a fixed 0.5% of passing records (by id hash) is held out as the Indic
tool-call eval and never trained on. Outputs per input shard: ``train/<shard>.jsonl``,
``heldout/<shard>.jsonl``, ``dropped/<shard>.jsonl`` (record id, reason, detail) and
``stats/<shard>.json``.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from multiprocessing import Pool
from pathlib import Path
import re
import unicodedata

from spark_cpt.i5_translate import FENCE, span_key
from spark_cpt.translate_bakeoff import DIGITS, LANGS

TOOL_SOURCES = ("agentcs", "agentsearch", "agentv4")
MC_SOURCES = ("sci1m", "sci2m", "sci2s")
SFT_SOURCES = TOOL_SOURCES + ("ifchat", "chat2", "ifv3", "general2", "safety", "cmath", "csci", "ccode",
                              "math2", "sci1r", "sci2r") + MC_SOURCES
TEXT_MACRO = re.compile(r"\\(text|textbf|textit|textrm|mbox)\s*\{[^{}]*\}")
OPTION = re.compile(r"^[ \t>*-]*\**\(?([A-J])[).:]", re.M)
FINAL = re.compile(r"[:：]\s*\**\s*\(?([A-J])\)?(?=[\s*)'\".]*$)", re.M)
FOREIGN = re.compile(r"^[\s>*_#-]*[“\"«¿¡]|[¿¡ñçßàâãäèêëìîïòôõöùûü]", re.I)
BOXED = re.compile(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}")
BOXED_INSTRUCTION = re.compile(r"^\s*Solve the following math problem\.?\s*Make sure to put the answer "
                               r"\(and only answer\) inside \\boxed\{\}\.?\s*")
CODE_CHARS = set("(){}[]=;<>_\\\"'`#$")
NEVER = ("truncated", "too_long")
VERSION = "i5_recheck-v2"
HELDOUT_PER_MILLE = 5
MATH = re.compile(r"\$\$.*?\$\$|\\\(.*?\\\)|\\\[.*?\\\]|\\boxed\{|(?<![\$\\])\$(?=[^\s$])(?:\\\$|[^$])*?(?<=[^\s\\])\$(?![\d$])", re.S)
URL = re.compile(r"\]\([^)\s]*\)|https?://\S+|www\.\S+")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
CODE = re.compile(r"`[^`\n]+`")
IDENT = re.compile(r"(?<![\w.@/-])(?=[\w./-]*[0-9_])(?=[\w./-]*[A-Za-z])[A-Za-z0-9][\w./-]*[A-Za-z0-9](?![\w@])")
UNIT = re.compile(r"\d+(?:\.\d+)?(?:st|nd|rd|th|am|pm|[smhdwkxb]|hrs?|mins?|secs?|days?|yrs?|mo|kg|km|cm|mm|ml|"
                  r"gb|mb|tb|kb|lbs?|oz|ft|mph|kwh?|mw|gw|v|w|a|l|g|m|bn)?", re.I)
TRAILING = ".,;:!?)]}>\"'】」』）"
GROUPING = re.compile(r"(?<=\d),(?=\d)")
LIST_MARKER = re.compile(r"^[ \t>*-]*\d{1,2}[.)](?=\s)", re.M)
MIN_ENGLISH_LINE = 8


def protected(text):
    """E-mails, URLs and identifiers, in order: these must survive translation verbatim.
    A compound's word tail is translated ("72-hour", "C1-level" keep only "C1"), and a
    number with a unit or ordinal suffix ("3pm", "24h", "2nd") is a quantity, not an ID,
    and a name with a word part ("2-methylpent-2-ene") may be transliterated; its digits
    are still checked as numbers."""
    out = [m.group(0).rstrip(TRAILING) for pattern in (URL, EMAIL) for m in pattern.finditer(text)
           if not m.group(0).startswith("](")]
    for m in IDENT.finditer(text):
        core = re.sub(r"(?:[-/][A-Za-z][a-z]+)+$", "", m.group(0).rstrip(TRAILING))
        core = re.sub(r"^(?:[A-Za-z][a-z]{2,}-)+(?=\d)", "", core)
        if any(re.fullmatch(r"[a-z]{4,}", part) for part in re.split(r"[-,]", core)):
            continue
        if not all(UNIT.fullmatch(part) or re.fullmatch(r"[\d.,]+", part) for part in core.split("-")):
            out.append(core)
    return out


def bare(text):
    """Text without code fences, inline code, math, URLs, e-mails and identifiers."""
    for pattern in (FENCE, CODE, MATH, URL, EMAIL, IDENT):
        text = pattern.sub(" ", text)
    return text


def word_scripts(text, lang):
    """(target-script words, letter words) over whitespace tokens with at least one letter.
    A lone Latin letter (an option, a variable) is neither."""
    lo, hi = LANGS[lang][2]
    target = letters = 0
    for token in text.split():
        chars = [c for c in token if unicodedata.category(c)[0] in "LM"]
        if not any(unicodedata.category(c)[0] == "L" for c in chars) or (len(chars) == 1 and chars[0].isascii()):
            continue
        letters += 1
        target += sum(lo <= ord(c) <= hi for c in chars) * 2 >= len(chars)
    return target, letters


def numbers(text):
    """Digit runs, native digits and grouping normalized; ordered-list markers are layout."""
    text = LIST_MARKER.sub("", GROUPING.sub("", text.translate(DIGITS)))
    return sorted(re.findall(r"\d+", text))


def math_key(span):
    """A math span without its delimiters (inline or display), \\text{...} prose (translated,
    and may carry words or punctuation across) or punctuation."""
    key = re.sub(r"[.,;:]", "", span_key(TEXT_MACRO.sub("", span)))
    return re.sub(r"^(\$|\\\(|\\\[)(.*)(\$|\\\)|\\\])$", r"\2", key, flags=re.S)


def maths(text):
    """Math span keys, except a lone number or letter ("$50$" may become "৫০টি", and
    "\\(P\\), where \\(P = ...\\)" may merge; digits are checked as numbers) and boxed
    answers (checked by ``answers``)."""
    keys = (math_key(span) for span in MATH.findall(text))
    return Counter(k for k in keys if not re.fullmatch(r"\d+|[A-Za-z]", k) and not k.startswith("\\boxed{"))


def answers(text):
    """Contents of \\boxed{...}, prose masked: final answers must survive. Words alone
    ("\\boxed{Your Answer}") are a placeholder or a worded answer, and are translated."""
    found = BOXED.findall(text.replace("\\boxed\\{\\}", "\\boxed{}"))
    return Counter("<words>" if worded(m) else re.sub(r"\s+", "", TEXT_MACRO.sub(r"\\\1{}", m)) for m in found)


def worded(answer):
    """No digits or math symbols, and a word: non-Latin, or three Latin letters ("Yes", not "AC")."""
    answer = answer.strip()
    return bool(answer) and not re.search(r"[\d\\{}^_=+\-*/<>()\[\]$|,.:;]", answer) and \
        (not answer.isascii() or bool(re.search(r"[A-Za-z][a-z]{2}", answer)))


def labels_lost(src, hyp):
    """True if an option label opening a source line ("A)", "**B.**") no longer opens a line,
    or an answer letter ending one ("Answer: C") no longer follows a colon. A translation
    may break lines or reorder a sentence, so labels it adds are fine."""
    src, hyp = MATH.sub(" ", src), MATH.sub(" ", hyp)
    after_colon = set(re.findall(r"[:：]\s*\**\s*\(?([A-J])(?![A-Za-z])", hyp))
    return not set(OPTION.findall(src)) <= set(OPTION.findall(hyp)) or not set(FINAL.findall(src)) <= after_colon


def answer_restored(src, hyp):
    """``hyp`` with a transliterated answer letter on its last line ("उत्तर: डी") put back to
    the source's letter ("उत्तर: D"), or None if there is nothing to restore."""
    letter = FINAL.findall(src.rstrip().rsplit("\n", 1)[-1])
    head, _, last = hyp.rstrip().rpartition("\n")
    m = re.fullmatch(r"(.*[:：]\s*\**\s*)([^\sA-Za-z*]{1,4})(\**[\s.।]*)", last)
    if len(letter) != 1 or not m or any(c.isdigit() or c.isascii() for c in m.group(2)):
        return None
    return (head + "\n" if head else "") + m.group(1) + letter[0] + m.group(3)


def code_line(line):
    stripped = line.strip()
    return bool(stripped) and (line.startswith(("    ", "\t")) or sum(c in CODE_CHARS for c in stripped) >= 3)


def repeats(text, n=6, limit=5):
    words = text.split()
    grams = Counter(tuple(words[i:i + n]) for i in range(len(words) - n + 1))
    return max(grams.values(), default=0) >= limit


def turn_problem(src, hyp, lang, multiple_choice=False):
    """None if ``hyp`` is a faithful-looking translation of ``src``, else a reason."""
    if "\\boxed" not in hyp:
        src = BOXED_INSTRUCTION.sub("", src)
    if FENCE.findall(src) != FENCE.findall(hyp):
        return "code"
    prose_src, prose_hyp = FENCE.sub(" ", src), FENCE.sub(" ", hyp)
    if maths(prose_src) != maths(prose_hyp):
        return "math"
    if answers(prose_src) != answers(prose_hyp):
        return "answer"
    if numbers(prose_src) != numbers(prose_hyp):
        return "numbers"
    if multiple_choice and labels_lost(prose_src, prose_hyp):
        return "labels"
    if any(item not in hyp for item in protected(prose_src)):
        return "protected"
    source_lines = {line.strip() for line in prose_src.split("\n")}
    lines = [line for line in prose_hyp.split("\n")
             if not ((code_line(line) or FOREIGN.search(line)) and line.strip() in source_lines)]
    target, letters = word_scripts(bare("\n".join(lines)), lang)
    if letters and target < 0.6 * letters:
        return "script"
    for line in lines:
        if line.strip() in source_lines and word_scripts(bare(line), lang)[1] >= MIN_ENGLISH_LINE \
                and word_scripts(bare(line), lang)[0] == 0:
            return "untranslated_line"
    n_src, n_hyp = len(src.strip()), len(hyp.strip())
    if not n_hyp or (n_src >= 40 and not 0.5 <= n_hyp / n_src <= 3.0) or n_hyp > 3 * n_src + 40:
        return "length"
    if repeats(hyp) and not repeats(src):
        return "repetition"
    return None


def strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from strings(item)


def enums(tools):
    out = set()

    def walk(node):
        if isinstance(node, dict):
            for item in node.get("enum") or []:
                if isinstance(item, str):
                    out.add(item.strip().lower())
            for item in node.values():
                walk(item)
        elif isinstance(node, list):
            for item in node:
                walk(item)
    walk(tools)
    return out


def arguments(call):
    args = (call.get("function") or {}).get("arguments")
    if isinstance(args, str):
        try:
            return json.loads(args)
        except json.JSONDecodeError:
            return None
    return args


def exact(value):
    """Argument values a model must copy, not render: anything with a digit, e-mail, URL or
    identifier. Plain words (a name, a city, a query) may be written in Indic script by the
    user and in Latin script in the call; that cross-script mapping is a skill to keep."""
    return bool(re.search(r"\d|@|_|://", value))


def grounding_problem(record):
    """None, or the first exact tool-call argument copied from English context that the
    translated context no longer contains (digits compared after normalizing native
    digits and grouping, so a date or amount written in Indic digits still counts)."""
    allowed = enums(record.get("tools"))
    translated, english = [], []
    for turn in record["turns"]:
        for call in turn.get("tool_calls") or []:
            args = arguments(call)
            if args is None:
                return "bad_arguments"
            for value in strings(args):
                value = value.strip()
                if len(value) < 2 or value.lower() in allowed or not exact(value):
                    continue
                here, there = "\n".join(translated), "\n".join(english)
                if value not in there or value.lower() in here.lower():
                    continue
                if re.fullmatch(r"[\d\s.,:/+()-]+", value) and not set(numbers(value)) - set(numbers(here)):
                    continue
                return "ungrounded_argument: " + value[:80]
            translated.append(json.dumps(args, ensure_ascii=False))
            english.append(json.dumps(args, ensure_ascii=False))
        content = turn.get("content") or ""
        translated.append(content)
        english.append(turn.get("source_content", content))
    return None


def restore_answers(record):
    """Restore transliterated answer letters in a multiple-choice record; the number restored."""
    restored = 0
    for turn in record["turns"]:
        if record["source"] in MC_SOURCES and turn.get("translate") and isinstance(turn.get("content"), str):
            fixed = answer_restored(turn.get("source_content") or "", turn["content"])
            if fixed is not None:
                turn["content"], restored = fixed, restored + 1
    return restored


def record_problem(record):
    if record.get("reason") in NEVER:
        return record["reason"], ""
    for turn in record["turns"]:
        if turn.get("translate"):
            src, hyp = turn.get("source_content"), turn.get("content")
            if not isinstance(src, str) or not isinstance(hyp, str):
                return "missing_translation", ""
            reason = turn_problem(src, hyp, record["lang"], record["source"] in MC_SOURCES)
            if reason:
                return reason, src[:200]
    problem = grounding_problem(record) if record["source"] in TOOL_SOURCES else None
    if problem:
        reason, _, detail = problem.partition(": ")
        return reason, detail
    return None, ""


def heldout(record_id):
    return int(hashlib.sha256(("i5-tool-eval:" + record_id).encode()).hexdigest()[:8], 16) % 1000 < HELDOUT_PER_MILLE


def clean(record):
    return {k: v for k, v in record.items() if k not in ("reason", "failed_piece")}


def recheck_shard(job):
    shard, inputs, out = job
    out = Path(out)
    rows = {"train": [], "heldout": [], "dropped": []}
    stats = Counter()
    for kind, path in inputs:
        for line in open(path, encoding="utf-8").read().split("\n"):
            if not line.strip():
                continue
            record = json.loads(line)
            source = record["source"]
            stats[f"{source}:{kind}:in"] += 1
            restored = restore_answers(record)
            reason, detail = record_problem(record)
            if reason:
                stats[f"{source}:{kind}:drop:{reason}"] += 1
                rows["dropped"].append({"id": record["id"], "lang": record["lang"], "source": source,
                                        "was": kind, "reason": reason, "detail": detail})
                continue
            stats[f"{source}:{kind}:keep"] += 1
            stats[f"{source}:keep:{record['lang']}"] += 1
            if restored:
                stats[f"{source}:keep:answer_restored"] += 1
            split = "heldout" if source in TOOL_SOURCES and heldout(record["id"]) else "train"
            rows[split].append(clean(record) | {"recheck": VERSION})
    for split, items in rows.items():
        (out / split).mkdir(parents=True, exist_ok=True)
        (out / split / f"{shard}.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in items),
                                                    encoding="utf-8")
    stats.update({"train": len(rows["train"]), "heldout": len(rows["heldout"])})
    (out / "stats").mkdir(parents=True, exist_ok=True)
    (out / "stats" / f"{shard}.json").write_text(json.dumps(dict(sorted(stats.items())), indent=1))
    return shard, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--translated", required=True, help="local copy of translated/ (shard dirs with "
                        "accepted.jsonl and rejected.jsonl)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--sources", default=",".join(SFT_SOURCES))
    parser.add_argument("--processes", type=int, default=8)
    args = parser.parse_args()
    sources = set(args.sources.split(","))
    jobs = []
    for shard in sorted(Path(args.translated).iterdir()):
        source = re.sub(r"^shard-[\d.]+-|-\d+-\d+$", "", shard.name)
        if source in sources and (shard / "stats.json").exists():
            jobs.append((shard.name, [(kind, str(shard / f"{kind}.jsonl")) for kind in ("accepted", "rejected")
                                      if (shard / f"{kind}.jsonl").exists()], args.out))
    total = Counter()
    with Pool(args.processes) as pool:
        for shard, stats in pool.imap_unordered(recheck_shard, jobs):
            total.update(stats)
    Path(args.out, "SUMMARY.json").write_text(json.dumps(dict(sorted(total.items())), indent=1))
    print(json.dumps(dict(sorted(total.items())), indent=1))


if __name__ == "__main__":
    main()
