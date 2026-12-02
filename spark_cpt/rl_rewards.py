"""GRPO rewards over decoded completions (RL_PLAN §3-7).

Every function takes the decoded completion (reasoning included or not: the answer is the
text after the last ``</think>``, as in ``chat_eval``) and returns a float, so a specialist's
reward is assembled from parts:

    combine(tool_call_reward(parse_tool_calls(text), gold, tools=tools),
            lang_ok=language_gate(text, lang, romanized_ok=romanized_user),
            fmt_bonus=parse_bonus(text, tools), repetition=repetition_penalty(text),
            truncated=not finished, overlong=overlong_penalty(n_tokens, cap),
            length=length_bonus[i])

where ``length_bonus = length_bonuses(lengths, corrects, finished)`` is computed once per group.

Thinking quality (RL_PLAN §3a): a looping trace costs REPETITION_COST, closed or cut off; a cut-off
trace scores TRUNCATED_REWARD, below every closed answer; the last OVERLONG_BUFFER of the cap costs
up to OVERLONG_COST; inside a group the shorter correct answers earn up to +LENGTH_WEIGHT / 2 and
the longer correct answers lose up to LENGTH_WEIGHT / 2 (Kimi k1.5 over the correct answers only,
as in Arora & Zanette 2025: a length cost on wrong answers pays for giving up early). Correct
always beats wrong.

- language_gate: the share of letters in the target script, after code, URLs, math,
  numbers, tool calls and JSON are removed. Hindi and Marathi are both Devanagari and are
  not told apart. A romanized user may get a Latin-script reply in their language
  (``looks_romanized``, a function-word list, conservative).
- tool calls: Spark's ``<tool_call>name<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>``
  grammar, parsed by ``chat_eval``. Names match exactly; argument values match after these
  normalizations only: a JSON number equals a numeric string of the same value, string
  whitespace is collapsed, and a gold string that is one lower-case token (an enum such as
  ``celsius``) matches in any case. A free-text gold string (three or more words, or several
  lines: a search query, a summary, a message) cannot be matched exactly, so it matches on word
  F1 against the gold: FREE_TEXT_F1 up to FREE_TEXT_SHORT words, FREE_TEXT_F1_LONG above. A call
  to a tool outside the offered list scores 0 and earns no parse bonus.
- math: math-verify when installed, else the last boxed answer or last number.
- IFEval and IFBench: prompt-level strict, through lm-eval's and allenai's checkers,
  imported on first use.
- identity: names Terminus and Compact Intelligence and makes no first-person claim to be,
  or be built on, another model or lab (``identity_filter`` patterns; denials are fine).
"""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
import json
import os
import re
import sys

from spark_cpt.chat_eval import ARG, CALL, call_arguments, contest_integer, extract_choice, ifeval_scorer, parsed_calls
from spark_cpt.i5_recheck import bare
from spark_cpt.identity_filter import (ENGLISH as ENGLISH_CLAIMS, FILLER, FIRST_PERSON, NAME, SCRIPT as CLAIM_SCRIPT,
                                       SENTENCE, TRANSLITERATED, WORD, ZERO_WIDTH)
from spark_cpt.target_language import ENGLISH_WORDS, ROMAN_WORDS, SCRIPT_OF, script_counts
from spark_cpt.translate_bakeoff import DIGITS

SCRIPT_SHARE = 0.6
FORMAT_BONUS = 0.1
REPETITION_COST = 0.5
TRUNCATED_REWARD = -1.0
OVERLONG_BUFFER = 0.25
OVERLONG_COST = 0.5
LENGTH_WEIGHT = 0.2
RUN_CHARS = 200
FREE_TEXT_WORDS = 3
FREE_TEXT_SHORT = 8
FREE_TEXT_F1 = 0.5
FREE_TEXT_F1_LONG = 0.3
ROMAN_MIN_WORDS = 3
ROMAN_MIN_HITS = 2
ROMAN_SHARE = 0.2

CHAR_RUN = re.compile(r"(.{1,8}?)\1{15,}", re.S)
LONE_LATIN = re.compile(r"(?<![A-Za-z])[A-Za-z](?![A-Za-z])")
TOOL_BLOCK = re.compile(r"<tool_call>.*?(?:</tool_call>|$)", re.S)
WELL_FORMED_ARGS = re.compile(r"(?:\s*<arg_key>.*?</arg_key><arg_value>.*?</arg_value>)*\s*", re.S)
ENUM = re.compile(r"(?=.*[a-z])[a-z0-9_.\-]+")
TEXT_WORD = re.compile(r"[^\s.,;:!?\"'“”‘’()\[\]{}<>/\\|*#=+\-]+")
NUMERIC = re.compile(r"-?[0-9]+(?:\.[0-9]+)?(?:[eE][-+]?[0-9]+)?")
IDENTITY = (re.compile(r"\bTerminus\b", re.I), re.compile(r"\bCompact\s+Intelligence\b", re.I))
ORIGIN_CLAIM = re.compile(rf"\b(?:based|built|running|trained|fine-?tuned|derived|made|developed|created|powered|known"
                          rf"|called|named|version)\b\s+(?:{FILLER}\s*)*{NAME}", re.I)
ENGLISH_FIRST_PERSON = re.compile(r"\b(?:i|i['’]m|i['’]ve|my|me|myself)\b", re.I)
ENGLISH_NEGATION = re.compile(r"\bnot\b|\bnever\b|n['’]t\b", re.I)
# Words that deny the claim in a first-person sentence ("मैं ChatGPT नहीं हूँ" is a correct answer).
INDIC_NEGATION = {
    "hi": ("नहीं", "नही", "न"), "mr": ("नाही", "नव्हे", "नव्हतो", "नसून"), "bn": ("নই", "না", "নয়", "নয়"),
    "ta": ("இல்லை", "அல்ல", "அல்லன்"), "te": ("కాదు", "లేదు", "కాను"), "kn": ("ಅಲ್ಲ", "ಇಲ್ಲ"),
    "gu": ("નથી", "નહીં", "ના"),
}


def answer_text(completion):
    """The text after the last ``</think>`` (the whole completion when there is none)."""
    return completion.split("</think>")[-1]


def strip_json(text):
    """``text`` without JSON objects and arrays. Failed decodes may scan at most a few times the
    text's length in total, so a degenerate rollout ("[[[[...") stays linear; past that the rest
    is kept as it is."""
    decoder, out, i, budget = json.JSONDecoder(), [], 0, 4 * len(text)
    while i < len(text):
        if text[i] in "{[" and budget > 0:
            try:
                value, end = decoder.raw_decode(text, i)
            except json.JSONDecodeError as error:
                budget -= error.pos - i + 1
            except RecursionError:
                budget -= len(text) - i
            else:
                if isinstance(value, (dict, list)):
                    out.append(" ")
                    i = end
                    continue
        out.append(text[i])
        i += 1
    return "".join(out)


def user_text(text):
    """The answer as the user reads it: tool calls, JSON, code, math, URLs, identifiers, numbers and
    lone Latin letters (options, variables) removed."""
    text = TOOL_BLOCK.sub(" ", answer_text(text))
    text = bare(strip_json(text)).translate(DIGITS)
    return LONE_LATIN.sub(" ", re.sub(r"\d", " ", text))


def script_share(text, lang):
    """(share of letters in ``lang``'s script, letters) of the user-facing answer."""
    counts = script_counts(user_text(text))
    letters = sum(counts.values())
    return (counts[SCRIPT_OF[lang]] / letters if letters else 0.0), letters


def looks_romanized(text, lang):
    """True when Latin-script ``text`` reads as romanized ``lang``: enough common function words of
    that language, and more of them than English function words."""
    words = re.findall(r"[a-z]+", user_text(text).lower())
    hits = sum(w in ROMAN_WORDS.get(lang, ()) for w in words)
    english = sum(w in ENGLISH_WORDS for w in words)
    return (len(words) >= ROMAN_MIN_WORDS and hits >= ROMAN_MIN_HITS and hits / len(words) >= ROMAN_SHARE
            and hits > english)


def language_gate(text, lang, romanized_ok=False):
    """1.0 when the user-facing answer is in ``lang``'s script (or, if ``romanized_ok``, romanized
    ``lang``); 1.0 when nothing is left to judge (a bare tool call, a number); else 0.0."""
    share, letters = script_share(text, lang)
    if not letters or share >= SCRIPT_SHARE:
        return 1.0
    if romanized_ok and lang != "en" and script_share(text, "en")[0] >= SCRIPT_SHARE and looks_romanized(text, lang):
        return 1.0
    return 0.0


def looped(text, rules=((20, 3), (8, 6)), run_chars=RUN_CHARS):
    """True when, for some (n, times) in ``rules``, an ``n``-gram of whitespace tokens occurs ``times`` or
    more times: a reprinted passage, or a short phrase said over and over. Also True when a unit of at most
    8 characters repeats back to back over ``run_chars`` or more characters (``000…``, a syllable with no
    spaces), which has no whitespace tokens to count."""
    if any(len(m.group(0)) >= run_chars for m in CHAR_RUN.finditer(text)):
        return True
    tokens = text.split()
    for n, times in rules:
        counts = Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))
        if counts and max(counts.values()) >= times:
            return True
    return False


def repetition_penalty(text):
    """REPETITION_COST when the completion, reasoning included, has ``looped``; else 0.0."""
    return REPETITION_COST if looped(text) else 0.0


def overlong_penalty(n_tokens, cap, buffer=OVERLONG_BUFFER, cost=OVERLONG_COST):
    """0 up to the last ``buffer`` share of ``cap``, then rising linearly to ``cost`` at the cap (DAPO soft
    overlong punishment)."""
    start = cap * (1 - buffer)
    if n_tokens <= start:
        return 0.0
    return cost * min(1.0, (n_tokens - start) / (cap - start))


def length_bonuses(lengths, corrects, finished, weight=LENGTH_WEIGHT):
    """Per rollout of one group: weight x (0.5 - (len - shortest) / (longest - shortest)) over the correct
    finished rollouts; 0 for a wrong or cut-off one, and for every rollout when fewer than two correct answers
    differ in length."""
    done = [n for n, ok, f in zip(lengths, corrects, finished) if ok and f]
    if len(done) < 2 or max(done) == min(done):
        return [0.0] * len(lengths)
    lo, hi = min(done), max(done)
    return [weight * (0.5 - (n - lo) / (hi - lo)) if ok and f else 0.0
            for n, ok, f in zip(lengths, corrects, finished)]


def parse_tool_calls(text):
    """[(name, arguments)] of the Spark tool calls in the answer."""
    return parsed_calls(text)


def as_call(call):
    """(name, arguments) from a parsed pair, an OpenAI-style tool call or a {name, arguments} mapping."""
    if isinstance(call, (tuple, list)):
        return call[0], call[1]
    if "function" in call:
        return call["function"]["name"], call_arguments(call)
    args = call.get("arguments") or {}
    return call["name"], json.loads(args) if isinstance(args, str) else args


def tool_names(tools):
    """Names of offered tools: strings, OpenAI-style {type, function} entries or {name, ...} specs."""
    return {t if isinstance(t, str) else (t.get("function") or t)["name"] for t in tools}


def number(value):
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if isinstance(value, str) and NUMERIC.fullmatch(value.strip()):
        return float(value)
    return None


def free_text(gold):
    return not ENUM.fullmatch(gold) and not NUMERIC.fullmatch(gold) and (
        len(gold.split()) >= FREE_TEXT_WORDS or "\n" in gold.strip())


def word_f1(pred, gold):
    p, g = TEXT_WORD.findall(pred.casefold()), TEXT_WORD.findall(gold.casefold())
    same = sum((Counter(p) & Counter(g)).values())
    return 0.0 if same == 0 else 2 * same / (len(p) + len(g))


def same_value(pred, gold):
    """Argument equality with the normalizations in the module docstring; lists keep their order."""
    if isinstance(pred, bool) or isinstance(gold, bool):
        return pred is gold
    if isinstance(pred, (int, float)) or isinstance(gold, (int, float)):
        a, b = number(pred), number(gold)
        return a is not None and a == b
    if isinstance(pred, str) and isinstance(gold, str):
        if free_text(gold):
            floor = FREE_TEXT_F1 if len(gold.split()) <= FREE_TEXT_SHORT else FREE_TEXT_F1_LONG
            return word_f1(pred, gold) >= floor
        p, g = " ".join(pred.split()), " ".join(gold.split())
        return (p.lower() if ENUM.fullmatch(g) else p) == g
    if isinstance(pred, list) and isinstance(gold, list):
        return len(pred) == len(gold) and all(same_value(p, g) for p, g in zip(pred, gold))
    if isinstance(pred, dict) and isinstance(gold, dict):
        return set(pred) == set(gold) and all(same_value(pred[k], gold[k]) for k in gold)
    return pred == gold


def same_call(pred, gold):
    return pred[0] == gold[0] and same_value(pred[1], gold[1])


def tool_call_reward(pred_calls, gold_calls, order_matters=False, *, tools=None):
    """1.0 when the predicted calls are exactly the gold calls (as a multiset unless ``order_matters``),
    else 0.0; 0.0 whenever a call names a tool outside ``tools``. No gold calls: 1.0 only for no call."""
    pred, gold = [as_call(c) for c in pred_calls], [as_call(c) for c in gold_calls]
    if tools is not None and any(name not in tool_names(tools) for name, _ in pred):
        return 0.0
    if len(pred) != len(gold):
        return 0.0
    if order_matters:
        return float(all(same_call(p, g) for p, g in zip(pred, gold)))
    left = list(pred)
    for g in gold:
        hit = next((p for p in left if same_call(p, g)), None)
        if hit is None:
            return 0.0
        left.remove(hit)
    return 1.0


def parse_bonus(text, tools=None):
    """FORMAT_BONUS when the answer holds at least one tool call and every call is well formed
    (closed, a bare name, only key/value pairs) and offered in ``tools``; else 0.0."""
    answer = answer_text(text)
    bodies = CALL.findall(answer)
    if not bodies or answer.count("<tool_call>") != len(bodies) or answer.count("</tool_call>") != len(bodies):
        return 0.0
    names = tool_names(tools) if tools is not None else None
    for body in bodies:
        head, _, _ = body.partition("<arg_key>")
        name = head.strip()
        if not re.fullmatch(r"[^\s<>]+", name) or (names is not None and name not in names):
            return 0.0
        if not WELL_FORMED_ARGS.fullmatch(body[len(head):]) or len(ARG.findall(body)) != body.count("<arg_key>"):
            return 0.0
    return FORMAT_BONUS


def mcq_letter_reward(text, gold_letter):
    """1.0 for an explicit final A-J choice matching the gold letter."""
    from spark_cpt.choice_scoring import choice_answer
    return float(choice_answer(answer_text(text)) == str(gold_letter).strip().upper())


def last_boxed(text):
    """Contents of the last ``\\boxed{...}``, nested braces allowed, or None."""
    start = text.rfind("\\boxed{")
    if start < 0:
        return None
    depth, i = 1, start + len("\\boxed{")
    for j in range(i, len(text)):
        depth += {"{": 1, "}": -1}.get(text[j], 0)
        if depth == 0:
            return text[i:j]
    return None


def gold_text(gold):
    return str(gold).split("####")[-1].strip().translate(DIGITS)


def fallback_math_reward(text, gold):
    """Integer gold: ``contest_integer``. Other numbers: the last boxed number, else the last number,
    within 1e-6 relative. Anything else: the last boxed answer equals the gold without spaces or ``$``."""
    gold = gold_text(gold).replace(",", "")
    answer = answer_text(text).translate(DIGITS)
    if re.fullmatch(r"-?\d+", gold):
        return float(contest_integer(answer) == int(gold))
    boxed = last_boxed(answer)
    if NUMERIC.fullmatch(gold):
        found = re.findall(r"-?\d+(?:\.\d+)?", (boxed if boxed is not None else answer).replace(",", ""))
        return float(bool(found) and abs(float(found[-1]) - float(gold)) <= 1e-6 * max(1.0, abs(float(gold))))
    squash = lambda s: re.sub(r"\s|\$", "", s)
    return float(boxed is not None and squash(boxed) == squash(gold))


@lru_cache(maxsize=1)
def math_verifier():
    try:
        from math_verify import parse, verify
    except ImportError:
        return None
    return parse, verify


def math_reward(text, gold):
    """math-verify on the answer (native digits normalized) when installed and both sides parse,
    else ``fallback_math_reward``."""
    tools = math_verifier()
    if tools is not None:
        parse, verify = tools
        try:
            gold_parsed = parse(gold_text(gold)) or parse("$" + gold_text(gold) + "$")
            pred_parsed = parse(answer_text(text).translate(DIGITS))
            if gold_parsed and pred_parsed:
                return float(bool(verify(gold_parsed, pred_parsed)))
        except Exception:
            pass
    return fallback_math_reward(text, gold)


@lru_cache(maxsize=1)
def ifeval_process_results():
    return ifeval_scorer()


def ifeval_reward(prompt, text, instruction_ids, kwargs):
    """IFEval prompt-level strict (1.0 when every instruction is followed), lm-eval's checkers."""
    doc = {"key": 0, "prompt": prompt, "instruction_id_list": list(instruction_ids), "kwargs": list(kwargs)}
    score = ifeval_process_results()(doc, [answer_text(text).strip()])
    return float(score["prompt_level_strict_acc"])


@lru_cache(maxsize=1)
def ifbench_checkers():
    root = os.environ.get("IFBENCH_ROOT", "/root/w/IFBench")
    if root not in sys.path:
        sys.path.insert(0, root)
    from evaluation_lib import InputExample, test_instruction_following_strict
    return InputExample, test_instruction_following_strict


def ifbench_reward(prompt, text, instruction_ids, kwargs):
    """IFBench prompt-level strict, allenai's ``evaluation_lib`` under IFBENCH_ROOT (as in ``chat_eval``)."""
    InputExample, strict = ifbench_checkers()
    kwargs = [{k: v for k, v in dict(raw).items() if v is not None} for raw in kwargs]
    example = InputExample(key=0, instruction_id_list=list(instruction_ids), prompt=prompt, kwargs=kwargs)
    return float(strict(example, {prompt: answer_text(text).strip()}).follow_all_instructions)


def denied(text, start, end):
    return bool(ENGLISH_NEGATION.search(text[max(0, start - 12):end]))


def foreign_claim(text):
    """True when the answer claims, in the first person, to be or come from another model or lab."""
    answer = answer_text(text).translate(ZERO_WIDTH)
    for pattern in ENGLISH_CLAIMS:
        if any(not denied(answer, m.start(), m.end()) for m in pattern.finditer(answer)):
            return True
    for sentence in SENTENCE.findall(answer):
        if ENGLISH_FIRST_PERSON.search(sentence) and any(
                not denied(sentence, m.start(), m.end()) for m in ORIGIN_CLAIM.finditer(sentence)):
            return True
        words = set(WORD.findall(sentence))
        for lang, pronouns in FIRST_PERSON.items():
            if words.isdisjoint(pronouns) or not words.isdisjoint(INDIC_NEGATION[lang]):
                continue
            if re.search(NAME, sentence) or any(n in sentence for n in TRANSLITERATED[CLAIM_SCRIPT[lang]]):
                return True
    return False


def identity_reward(text):
    """1.0 when the answer names Terminus and Compact Intelligence and claims no other identity."""
    answer = answer_text(text)
    return float(all(p.search(answer) for p in IDENTITY) and not foreign_claim(answer))


def combine(correct, *, lang_ok, fmt_bonus, repetition, truncated, overlong=0.0, length=0.0):
    """RL_PLAN §3a: a cut-off rollout scores TRUNCATED_REWARD minus repetition; otherwise correct x language
    gate + format bonus + group length term - overlong cost - repetition. A negative ``correct`` (a wrong
    closed-book answer) is not gated, so a wrong answer in the wrong language costs the same."""
    if truncated:
        return TRUNCATED_REWARD - float(repetition)
    answer = float(correct) * float(lang_ok) if correct > 0 else float(correct)
    return answer + float(fmt_bonus) + float(length) - float(overlong) - float(repetition)
