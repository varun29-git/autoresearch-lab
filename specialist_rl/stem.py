"""Strict STEM-row repair and Indic no-thinking prompt variants.

All row iterators operate on the single split supplied by their caller. They never
select, move, or compare rows across splits. A successful repair event is
``(row, None)``; a dropped input row is ``(None, reason)``. The high-level
iterator exposes flat audit counters in ``counts`` after (or during) consumption.

Math quarantine is deliberately conservative: the textual checks below identify
known bad rows and common non-unique-answer prompts; they do not prove that every
other math prompt or gold is semantically checkable.
"""
from __future__ import annotations

import base64
from collections import Counter
from collections.abc import Mapping
import operator
import re
import struct

from specialist_rl.common import INDIC_LANGS, normalized

MATH_QUARANTINE = frozenset({
    "math2-783d9e5557204621",
    "math2-545661b75333ab43",
    "cmath-1900babeb26b6386",
})
OFF_CAPS = {"math": 2048, "science": 1024}

_ROLE = re.compile(r"<\|(System|User|Tool|Developer|Bot)\|>")
_START = "<｜start▁of▁sentence｜>"
_END_TOKENS = ("<｜end▁of▁sentence｜>", "<｜end▁of▁text｜>")
_BRACKETED_OPTION = re.compile(r"^[ \t]*\(([A-J])\)[ \t]*(?:[.:][ \t]*)?[ \t]+(\S.*)$")
_PLAIN_OPTION = re.compile(r"^[ \t]*([A-J])[ \t]*[.):][ \t]+(\S.*)$")
_ANSWER_LINE = re.compile(r"(?:Answer|উত্তর|उत्तर|જવાબ|பதில்|விடை|సమాధానం|ಉತ್ತರ)[ \t]*:[ \t]*(.*?)[ \t]*$", re.I | re.S)
_FINAL_BOX = re.compile(r"\\boxed\s*\{([^{}]*)\}[ \t]*(?:\$[ \t]*)?[.!?]?[ \t]*$")
_STANDALONE = re.compile(r"(?:\$[ \t]*)?\(?[ \t]*([A-J])[ \t]*\)?(?:[ \t]*\$)?[.!?]?", re.I)
_BOXED_VALUE = re.compile(r"(?:\$[ \t]*)?\\boxed\s*\{([^{}]*)\}(?:[ \t]*\$)?", re.I)
_MULTIPLE = re.compile(
    r"[A-J](?:[ \t]*(?:/|,|;|\||\+|\band\b|\bor\b|[ \t]+)[ \t]*[A-J])+",
    re.I,
)
_ENUMERATED_LINE = re.compile(
    r"^[ \t]*(?:\((\d+|[a-z]|[ivxlcdm]+)\)|(\d+|[a-z])[.)])[ \t]+\S",
    re.I | re.M,
)
_ENUMERATED_INLINE = re.compile(r"\((\d+|[a-z]|[ivxlcdm]+)\)[ \t]+\S", re.I)
_PART_WORDS = re.compile(r"\bpart[ \t]+([A-Z]|\d+)\b[ \t]*[:.]", re.I)
_OPEN_EXAMPLE = re.compile(
    r"\b(?:give|provide|construct|find|write|name|state)\s+"
    r"(?:an?\s+)(?:example|counterexample)s?\b",
    re.I,
)


class PromptError(ValueError):
    """The decoded prompt is not one parseable Spark user turn."""


class OffVariantError(ValueError):
    """A no-thinking prompt cannot be rendered without inventing input."""


def _clean_turn(text):
    for token in (_START,) + _END_TOKENS:
        text = text.replace(token, "")
    return text.strip()


def extract_user_text(decoded_prompt):
    """Return the sole user turn of a decoded Spark generation prompt.

    A final empty Bot generation marker, optionally containing only a think
    opener, is allowed. Prior assistant turns, multiple user turns, tool turns,
    and nonempty assistant content are rejected.
    """
    if not isinstance(decoded_prompt, str):
        raise PromptError("unparseable_prompt")
    marks = list(_ROLE.finditer(decoded_prompt))
    if not marks:
        raise PromptError("unparseable_prompt")
    turns = []
    for index, mark in enumerate(marks):
        end = marks[index + 1].start() if index + 1 < len(marks) else len(decoded_prompt)
        turns.append((mark.group(1), decoded_prompt[mark.end():end]))
    users = [index for index, (role, _) in enumerate(turns) if role == "User"]
    if len(users) != 1:
        raise PromptError("non_single_turn_prompt")
    user_index = users[0]
    if any(role in {"Bot", "Tool", "User"} for role, _ in turns[:user_index]):
        raise PromptError("non_single_turn_prompt")
    if any(role in {"Tool", "Developer", "System", "User"} for role, _ in turns[user_index + 1:]):
        raise PromptError("non_single_turn_prompt")
    following = turns[user_index + 1:]
    if len(following) > 1:
        raise PromptError("non_single_turn_prompt")
    if following:
        role, body = following[0]
        if role != "Bot" or _clean_turn(body) not in {"", "<think>", "</think>"}:
            raise PromptError("non_single_turn_prompt")
    user = _clean_turn(turns[user_index][1])
    if not user:
        raise PromptError("empty_user_turn")
    return user


def _displayed_options(user_text):
    if not isinstance(user_text, str) or not user_text.strip():
        return None, "missing_user_text"
    options = []
    seen_labels = set()
    seen_values = {}
    for line in user_text.splitlines():
        match = _BRACKETED_OPTION.match(line) or _PLAIN_OPTION.match(line)
        if match is None:
            continue
        label, value = match.group(1), match.group(2).strip()
        if label in seen_labels:
            return None, f"duplicate_option_label:{label}"
        seen_labels.add(label)
        key = normalized(value).strip("$ ")
        if not key:
            return None, f"empty_option:{label}"
        if key in seen_values:
            return None, f"duplicate_option_text:{seen_values[key]}:{label}"
        seen_values[key] = label
        options.append((label, value))
    if len(options) < 2:
        return None, "missing_displayed_options"
    return options, None


def _answer_value(raw):
    value = raw.strip()
    boxed = _BOXED_VALUE.fullmatch(value)
    if boxed:
        value = boxed.group(1).strip()
    value = value.strip()
    if value.endswith((".", "!", "?", "।")):
        value = value[:-1].strip()
    parenthesized = re.fullmatch(r"\((.*)\)", value, re.S)
    if parenthesized:
        value = parenthesized.group(1).strip()
    if re.fullmatch(r"[A-J]", value, re.I):
        return value.upper(), None
    if _MULTIPLE.fullmatch(value) or re.fullmatch(r"[A-J]{2,}", value, re.I):
        return None, "multiple_teacher_answers"
    return None, "invalid_teacher_answer"


def _terminal_answer(teacher_answer):
    if teacher_answer is None:
        return None, "missing_teacher_answer"
    if not isinstance(teacher_answer, str):
        return None, "unusable_teacher_answer"
    text = teacher_answer.rsplit("</think>", 1)[-1]
    for token in _END_TOKENS:
        text = text.replace(token, "")
    text = text.strip()
    if not text:
        return None, "missing_teacher_answer"
    last_line = text.splitlines()[-1].strip().replace("**", "").strip()
    if last_line.startswith("(") and last_line.endswith(")"):
        last_line = last_line[1:-1].strip()
    if last_line.startswith("<") and last_line.endswith(">"):
        last_line = last_line[1:-1].strip()
    answer = _ANSWER_LINE.fullmatch(last_line)
    if answer:
        return _answer_value(answer.group(1))
    standalone = _STANDALONE.fullmatch(last_line)
    if standalone:
        return standalone.group(1).upper(), None
    boxed = _FINAL_BOX.search(text)
    if boxed:
        return _answer_value(boxed.group(1))
    return None, "missing_terminal_answer"


def science_gold(user_text, teacher_answer):
    """Return ``(displayed_label, None)`` or ``(None, failure_reason)``.

    Options are read only at line starts and retain their displayed A-J labels.
    The teacher evidence must end in an ``Answer: X`` line, a standalone X line,
    or a terminal ``\\boxed{X}``. No ordinal remapping or reasoning-variable
    extraction is performed.
    """
    options, problem = _displayed_options(user_text)
    if problem:
        return None, problem
    answer, problem = _terminal_answer(teacher_answer)
    if problem:
        return None, problem
    labels = {label for label, _ in options}
    if answer not in labels:
        return None, f"teacher_label_not_displayed:{answer}"
    return answer, None


def _mapping_value(mapping, item_id):
    if mapping is None:
        return None
    if not isinstance(mapping, Mapping):
        raise TypeError("text and teacher inputs must be mappings keyed by item ID")
    return mapping.get(item_id)


def _row_user_text(row, user_text=None, decoded_prompt=None):
    if user_text is not None:
        if not isinstance(user_text, str) or not user_text.strip():
            raise PromptError("missing_user_text")
        return user_text
    if decoded_prompt is not None:
        return extract_user_text(decoded_prompt)
    if isinstance(row.get("user"), str) and row["user"].strip():
        return row["user"]
    if isinstance(row.get("text"), str) and row["text"].strip():
        return extract_user_text(row["text"])
    raise PromptError("missing_user_text")


def repair_science_row(row, teacher_answers, *, user_text=None, decoded_prompt=None):
    """Repair only ``gold`` from raw teacher evidence keyed by the exact row ID.

    The previous gold is never consulted. Missing, empty, or unusable evidence
    drops the row. Use :func:`repair_stem_rows` for aggregate audit counts.
    """
    item_id = row.get("id")
    raw = _mapping_value(teacher_answers, item_id)
    if raw is None:
        return None, "missing_teacher_answer"
    if not isinstance(raw, str) or not raw.strip():
        return None, "unusable_teacher_answer"
    try:
        text = _row_user_text(row, user_text, decoded_prompt)
    except PromptError as error:
        return None, str(error)
    gold, problem = science_gold(text, raw)
    if problem:
        return None, problem
    repaired = dict(row)
    repaired["gold"] = gold
    return repaired, None


def math_quarantine_reason(row, *, user_text=None, decoded_prompt=None):
    """Return a known-ID or conservative prompt-quarantine reason, else None."""
    item_id = str(row.get("id", ""))
    if item_id.removesuffix("/off") in MATH_QUARANTINE:
        return "math_known_quarantine"
    try:
        text = _row_user_text(row, user_text, decoded_prompt)
    except PromptError as error:
        return str(error)
    enumerated = {match.group(1) or match.group(2) for match in _ENUMERATED_LINE.finditer(text)}
    if len(enumerated) >= 2:
        return "math_enumerated_multi_part"
    inline = {match.group(1) for match in _ENUMERATED_INLINE.finditer(text)}
    if len(inline) >= 2:
        return "math_enumerated_multi_part"
    if len({match.group(1).casefold() for match in _PART_WORDS.finditer(text)}) >= 2:
        return "math_enumerated_multi_part"
    if _OPEN_EXAMPLE.search(text):
        return "math_open_example_prompt"
    return None


def make_off_variant(row, render_off, *, user_text=None, decoded_prompt=None):
    """Copy one row and replace its ID, mode, cap, and encoded prompt for mode off.

    ``render_off`` receives the raw user text and returns token IDs. Supply
    ``user_text`` directly or supply a decoded Spark prompt. A row's ``user`` or
    decoded ``text`` field can also be used; base64 token IDs alone cannot be
    decoded without a tokenizer and therefore are not guessed at.
    """
    if not callable(render_off):
        raise OffVariantError("invalid_off_renderer")
    pool = row.get("pool")
    if pool not in OFF_CAPS:
        raise OffVariantError(f"unsupported_pool:{pool}")
    item_id = row.get("id")
    if not isinstance(item_id, str) or not item_id:
        raise OffVariantError("missing_item_id")
    try:
        text = _row_user_text(row, user_text, decoded_prompt)
    except PromptError as error:
        raise OffVariantError(str(error)) from error
    try:
        rendered = list(render_off(text))
    except Exception as error:
        raise OffVariantError("off_renderer_failed") from error
    if not rendered:
        raise OffVariantError("empty_off_prompt")
    token_ids = []
    for token in rendered:
        try:
            if isinstance(token, bool):
                raise TypeError
            token_id = operator.index(token)
        except TypeError as error:
            raise OffVariantError("non_integer_prompt_token") from error
        if not 0 <= token_id <= 0xFFFF:
            raise OffVariantError("prompt_token_out_of_uint16_range")
        token_ids.append(token_id)
    variant = dict(row)
    variant["id"] = item_id + "/off"
    variant["mode"] = "off"
    variant["cap"] = OFF_CAPS[pool]
    variant["prompt_tokens"] = len(token_ids)
    variant["prompt"] = base64.b64encode(struct.pack(f"<{len(token_ids)}H", *token_ids)).decode("ascii")
    return variant


def add_off_variants(rows, render_off, *, user_texts=None, decoded_prompts=None):
    """Yield each row plus its eligible Indic off variant, in the input order.

    The caller must invoke this separately for one split at a time. English rows
    and rows already in off mode are yielded unchanged without a variant.
    """
    for row in rows:
        variant = None
        if row.get("lang") in INDIC_LANGS and row.get("mode") != "off":
            item_id = row.get("id")
            variant = make_off_variant(
                row,
                render_off,
                user_text=_mapping_value(user_texts, item_id),
                decoded_prompt=_mapping_value(decoded_prompts, item_id),
            )
        yield row
        if variant is not None:
            yield variant


class RepairIterator:
    """Lazy repaired-row/drop events with auditable input and output counts."""

    def __init__(self, rows, teacher_answers, render_off=None, *, user_texts=None, decoded_prompts=None):
        if not isinstance(teacher_answers, Mapping):
            raise TypeError("teacher_answers must be a mapping keyed by item ID")
        self.counts = Counter()
        self._events = self._run(rows, teacher_answers, render_off, user_texts, decoded_prompts)

    def __iter__(self):
        return self

    def __next__(self):
        return next(self._events)

    def _drop(self, reason):
        self.counts["dropped"] += 1
        self.counts[f"dropped:{reason}"] += 1
        return None, reason

    def _run(self, rows, teacher_answers, render_off, user_texts, decoded_prompts):
        for row in rows:
            self.counts["seen"] += 1
            item_id = row.get("id")
            user_text = _mapping_value(user_texts, item_id)
            decoded_prompt = _mapping_value(decoded_prompts, item_id)
            pool = row.get("pool")
            if pool == "science":
                repaired, problem = repair_science_row(
                    row,
                    teacher_answers,
                    user_text=user_text,
                    decoded_prompt=decoded_prompt,
                )
            elif pool == "math":
                problem = math_quarantine_reason(row, user_text=user_text, decoded_prompt=decoded_prompt)
                repaired = None if problem else dict(row)
            else:
                repaired, problem = None, f"unsupported_pool:{pool}"
            if problem:
                yield self._drop(problem)
                continue
            variant = None
            if render_off is not None and repaired.get("lang") in INDIC_LANGS and repaired.get("mode") != "off":
                variant = make_off_variant(
                    repaired,
                    render_off,
                    user_text=user_text,
                    decoded_prompt=decoded_prompt,
                )
            self.counts["kept"] += 1
            self.counts[f"kept:{pool}"] += 1
            self.counts["emitted"] += 1
            yield repaired, None
            if variant is not None:
                self.counts["off_variants"] += 1
                self.counts["emitted"] += 1
                yield variant, None


def repair_stem_rows(rows, teacher_answers, render_off=None, *, user_texts=None, decoded_prompts=None):
    """Return a lazy :class:`RepairIterator` for one caller-supplied split.

    Science rows require raw teacher evidence; math rows ignore that mapping and
    receive only the explicit quarantine checks. If ``render_off`` is supplied,
    eligible Indic source rows are followed by their same-split off variants.
    """
    return RepairIterator(
        rows,
        teacher_answers,
        render_off,
        user_texts=user_texts,
        decoded_prompts=decoded_prompts,
    )
