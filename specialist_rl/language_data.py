"""Fail-closed repairs for translation, instruction-following, and knowledge rows."""
from __future__ import annotations

import base64
from collections import Counter
from collections.abc import Mapping
import operator
import struct
import unicodedata

from specialist_rl.common import INDIC_LANGS, LANG_NAMES, LANGS, ascii_digits, language_ok, normalized


KNOWN_BAD_KNOWLEDGE_IDS = frozenset({"indic_squad/te/56bfd565a10cfb1400551319"})
WRONG = -0.5
MAX_UINT16 = (1 << 16) - 1

LOWERCASE_IDS = frozenset({"change_case:english_lowercase"})
CAPITAL_IDS = frozenset({"change_case:english_capital", "change_case:capital_letters_all"})
UNIQUE_WORD_IDS = frozenset({"count:unique_words"})
ENGLISH_ONLY_IDS = LOWERCASE_IDS | CAPITAL_IDS
PARAGRAPH_COUNT_IDS = frozenset({
    "length_constraints:number_paragraphs",
    "length_constraints:nth_paragraph_first_word",
})

# These are the IFEval instructions used by the existing pools, plus the IFBench
# counting instructions whose interactions are checked below. Unknown IDs are dropped.
SUPPORTED_IF_IDS = frozenset({
    "change_case:capital_word_frequency",
    "change_case:english_capital",
    "change_case:english_lowercase",
    "combination:repeat_prompt",
    "combination:two_responses",
    "count:keywords_multiple",
    "count:unique_words",
    "detectable_content:number_placeholders",
    "detectable_content:postscript",
    "detectable_format:constrained_response",
    "detectable_format:json_format",
    "detectable_format:multiple_sections",
    "detectable_format:number_bullet_lists",
    "detectable_format:number_highlighted_sections",
    "detectable_format:sentence_hyphens",
    "detectable_format:title",
    "keywords:existence",
    "keywords:forbidden_words",
    "keywords:frequency",
    "keywords:letter_frequency",
    "language:response_language",
    "last_word:last_word_answer",
    "length_constraints:nth_paragraph_first_word",
    "length_constraints:number_paragraphs",
    "length_constraints:number_sentences",
    "length_constraints:number_words",
    "punctuation:no_comma",
    "startend:end_checker",
    "startend:quotation",
}) | CAPITAL_IDS

ARTICLES = frozenset({"a", "an", "the"})
DONT_KNOW = (
    "I don't know", "I do not know", "I don't know the answer", "I do not know the answer",
    "I'm not sure", "I am not sure",
    "मुझे नहीं पता", "मुझे पता नहीं", "पता नहीं", "मैं नहीं जानता", "मैं नहीं जानती",
    "আমি জানি না", "জানি না", "আমি নিশ্চিত নই",
    "எனக்குத் தெரியாது", "எனக்கு தெரியாது", "தெரியாது",
    "నాకు తెలియదు", "తెలియదు",
    "मला माहीत नाही", "मला माहित नाही", "मला माहिती नाही", "माहीत नाही", "माहित नाही",
    "મને ખબર નથી", "ખબર નથી", "મને જાણ નથી",
    "ನನಗೆ ಗೊತ್ತಿಲ್ಲ", "ಗೊತ್ತಿಲ್ಲ", "ನನಗೆ ತಿಳಿದಿಲ್ಲ",
)


def _uint16_prompt(token_ids):
    if token_ids is None or isinstance(token_ids, (str, bytes, bytearray)):
        raise ValueError("renderer did not return token IDs")
    try:
        values = [operator.index(value) for value in token_ids]
    except (TypeError, ValueError) as exc:
        raise ValueError("renderer returned non-integral token IDs") from exc
    if not values or any(isinstance(value, bool) or not 0 <= value <= MAX_UINT16 for value in values):
        raise ValueError("renderer returned empty or out-of-range token IDs")
    payload = struct.pack("<" + "H" * len(values), *values)
    return base64.b64encode(payload).decode("ascii"), len(values)


def translation_reference_ok(gold, target):
    """A translation reference must be nonempty and pass the target-language script gate."""
    return (target in LANGS and isinstance(gold, str) and bool(gold.strip())
            and language_ok(gold, target))


def repair_translation(row, source_text, render_off):
    """Render one bitext row into its gold language, without inferring direction from text."""
    if not isinstance(row, Mapping):
        raise ValueError("translation row must be a mapping")
    if row.get("source") == "en_longtrans":
        raise ValueError("en_longtrans is not a bitext translation source")
    if not isinstance(source_text, str) or not source_text.strip():
        raise ValueError("translation source is missing or unparseable")
    target = row.get("lang")
    if target not in LANG_NAMES:
        raise ValueError("unsupported translation target: {}".format(target))
    if not translation_reference_ok(row.get("gold"), target):
        raise ValueError("translation reference failed target-language validation")
    if not callable(render_off):
        raise ValueError("an off-mode renderer is required")

    user_text = "Translate the following text into {}.\n\n{}".format(LANG_NAMES[target], source_text)
    prompt, prompt_tokens = _uint16_prompt(render_off(user_text))
    repaired = dict(row)
    repaired.update({
        "target": target,
        "user": user_text,
        "prompt": prompt,
        "prompt_tokens": prompt_tokens,
        "mode": "off",
    })
    return repaired


def translation_dedup_key(source_text, row):
    """Direction-aware key: opposite directions sharing source text remain distinct."""
    if not isinstance(source_text, str) or not source_text.strip():
        raise ValueError("translation source is missing or unparseable")
    if not isinstance(row, Mapping) or row.get("lang") not in LANGS:
        raise ValueError("translation row has no supported gold language")
    return normalized(source_text), row["lang"]


def _integer(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _required_keyword_repetitions(instruction_id, kwargs):
    if instruction_id == "keywords:frequency":
        frequency = kwargs.get("frequency")
        relation = kwargs.get("relation", "at least")
        if not _integer(frequency) or frequency < 0 or not isinstance(kwargs.get("keyword"), str):
            return "invalid_kwargs:keywords:frequency"
        if frequency > 1 and relation not in ("less than", "at most"):
            return [(kwargs["keyword"].casefold(), frequency)]
        return []
    if instruction_id != "count:keywords_multiple":
        return []

    repeated = []
    for key, value in kwargs.items():
        if not key.startswith("keyword") or not isinstance(value, str):
            continue
        suffix = key[len("keyword"):]
        counts = [kwargs.get(name) for name in ("N" + suffix, "frequency" + suffix, "num" + suffix)]
        counts = [count for count in counts if count is not None]
        if not counts:
            continue
        count = counts[0]
        if not _integer(count) or count < 0:
            return "invalid_kwargs:count:keywords_multiple"
        if count > 1:
            repeated.append((value.casefold(), count))
    return repeated


def if_problem(row, instruction_validator=None):
    """Return a reason to reject an IF row, or ``None`` when its checks are coherent."""
    if not isinstance(row, Mapping):
        return "invalid_row"
    lang, target = row.get("lang"), row.get("target")
    if lang not in LANGS or target not in LANGS:
        return "unsupported_language:{}->{}".format(lang, target)
    gold = row.get("gold")
    if not isinstance(gold, Mapping):
        return "missing_gold"
    ids, all_kwargs = gold.get("instruction_id_list"), gold.get("kwargs")
    if (not isinstance(ids, (list, tuple)) or not ids
            or not isinstance(all_kwargs, (list, tuple)) or len(ids) != len(all_kwargs)):
        return "malformed_constraints"

    constraints = []
    for instruction_id, kwargs in zip(ids, all_kwargs):
        if not isinstance(instruction_id, str):
            return "invalid_instruction_id"
        if instruction_id not in SUPPORTED_IF_IDS:
            if instruction_validator is None:
                return "unsupported_instruction:{}".format(instruction_id)
            try:
                valid = instruction_validator(instruction_id, kwargs)
            except Exception:
                valid = False
            if not valid:
                return "unsupported_instruction:{}".format(instruction_id)
        if kwargs is None:
            kwargs = {}
        if not isinstance(kwargs, Mapping):
            return "invalid_kwargs:{}".format(instruction_id)
        constraints.append((instruction_id, dict(kwargs)))

    present = {instruction_id for instruction_id, _ in constraints}
    if present & LOWERCASE_IDS and present & CAPITAL_IDS:
        return "contradictory_case_requirements"

    paragraph_counts = set()
    requested_languages = set()
    repeated = []
    for instruction_id, kwargs in constraints:
        if instruction_id in PARAGRAPH_COUNT_IDS:
            count = kwargs.get("num_paragraphs")
            if not _integer(count) or count < 1:
                return "invalid_kwargs:{}".format(instruction_id)
            paragraph_counts.add(count)
        if instruction_id == "language:response_language":
            requested = kwargs.get("language")
            if requested not in LANGS:
                return "unsupported_response_language:{}".format(requested)
            requested_languages.add(requested)
        repetitions = _required_keyword_repetitions(instruction_id, kwargs)
        if isinstance(repetitions, str):
            return repetitions
        repeated.extend(repetitions)

    if len(paragraph_counts) > 1:
        return "conflicting_exact_paragraph_counts:{}".format(sorted(paragraph_counts))
    if len(requested_languages) > 1:
        return "conflicting_response_languages:{}".format(sorted(requested_languages))
    if present & UNIQUE_WORD_IDS and repeated:
        keyword, count = repeated[0]
        return "repeated_keyword_vs_unique_words:{}:{}".format(keyword, count)

    response_target = next(iter(requested_languages)) if requested_languages else target
    if lang in INDIC_LANGS and response_target != "en" and present & ENGLISH_ONLY_IDS:
        return "native_row_with_english_only_case_constraint"
    return None


def merge_native_if_rows(rows, banned_gram_predicate):
    """Merge screened native rows without changing their supplied train/heldout split.

    ``banned_gram_predicate(row)`` must be supplied by the caller and returns true for
    contaminated rows. No local n-gram approximation is substituted for that evidence.
    """
    if not callable(banned_gram_predicate):
        raise ValueError("native IF merges require a banned-gram predicate")
    merged = {"train": [], "heldout": []}
    for row in rows:
        if not isinstance(row, Mapping) or row.get("split") not in merged:
            continue
        if if_problem(row) is not None or banned_gram_predicate(row):
            continue
        merged[row["split"]].append(dict(row))
    return merged


def normalize(text):
    """Tokenize for short-answer F1, folding every Unicode decimal digit to ASCII."""
    text = ascii_digits(unicodedata.normalize("NFC", str(text)).casefold())
    text = "".join(" " if unicodedata.category(char).startswith("P") else char for char in text)
    return [word for word in text.split() if word not in ARTICLES]


def token_f1(prediction, gold):
    predicted, reference = normalize(prediction), normalize(gold)
    if not predicted or not reference:
        return float(predicted == reference)
    overlap = Counter(predicted) & Counter(reference)
    same = sum(overlap.values())
    if not same:
        return 0.0
    precision, recall = same / len(predicted), same / len(reference)
    return 2 * precision * recall / (precision + recall)


f1 = token_f1


def first_line(text):
    answer = str(text).rsplit("</think>", 1)[-1]
    return answer.strip().split("\n", 1)[0].strip()


def short_answer_reward(text, answers):
    """Reading-comprehension reward: best partial token F1 against any aligned answer."""
    # Score the entire final answer so a correct first line cannot conceal
    # unsupported claims or a contradictory answer on subsequent lines.
    answer = str(text).rsplit("</think>", 1)[-1].strip()
    if not answer:
        return 0.0
    return max((token_f1(answer, gold) for gold in answers), default=0.0)


ABSTAIN = frozenset(" ".join(normalize(phrase)) for phrase in DONT_KNOW)


def abstained(text):
    """Only a bare abstention qualifies; a hedge followed by a guess remains a guess."""
    answer = str(text).rsplit("</think>", 1)[-1].strip()
    return " ".join(normalize(answer)) in ABSTAIN


def closed_book_reward(text, answers):
    """TriviaQA reward: exact is 1, abstention is 0, and every other answer is WRONG."""
    if abstained(text):
        return 0.0
    return 1.0 if short_answer_reward(text, answers) >= 1.0 else WRONG


def knowledge_reward(row, text):
    """Keep closed-book and reading behavior separate at the integration boundary."""
    answers = row["gold"]["answers"]
    if row.get("source") == "trivia_qa":
        return closed_book_reward(text, answers)
    return short_answer_reward(text, answers)


def _existing_gold_answers(row):
    gold = row.get("gold")
    if not isinstance(gold, Mapping) or not isinstance(gold.get("answers"), (list, tuple)):
        return None
    answers = gold["answers"]
    if not answers or any(not isinstance(answer, str) or not answer.strip() for answer in answers):
        return None
    return answers


def _alignment_for(row, aligned_answers, passage):
    if aligned_answers is None:
        return None
    evidence = aligned_answers
    if isinstance(aligned_answers, Mapping):
        row_id = row.get("id")
        if row_id in aligned_answers:
            evidence = aligned_answers[row_id]
        elif "answers" not in aligned_answers and "text" not in aligned_answers:
            return None
    if isinstance(evidence, Mapping):
        evidence_passage = evidence.get("passage", evidence.get("context"))
        if evidence_passage is not None and evidence_passage != passage:
            return None
        if "answers" in evidence:
            evidence = evidence["answers"]
        elif "text" in evidence:
            evidence = evidence["text"]
        else:
            return None
    if isinstance(evidence, str):
        return [evidence]
    if not isinstance(evidence, (list, tuple)):
        return None
    return evidence


def repair_knowledge(row, aligned_answers, passage, known_bad_ids=()):
    """Repair reading gold from aligned evidence; preserve validated closed-book gold.

    IndicSQuAD rows with no alignment, no usable in-passage answer, or a known-bad ID
    return ``None``. Non-IndicSQuAD rows retain their original gold object after validation.
    """
    if not isinstance(row, Mapping):
        return None
    bad_ids = set(KNOWN_BAD_KNOWLEDGE_IDS)
    if isinstance(known_bad_ids, str):
        bad_ids.add(known_bad_ids)
    elif known_bad_ids is not None:
        bad_ids.update(known_bad_ids)
    if row.get("id") in bad_ids or row.get("lang") not in LANGS or row.get("target") not in LANGS:
        return None

    source = str(row.get("source", "")).replace("-", "_")
    is_indic_squad = source == "indic_squad" or str(row.get("id", "")).startswith("indic_squad/")
    if not is_indic_squad:
        return dict(row) if _existing_gold_answers(row) is not None else None

    if not isinstance(passage, str) or not passage:
        return None
    aligned = _alignment_for(row, aligned_answers, passage)
    if not aligned:
        return None
    valid = []
    seen = set()
    for answer in aligned:
        if not isinstance(answer, str):
            continue
        answer = answer.strip()
        if (not answer or answer in seen or answer not in passage
                or not language_ok(answer, row["lang"])):
            continue
        seen.add(answer)
        valid.append(answer)
    if not valid:
        return None
    repaired = dict(row)
    repaired["gold"] = {"answers": valid}
    return repaired
