"""Tokenizer loading, Unicode inspection, and small-corpus audit utilities."""

from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import unicodedata
from typing import Any, Iterable, Mapping, Sequence


TARGET_SCRIPTS = (
    "devanagari",
    "bengali",
    "tamil",
    "telugu",
    "kannada",
    "gujarati",
)

SCRIPT_RANGES = (
    ("devanagari", 0x0900, 0x097F),
    ("bengali", 0x0980, 0x09FF),
    ("gurmukhi", 0x0A00, 0x0A7F),
    ("gujarati", 0x0A80, 0x0AFF),
    ("oriya", 0x0B00, 0x0B7F),
    ("tamil", 0x0B80, 0x0BFF),
    ("telugu", 0x0C00, 0x0C7F),
    ("kannada", 0x0C80, 0x0CFF),
    ("malayalam", 0x0D00, 0x0D7F),
    ("sinhala", 0x0D80, 0x0DFF),
    ("arabic", 0x0600, 0x06FF),
    ("armenian", 0x0530, 0x058F),
    ("hebrew", 0x0590, 0x05FF),
    ("cyrillic", 0x0400, 0x04FF),
    ("greek", 0x0370, 0x03FF),
    ("georgian", 0x10A0, 0x10FF),
    ("ethiopic", 0x1200, 0x137F),
    ("myanmar", 0x1000, 0x109F),
    ("khmer", 0x1780, 0x17FF),
    ("thai", 0x0E00, 0x0E7F),
    ("lao", 0x0E80, 0x0EFF),
    ("tibetan", 0x0F00, 0x0FFF),
    ("mongolian", 0x1800, 0x18AF),
    ("kana", 0x3040, 0x30FF),
    ("cjk_ext_a", 0x3400, 0x4DBF),
    ("cjk", 0x4E00, 0x9FFF),
    ("hangul", 0xAC00, 0xD7AF),
)


def _bytes_to_unicode() -> dict[int, str]:
    byte_values = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    codepoints = byte_values[:]
    extra = 0
    for value in range(256):
        if value not in byte_values:
            byte_values.append(value)
            codepoints.append(256 + extra)
            extra += 1
    return dict(zip(byte_values, map(chr, codepoints)))


BYTE_ENCODER = _bytes_to_unicode()
BYTE_DECODER = {value: key for key, value in BYTE_ENCODER.items()}


def encode_byte_text(text: str) -> str:
    """Convert Unicode text to its GPT-2-style byte-level token string."""
    return "".join(BYTE_ENCODER[value] for value in text.encode("utf-8"))


def decode_byte_token(token: str) -> tuple[str, bool]:
    """Return decoded text and whether the complete token is valid UTF-8."""
    try:
        raw = bytes(BYTE_DECODER[char] for char in token)
    except KeyError:
        return "", False
    try:
        return raw.decode("utf-8"), True
    except UnicodeDecodeError:
        return raw.decode("utf-8", errors="replace"), False


def character_script(char: str) -> str:
    codepoint = ord(char)
    if codepoint < 128:
        return "ascii"
    for name, lower, upper in SCRIPT_RANGES:
        if lower <= codepoint <= upper:
            return name
    if "LATIN" in unicodedata.name(char, ""):
        return "latin"
    return "other"


def text_scripts(text: str) -> set[str]:
    return {character_script(char) for char in text}


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def canonical_json_bytes(document: Any) -> bytes:
    return json.dumps(
        document, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def canonical_json_sha256(document: Any) -> str:
    return sha256_bytes(canonical_json_bytes(document))


@dataclass(frozen=True)
class TokenizerSource:
    document: dict[str, Any]
    sha256: str
    canonical_sha256: str
    name: str


def load_tokenizer_source(
    source: str | Path | Mapping[str, Any] | TokenizerSource,
) -> TokenizerSource:
    if isinstance(source, TokenizerSource):
        return source
    if isinstance(source, Mapping):
        document = deepcopy(dict(source))
        return TokenizerSource(
            document=document,
            sha256=canonical_json_sha256(document),
            canonical_sha256=canonical_json_sha256(document),
            name="<memory>",
        )
    path = Path(source)
    payload = path.read_bytes()
    document = json.loads(payload)
    return TokenizerSource(
        document=document,
        sha256=sha256_bytes(payload),
        canonical_sha256=canonical_json_sha256(document),
        name=str(path),
    )


def load_tokenizer(document: Mapping[str, Any]):
    try:
        from tokenizers import Tokenizer
    except ImportError as error:
        raise RuntimeError(
            "The 'tokenizers' package is required; install it in a private environment."
        ) from error
    return Tokenizer.from_str(json.dumps(document, ensure_ascii=False))


def parse_merges(document: Mapping[str, Any]) -> list[tuple[str, str]]:
    merges = document["model"].get("merges", [])
    parsed = []
    for merge in merges:
        if isinstance(merge, str):
            left, right = merge.split(" ")
        else:
            left, right = merge
        parsed.append((left, right))
    return parsed


def tokenizer_tokens(document: Mapping[str, Any]) -> dict[int, str]:
    """Return the union of base and added tokens, keyed by original ID."""
    tokens = {
        int(token_id): content
        for content, token_id in document["model"]["vocab"].items()
    }
    for added in document.get("added_tokens", []):
        token_id = int(added["id"])
        content = added["content"]
        if token_id in tokens and tokens[token_id] != content:
            raise ValueError(f"Conflicting base/added token at ID {token_id}")
        tokens[token_id] = content
    return tokens


def tokenizer_inventory(document: Mapping[str, Any]) -> dict[str, int]:
    tokens = tokenizer_tokens(document)
    return {
        "base_vocab_tokens": len(document["model"]["vocab"]),
        "added_token_records": len(document.get("added_tokens", [])),
        "special_added_tokens": sum(
            bool(item.get("special")) for item in document.get("added_tokens", [])
        ),
        "total_unique_tokens": len(tokens),
        "maximum_token_id": max(tokens),
        "merge_rules": len(document["model"].get("merges", [])),
    }


def _metric_totals() -> dict[str, int]:
    return {
        "samples": 0,
        "tokens": 0,
        "utf8_bytes": 0,
        "whitespace_words": 0,
        "fragmented_words": 0,
    }


def _update_totals(totals: dict[str, int], token_count: int, byte_count: int,
                   word_count: int, fragmented_words: int) -> None:
    totals["samples"] += 1
    totals["tokens"] += token_count
    totals["utf8_bytes"] += byte_count
    totals["whitespace_words"] += word_count
    totals["fragmented_words"] += fragmented_words


def _finish_metrics(totals: Mapping[str, int]) -> dict[str, float | int]:
    tokens = totals["tokens"]
    words = totals["whitespace_words"]
    result: dict[str, float | int] = dict(totals)
    result.update({
        "tokens_per_byte": tokens / totals["utf8_bytes"] if totals["utf8_bytes"] else 0.0,
        "tokens_per_word": tokens / words if words else 0.0,
        "bytes_per_token": totals["utf8_bytes"] / tokens if tokens else 0.0,
        "fragmentation": totals["fragmented_words"] / words if words else 0.0,
    })
    return result


def measure_samples(tokenizer: Any, samples: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    overall = _metric_totals()
    by_language: dict[str, dict[str, int]] = defaultdict(_metric_totals)
    by_category: dict[str, dict[str, int]] = defaultdict(_metric_totals)
    for sample in samples:
        text = sample["text"]
        words = text.split()
        token_count = len(tokenizer.encode(text, add_special_tokens=False).ids)
        fragmented = sum(
            len(tokenizer.encode(word, add_special_tokens=False).ids) > 1
            for word in words
        )
        byte_count = len(text.encode("utf-8"))
        for totals in (overall, by_language[sample["language"]]):
            _update_totals(totals, token_count, byte_count, len(words), fragmented)
        for category in sample.get("categories", []):
            _update_totals(
                by_category[category], token_count, byte_count, len(words), fragmented
            )
    return {
        "overall": _finish_metrics(overall),
        "by_language": {
            key: _finish_metrics(by_language[key]) for key in sorted(by_language)
        },
        "by_category": {
            key: _finish_metrics(by_category[key]) for key in sorted(by_category)
        },
    }


def script_coverage(document: Mapping[str, Any], samples: Iterable[Mapping[str, Any]],
                    scripts: Sequence[str] = TARGET_SCRIPTS) -> dict[str, Any]:
    token_texts = []
    for token in document["model"]["vocab"]:
        decoded, valid = decode_byte_token(token)
        if valid:
            token_texts.append(decoded)
    observed: dict[str, set[str]] = {script: set() for script in ("ascii", *scripts)}
    for sample in samples:
        for char in sample["text"]:
            script = character_script(char)
            if script in observed:
                observed[script].add(char)
    report = {}
    for script in ("ascii", *scripts):
        containing = [text for text in token_texts if any(
            character_script(char) == script for char in text
        )]
        single_characters = {
            text for text in containing
            if len(text) == 1 and character_script(text) == script
        }
        covered = observed[script] & single_characters
        report[script] = {
            "vocabulary_tokens_containing_script": len(containing),
            "vocabulary_single_character_tokens": len(single_characters),
            "observed_characters": len(observed[script]),
            "covered_observed_characters": len(covered),
            "observed_character_coverage": (
                len(covered) / len(observed[script]) if observed[script] else None
            ),
            "uncovered_observed_characters": "".join(sorted(observed[script] - covered)),
        }
    return report


def audit_tokenizer(document: Mapping[str, Any], corpus: Mapping[str, Any]) -> dict[str, Any]:
    tokenizer = load_tokenizer(document)
    samples = corpus["samples"]
    return {
        "inventory": tokenizer_inventory(document),
        "metrics": measure_samples(tokenizer, samples),
        "script_coverage": script_coverage(document, samples),
        "metric_definitions": {
            "tokens_per_byte": "Encoded tokens divided by UTF-8 input bytes.",
            "tokens_per_word": "Encoded tokens divided by whitespace-delimited words.",
            "bytes_per_token": "UTF-8 input bytes divided by encoded tokens.",
            "fragmentation": (
                "Fraction of whitespace-delimited words that independently encode "
                "to more than one token, without added special tokens."
            ),
            "observed_character_coverage": (
                "Fraction of distinct observed script characters having an exact "
                "single-character base-vocabulary token; byte fallback still preserves text."
            ),
        },
    }
