from __future__ import annotations

import hashlib
import json
import os
import unicodedata
from pathlib import Path

LANGS = ("en", "hi", "bn", "ta", "te", "kn", "mr", "gu")
INDIC_LANGS = LANGS[1:]
LANG_NAMES = {
    "en": "English", "hi": "Hindi", "bn": "Bengali", "ta": "Tamil",
    "te": "Telugu", "kn": "Kannada", "mr": "Marathi", "gu": "Gujarati",
}
SCRIPT_RANGES = {
    "en": ((0x0041, 0x005A), (0x0061, 0x007A)),
    "hi": ((0x0900, 0x097F),), "mr": ((0x0900, 0x097F),),
    "bn": ((0x0980, 0x09FF),), "gu": ((0x0A80, 0x0AFF),),
    "ta": ((0x0B80, 0x0BFF),), "te": ((0x0C00, 0x0C7F),),
    "kn": ((0x0C80, 0x0CFF),),
}


def ascii_digits(text):
    return "".join(str(unicodedata.digit(c)) if unicodedata.category(c) == "Nd" else c for c in str(text))


def script_share(text, lang):
    if lang not in SCRIPT_RANGES:
        raise ValueError(f"unsupported language: {lang}")
    letters = [c for c in str(text) if c.isalpha()]
    if not letters:
        return 1.0
    ranges = SCRIPT_RANGES[lang]
    return sum(any(lo <= ord(c) <= hi for lo, hi in ranges) for c in letters) / len(letters)


def language_ok(text, lang, threshold=0.6):
    return script_share(text, lang) >= threshold


def normalized(text):
    return " ".join(str(text).casefold().split())


def stable_hash(value):
    return hashlib.sha256(value).hexdigest()


def file_hash(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def row_hash(row):
    return stable_hash(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode())


def read_jsonl(paths):
    for path in paths:
        with open(path) as handle:
            for line_number, line in enumerate(handle, 1):
                if line.strip():
                    row = json.loads(line)
                    row["_source_path"] = str(path)
                    row["_source_line"] = line_number
                    yield row


def clean_row(row):
    return {k: v for k, v in row.items() if not k.startswith("_source_")}


def write_jsonl_atomic(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    count = 0
    digest = hashlib.sha256()
    with open(tmp, "w") as handle:
        for row in rows:
            line = json.dumps(clean_row(row), ensure_ascii=False, sort_keys=True) + "\n"
            handle.write(line)
            digest.update(line.encode())
            count += 1
    os.replace(tmp, path)
    return {"path": str(path), "rows": count, "sha256": digest.hexdigest()}


def action_category(name):
    low = name.lower()
    if any(x in low for x in ("transfer", "escalat", "human", "specialist")):
        return "escalation"
    if any(x in low for x in ("authentic", "verif", "validate", "otp", "login")):
        return "authentication"
    if low.startswith(("get", "list", "search", "find", "retrieve", "check", "lookup", "fetch", "read", "view", "query")):
        return "lookup"
    return "mutation_or_other"


def require_supported(row):
    lang, target = row.get("lang"), row.get("target")
    if lang not in LANGS or target not in LANGS:
        return f"unsupported_language:{lang}->{target}"
    return None
