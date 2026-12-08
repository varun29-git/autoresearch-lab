"""Strict benchmark decontamination via normalized text hashes and 13-grams."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

_WS = re.compile(r"\s+")
DEFAULT_EXCLUDED_SUITES = (
    "aime_2024",
    "aime_2025",
    "aime_2026",
    "math_500",
    "gsm8k_test",
    "gpqa_diamond",
    "humaneval",
    "mbpp_test",
    "ifeval",
    "ifbench",
    "bfcl",
    "swe_bench_verified",
    "indic_gsm8k",
    "indic_math_500",
    "indic_mmlu_pro",
    "milu_1_5",
    "indic_ifeval",
    "in22_gen",
    "in22_conv",
)


def normalize_text(text: str) -> str:
    return _WS.sub(" ", (text or "").strip().casefold())


def text_fingerprint(text: str) -> str:
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()


def word_ngrams(text: str, n: int = 13) -> set[str]:
    words = normalize_text(text).split()
    if len(words) < n:
        return set()
    return {" ".join(words[i:i + n]) for i in range(len(words) - n + 1)}


class Decontaminator:
    """Fast exact + 13-gram overlap blocker against held-out benchmark prompts."""

    def __init__(self, ngram_size: int = 13):
        self.ngram_size = ngram_size
        self.fingerprints: set[str] = set()
        self.ngrams: set[str] = set()
        self.sources: list[str] = []

    def add_texts(self, texts, *, source: str = "external") -> int:
        added = 0
        for text in texts:
            norm = normalize_text(text)
            if not norm:
                continue
            self.fingerprints.add(hashlib.sha256(norm.encode("utf-8")).hexdigest())
            self.ngrams.update(word_ngrams(norm, self.ngram_size))
            added += 1
        if added and source not in self.sources:
            self.sources.append(source)
        return added

    def load_file(self, path: str | Path) -> int:
        p = Path(path)
        if not p.is_file():
            return 0
        if p.suffix == ".json":
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, list):
                if all(isinstance(x, str) and len(x) == 64 for x in data):
                    self.fingerprints.update(data)
                    self.sources.append(p.name)
                    return len(data)
                return self.add_texts([x.get("prompt", x.get("question", x.get("user", ""))) if isinstance(x, dict) else str(x) for x in data], source=p.name)
            return 0
        texts = []
        with p.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                texts.append(row.get("prompt") or row.get("question") or row.get("user") or "")
        return self.add_texts(texts, source=p.name)

    def is_contaminated(self, text: str) -> bool:
        norm = normalize_text(text)
        if not norm:
            return True
        if hashlib.sha256(norm.encode("utf-8")).hexdigest() in self.fingerprints:
            return True
        return bool(word_ngrams(norm, self.ngram_size) & self.ngrams)

    def save_index(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(
                {
                    "schema": "spark_rl_decontam_v1",
                    "ngram_size": self.ngram_size,
                    "fingerprints": len(self.fingerprints),
                    "ngrams": len(self.ngrams),
                    "sources": self.sources,
                    "excluded_suites": list(DEFAULT_EXCLUDED_SUITES),
                },
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )
