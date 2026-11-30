"""Grounding passages for Sarvam-105B SFT generation.

Indic Wikipedia (wikimedia/wikipedia, 20231101 dump) articles are cut at
paragraph boundaries into passages of 120-450 words. Passages need at least
85% of their letters in the language's script. Each passage gets a stream by
hash in the plan's proportions. Policy items carry no passage and are drawn
from a fixed scenario list in sarvam_gen.py.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re

from huggingface_hub import HfApi, hf_hub_download
import pyarrow.parquet as pq

SCRIPT_RANGES = {"hi": (0x0900, 0x097F), "mr": (0x0900, 0x097F), "bn": (0x0980, 0x09FF),
                 "gu": (0x0A80, 0x0AFF), "ta": (0x0B80, 0x0BFF), "te": (0x0C00, 0x0C7F),
                 "kn": (0x0C80, 0x0CFF)}
STREAMS = (("grounded", 40), ("reading", 20), ("chat", 20), ("romanized", 10))
SKIP_HEADINGS = re.compile(r"^(सन्दर्भ|संदर्भ|बाहरी कड़ियाँ|তথ্যসূত্র|বহিঃসংযোগ|மேற்கோள்கள்|வெளி இணைப்புகள்|"
                           r"మూలాలు|బయటి లింకులు|ಉಲ್ಲೇಖಗಳು|ಬಾಹ್ಯ ಕೊಂಡಿಗಳು|संदर्भ आणि नोंदी|બાહ્ય કડીઓ|સંદર્ભ)")


def script_share(text, lang):
    lo, hi = SCRIPT_RANGES[lang]
    letters = [c for c in text if c.isalpha()]
    return sum(lo <= ord(c) <= hi for c in letters) / max(1, len(letters))


def stream_for(pid):
    point = int(hashlib.sha256(pid.encode()).hexdigest()[:8], 16) % 90
    for name, share in STREAMS:
        if point < share:
            return name
        point -= share
    raise AssertionError


def passages(title, text, lang):
    paras, words = [], 0
    for para in (p.strip() for p in text.split("\n")):
        if not para:
            continue
        if SKIP_HEADINGS.match(para):
            break
        if len(para.split()) < 8:
            continue
        paras.append(para); words += len(para.split())
        if words >= 300:
            yield "\n\n".join(paras); paras, words = [], 0
    if words >= 120:
        yield "\n\n".join(paras)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--langs", nargs="+", default=list(SCRIPT_RANGES))
    parser.add_argument("--per-lang", type=int, required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    for lang in args.langs:
        files = sorted(f for f in api.list_repo_files("wikimedia/wikipedia", repo_type="dataset")
                       if f.startswith(f"20231101.{lang}/") and f.endswith(".parquet"))
        rows = 0
        with (out / f"passages-{lang}.jsonl").open("w") as sink:
            for name in files:
                table = pq.read_table(hf_hub_download("wikimedia/wikipedia", name, repo_type="dataset"),
                                      columns=["id", "title", "text"])
                for art_id, title, text in zip(*(table[c].to_pylist() for c in ("id", "title", "text"))):
                    for k, passage in enumerate(passages(title, text, lang)):
                        if len(passage.split()) > 450 or script_share(passage, lang) < 0.85:
                            continue
                        pid = f"wiki-{lang}-{art_id}-{k}"
                        sink.write(json.dumps({"id": pid, "lang": lang, "title": title, "text": passage,
                                               "stream": stream_for(pid), "source": "wikipedia-20231101"},
                                              ensure_ascii=False) + "\n")
                        rows += 1
                        if rows >= args.per_lang:
                            break
                    if rows >= args.per_lang:
                        break
                if rows >= args.per_lang:
                    break
        print(lang, rows)


if __name__ == "__main__":
    main()
