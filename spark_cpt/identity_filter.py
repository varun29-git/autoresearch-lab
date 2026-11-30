"""Find SFT rows where the assistant claims to be another lab's model.

Teacher outputs carry their teachers' self-descriptions ("I'm Qwen, created by
Alibaba Cloud", "As a large language model trained by OpenAI, I..."), and Bodhan
translation carries them into every Indic language. Terminus must only ever
describe itself as Terminus, built by Compact Intelligence, so such rows are
dropped at assembly.

Only first-person identity claims are flagged. A factual answer that mentions
another model ("Llama was released by Meta") is kept. English text is checked
with phrase patterns: answers, the untranslated reasoning, and for Bodhan rows
the English original of each translated turn (``source_content``). An Indic
answer without an English original falls back to a narrow sentence check: a
first-person pronoun of the row's language with an unambiguous model or lab
name (ChatGPT, OpenAI, Qwen..., not Google or Meta, which ordinary answers
mention all the time), in Latin script or a common transliteration. System
prompts that name another model ("You are ChatGPT") are flagged too, since the
answers that follow are written in that persona.

    python -m spark_cpt.identity_filter accepted.jsonl ... [--examples 5]
prints hit counts by source and language with sample sentences.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import re

NAMES = (
    r"Chat\s?GPT|GPT[-\s]?\d(?:\.\d)?(?:o|-?turbo|-?mini)?|GPTs?|OpenAI|Claude|Anthropic|Gemini|Gemma|Bard|PaLM|LaMDA"
    r"|Google(?:\s+DeepMind)?|DeepMind|Llama(?:\s?\d(?:\.\d)?)?|LLaMA|Meta(?:\s+AI)?|Qwen\d*(?:\.\d)?|QwQ"
    r"|Tongyi(?:\s+Qianwen)?|Alibaba(?:\s+Cloud)?|DeepSeek|Mistral|Mixtral|Microsoft|Phi-?\d|Copilot|Bing|Grok|xAI"
    r"|ERNIE|Baidu|Kimi|Moonshot(?:\s+AI)?|ChatGLM|GLM-?\d*|Zhipu|InternLM|Sarvam|Krutrim|Airavata|AI4Bharat"
    r"|Spark|XHToken|iFlytek|MiniCPM|OpenBMB|Nemotron|NVIDIA|Falcon|Cohere|Command[-\s]R\+?|Aya|Hunyuan|Tencent"
    r"|Doubao|ByteDance|Granite|IBM|OLMo|Vicuna|Hermes|Nous\s+Research"
)
FILLER = (r"(?:a|an|the|called|named|known|as|model|language|large|ai|assistant|chatbot|version|variant|of|based|on"
          r"|powered|built|trained|made|developed|created|designed|fine-tuned|finetuned|released|from|by|team|at"
          r"|helpful|virtual|conversational|llm|system|program|instance|just|simply|actually|,)")
NAME = rf"(?-i:(?:{NAMES}))\b"
ENGLISH = [re.compile(p, re.I) for p in (
    rf"\b(?:i\s+am|i['’]m|i\s+was|i\s+have\s+been|my\s+name\s+is|you(?:['’]re|\s+are)\s+(?:talking|chatting|speaking)"
    rf"\s+(?:to|with))\s+(?:{FILLER}\s*)*{NAME}",
    rf"\bmy\s+(?:name|creators?|developers?|makers?|training|architecture|base\s+model|underlying\s+model"
    rf"|parent\s+company|company)\b[^.!?\n]{{0,60}}?{NAME}",
    rf"\bas\s+(?:{FILLER}\s*)*{NAME},?\s+(?:i|my)\b",
)]
SYSTEM = re.compile(rf"\byou\s+are\s+(?:{FILLER}\s*)*{NAME}", re.I)

FIRST_PERSON = {
    "hi": ("मैं", "मेरा", "मेरी", "मेरे", "मुझे"), "mr": ("मी", "माझे", "माझा", "माझी", "मला"),
    "bn": ("আমি", "আমার", "আমাকে"), "ta": ("நான்", "என்னை", "எனது", "என்னுடைய"),
    "te": ("నేను", "నన్ను", "నా"), "kn": ("ನಾನು", "ನನ್ನ", "ನನ್ನನ್ನು"), "gu": ("હું", "મારું", "મારો", "મારી", "મને"),
}
TRANSLITERATED = {
    "deva": ("ओपनएआई", "चैटजीपीटी", "क्वेन", "जेमिनी", "क्लॉड", "एंथ्रोपिक", "डीपसीक"),
    "bn": ("ওপেনএআই", "চ্যাটজিপিটি", "কোয়েন", "জেমিনি", "ক্লড", "অ্যানথ্রপিক", "ডিপসিক"),
    "ta": ("ஓபன்ஏஐ", "சாட்ஜிபிடி", "குவென்", "ஜெமினி", "கிளாட்", "ஆந்த்ரோபிக்", "டீப்சீக்"),
    "te": ("ఓపెన్ఏఐ", "చాట్జీపీటీ", "క్వెన్", "జెమిని", "క్లాడ్", "ఆంత్రోపిక్", "డీప్సీక్"),
    "kn": ("ಓಪನ್ಎಐ", "ಚಾಟ್ಜಿಪಿಟಿ", "ಕ್ವೆನ್", "ಜೆಮಿನಿ", "ಕ್ಲಾಡ್", "ಆಂಥ್ರೊಪಿಕ್", "ಡೀಪ್ಸೀಕ್"),
    "gu": ("ઓપનએઆઈ", "ચેટજીપીટી", "ક્વેન", "જેમિની", "ક્લોડ", "એન્થ્રોપિક", "ડીપસીક"),
}
SCRIPT = {"hi": "deva", "mr": "deva", "bn": "bn", "ta": "ta", "te": "te", "kn": "kn", "gu": "gu"}
LATIN_NAME = re.compile(r"(?<![A-Za-z])(?:Chat\s?GPT|GPT-\d|OpenAI|Claude|Anthropic|Gemini|Gemma|Qwen|Tongyi|DeepSeek"
                        r"|Mistral|Copilot|Grok|ChatGLM|Sarvam|Krutrim|MiniCPM|Nemotron)(?![A-Za-z])")
SENTENCE = re.compile(r"[^.!?।\n]+")
ZERO_WIDTH = dict.fromkeys(map(ord, "\u200b\u200c\u200d\ufeff"))
WORD = re.compile(r"[^\s,;:\"'“”‘’()\[\]{}]+")


def english_claim(text):
    """The first matched English self-identity phrase, or None."""
    for pattern in ENGLISH:
        hit = pattern.search(text or "")
        if hit:
            return hit.group(0)
    return None


def indic_claim(text, lang):
    """A sentence of ``text`` with a first-person pronoun of ``lang`` and another model's name, or None."""
    if lang not in FIRST_PERSON:
        return None
    pronouns = set(FIRST_PERSON[lang])
    names = TRANSLITERATED[SCRIPT[lang]]
    for sentence in SENTENCE.findall((text or "").translate(ZERO_WIDTH)):
        if pronouns.isdisjoint(WORD.findall(sentence)):
            continue
        if LATIN_NAME.search(sentence) or any(name in sentence for name in names):
            return sentence.strip()
    return None


def identity_hit(messages, lang):
    """(where, text) of the first foreign identity claim in a conversation, or None."""
    for m in messages:
        role = m.get("role")
        content = m.get("content") or ""
        if role == "system":
            hit = SYSTEM.search(content)
            if hit:
                return "system", hit.group(0)
        if role != "assistant":
            continue
        for field in ("reasoning_content", "think"):
            hit = english_claim(m.get(field))
            if hit:
                return "reasoning", hit
        original = m.get("source_content")
        hit = english_claim(original) if original else None
        if hit:
            return "source", hit
        hit = english_claim(content) or (indic_claim(content, lang) if lang != "en" and not original else None)
        if hit:
            return "answer", hit
    return None


def record_messages(record):
    return record.get("messages") or record.get("turns") or []


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("inputs", nargs="+", help="JSONL with messages or turns per record")
    parser.add_argument("--examples", type=int, default=5, help="sample hits printed per source")
    args = parser.parse_args()
    seen, hits, samples = Counter(), Counter(), defaultdict(list)
    for path in args.inputs:
        for line in open(path):
            if not line.strip():
                continue
            record = json.loads(line)
            key = f"{record.get('source', '?')}:{record.get('lang', '?')}"
            seen[key] += 1
            hit = identity_hit(record_messages(record), record.get("lang", "en"))
            if hit:
                hits[key] += 1
                if len(samples[key]) < args.examples:
                    samples[key].append({"id": record.get("id"), "where": hit[0], "text": hit[1][:200]})
    print(json.dumps({"rows": dict(sorted(seen.items())), "hits": dict(sorted(hits.items())),
                      "examples": samples}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
