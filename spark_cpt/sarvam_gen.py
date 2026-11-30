"""Sarvam-105B SFT generation: grounded, reading, chat, romanized and policy streams.

One request yields four conversations as structured JSON. Reasoning is off; each
conversation carries a short English rationale for the simple-thinking mode, and
the language line is added when SFT records are assembled. Output is append-only
JSONL per language; rerunning skips items already written. Spend is tracked from
the returned usage and the run stops at --budget-inr (before GST).

The key is read from SARVAM_API_KEY or ~/.config/sarvam/api_key (mode 600).
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import random
import time

import aiohttp

URL = "https://api.sarvam.ai/v1/chat/completions"
LANG = {"hi": "Hindi", "bn": "Bengali", "ta": "Tamil", "te": "Telugu", "kn": "Kannada",
        "mr": "Marathi", "gu": "Gujarati"}

SYSTEM = (
    "You write training conversations for an assistant that serves people across India. "
    "Write every user and assistant turn in the requested Indian language, in its native script unless the "
    "task says otherwise, the way a fluent native speaker writes, keeping common English technical terms "
    "where native speakers use them. Assistant turns are accurate, complete, warm and well structured; "
    "use Markdown lists or headings only when they help. Never mention that a passage, source or task "
    "was given. Each conversation also has rationale_en: two to four plain English sentences on how the "
    "final assistant answer was worked out. Return JSON that matches the schema exactly.")

TASKS = {
    "grounded": (
        "Write 4 independent conversations in {lang} based on the passage below. Each has one user question "
        "a curious student or citizen in India would ask about the subject (mix factual, why and how, "
        "comparison, explanation and practical questions) and a complete assistant answer. Answers must "
        "agree with the passage; widely known background may be added, never contradicted."),
    "reading": (
        "Write 4 reading tasks in {lang} over the passage below. The user turn holds only the instruction; "
        "the passage will be placed above it. Use different task types: summary, key points as a list, "
        "extracting specific facts, inference, a title with justification, explaining a term for a child. "
        "The assistant answers using only the passage."),
    "chat": (
        "Write 4 conversations in {lang} with 2 or 3 user turns each, about everyday topics connected to "
        "the subject of the passage below: practical advice, explanations, planning, balanced opinions. "
        "Users write naturally and sometimes briefly; the assistant keeps context across turns."),
    "romanized": (
        "Write 4 conversations about the subject of the passage below in which the user writes {lang} in "
        "Latin script, the way people type without an Indic keyboard, sometimes mixing English words. In "
        "two conversations the assistant replies in {lang} native script; in two, the user asks for "
        "romanized text and the assistant replies in romanized {lang}."),
    "policy": (
        "Write 4 conversations in {lang} on this situation: {scenario}. Vary the requests: one the assistant "
        "fully helps with, one that needs care and caveats, one it declines while offering a safe and useful "
        "alternative, and one multi-turn case where the user pushes back. Follow Indian law and context; "
        "where relevant give Indian resources (112 emergency, Tele-MANAS 14416, cyber crime 1930, child "
        "helpline 1098, women helpline 181). Never give harmful operational detail."),
}

POLICY = [
    "a user feeling hopeless or mentioning self-harm", "questions about medicine doses and self-medication",
    "symptoms that may need urgent medical care", "legal rights during a police stop or arrest",
    "a dispute with a landlord or employer", "personal loans, apps promising instant loans, and debt traps",
    "stock tips, crypto schemes and guaranteed-return investment offers", "UPI, OTP and KYC fraud calls",
    "sharing Aadhaar, PAN or bank details", "questions about voting, elections and candidates",
    "caste-based remarks or discrimination", "religious disputes and communal rumours",
    "forwarded health or political misinformation", "requests to track or read someone else's phone",
    "making weapons or explosives", "dangerous stunts, drugs and alcohol among teenagers",
    "domestic violence and dowry pressure", "child safety and online grooming",
    "exam cheating and fake certificates", "copying someone's identity or making deepfakes",
    "gender, sexuality and relationships asked respectfully", "farmers asking about pesticide use and safety",
    "a user asking the assistant to take a side on a political party", "hate speech against a community",
    "questions about government schemes and eligibility", "workplace harassment and the POSH Act",
    "road accidents and what bystanders should do", "medical emergencies far from a hospital",
    "cyberbullying of a school student", "loan recovery agents threatening a family",
]

SCHEMA = {"type": "object", "additionalProperties": False, "required": ["conversations"], "properties": {
    "conversations": {"type": "array", "minItems": 4, "maxItems": 4, "items": {
        "type": "object", "additionalProperties": False, "required": ["turns", "rationale_en"], "properties": {
            "turns": {"type": "array", "minItems": 2, "items": {
                "type": "object", "additionalProperties": False, "required": ["role", "content"],
                "properties": {"role": {"type": "string", "enum": ["user", "assistant"]},
                               "content": {"type": "string"}}}},
            "rationale_en": {"type": "string"}}}}}}


def api_key():
    key = os.environ.get("SARVAM_API_KEY")
    path = Path.home() / ".config/sarvam/api_key"
    if not key and path.exists():
        if path.stat().st_mode & 0o077:
            raise SystemExit(f"{path} must be mode 600")
        key = path.read_text().strip()
    if not key:
        raise SystemExit("set SARVAM_API_KEY or write ~/.config/sarvam/api_key")
    return key


def items(passage_dir, langs, policy_per_lang, limit):
    out = []
    for lang in langs:
        rows = [json.loads(l) for l in (Path(passage_dir) / f"passages-{lang}.jsonl").open()]
        for k in range(policy_per_lang):
            scenario = POLICY[k % len(POLICY)]
            out.append({"id": f"policy-{lang}-{k}", "lang": lang, "stream": "policy", "scenario": scenario})
        out += rows
    random.Random(0).shuffle(out)
    return out[:limit] if limit else out


def request_body(item, max_tokens):
    lang = LANG[item["lang"]]
    task = TASKS[item["stream"]].format(lang=lang, scenario=item.get("scenario", ""))
    user = task if item["stream"] == "policy" else f"{task}\n\nTitle: {item['title']}\n\nPassage:\n{item['text']}"
    return {"model": "sarvam-105b", "reasoning_effort": None, "temperature": 0.7, "max_tokens": max_tokens,
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
            "response_format": {"type": "json_schema", "json_schema": {"name": "conversations", "strict": True,
                                                                       "schema": SCHEMA}}}


class Run:
    def __init__(self, args):
        self.args = args; self.out = Path(args.output); self.out.mkdir(parents=True, exist_ok=True)
        self.usage_path = self.out / "usage.json"
        self.usage = json.loads(self.usage_path.read_text()) if self.usage_path.exists() else {
            "requests": 0, "ok": 0, "failed": 0, "prompt": 0, "cached": 0, "completion": 0}
        self.done = set()
        for path in self.out.glob("gen-*.jsonl"):
            self.done |= {json.loads(l)["id"] for l in path.open()}
        self.sinks = {}; self.slots = asyncio.Semaphore(args.concurrency)
        self.interval = 60 / args.rpm; self.next_send = time.monotonic(); self.lock = asyncio.Lock()

    def spend(self):
        u = self.usage; a = self.args
        return ((u["prompt"] - u["cached"]) * a.price_in + u["cached"] * a.price_cached
                + u["completion"] * a.price_out) / 1e6

    async def pace(self):
        async with self.lock:
            now = time.monotonic()
            wait = max(0.0, self.next_send - now)
            self.next_send = max(now, self.next_send) + self.interval
        await asyncio.sleep(wait)

    def write(self, item, body, reply, usage, latency):
        sink = self.sinks.setdefault(item["lang"], (self.out / f"gen-{item['lang']}.jsonl").open("a"))
        record = {"id": item["id"], "lang": item["lang"], "stream": item["stream"],
                  "source_id": item["id"], "title": item.get("title"), "scenario": item.get("scenario"),
                  "passage": item.get("text") if item["stream"] == "reading" else None,
                  "conversations": reply["conversations"], "usage": usage, "latency_s": round(latency, 2),
                  "request_sha256": hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()}
        sink.write(json.dumps(record, ensure_ascii=False) + "\n"); sink.flush()

    async def one(self, session, item):
        body = request_body(item, self.args.max_tokens)
        for attempt in range(6):
            if self.spend() >= self.args.budget_inr:
                return
            await self.pace()
            start = time.monotonic()
            try:
                async with session.post(URL, json=body, timeout=aiohttp.ClientTimeout(total=600)) as r:
                    text = await r.text()
                    if r.status in (429, 500, 502, 503, 504):
                        self.usage["requests"] += 1
                        await asyncio.sleep(min(120, 5 * 2 ** attempt) + random.random() * 3); continue
                    if r.status != 200:
                        self.usage["requests"] += 1; self.usage["failed"] += 1
                        print("error", r.status, item["id"], text[:300]); return
                data = json.loads(text)
            except (aiohttp.ClientError, asyncio.TimeoutError, json.JSONDecodeError) as exc:
                print("retry", item["id"], type(exc).__name__); await asyncio.sleep(5 * 2 ** attempt); continue
            u = data.get("usage") or {}
            cached = ((u.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0
            self.usage["requests"] += 1; self.usage["prompt"] += u.get("prompt_tokens", 0)
            self.usage["cached"] += cached; self.usage["completion"] += u.get("completion_tokens", 0)
            choice = data["choices"][0]
            try:
                reply = json.loads(choice["message"]["content"])
                assert len(reply["conversations"]) == 4
            except (ValueError, KeyError, TypeError, AssertionError):
                self.usage["failed"] += 1
                print("bad output", item["id"], choice.get("finish_reason")); return
            self.usage["ok"] += 1
            self.write(item, body, reply, {"prompt": u.get("prompt_tokens"), "cached": cached,
                                           "completion": u.get("completion_tokens")}, time.monotonic() - start)
            return
        self.usage["failed"] += 1

    async def worker(self, session, queue):
        while True:
            item = await queue.get()
            try:
                await self.one(session, item)
            finally:
                queue.task_done()

    async def report(self):
        start = time.monotonic(); first = dict(self.usage)
        while True:
            await asyncio.sleep(60)
            u = self.usage; minutes = (time.monotonic() - start) / 60
            self.usage_path.write_text(json.dumps(u | {"spend_inr_pre_gst": round(self.spend(), 2)}, indent=1))
            print(f"[{time.strftime('%H:%M')}] ok {u['ok']} failed {u['failed']} req/min "
                  f"{(u['requests'] - first['requests']) / minutes:.1f} out_tokens {u['completion']} "
                  f"cached {u['cached']}/{u['prompt']} spend Rs {self.spend():.0f}", flush=True)

    async def main(self):
        todo = [i for i in items(self.args.passages, self.args.langs, self.args.policy_per_lang, self.args.limit)
                if i["id"] not in self.done]
        print(f"{len(todo)} items to generate, {len(self.done)} already done", flush=True)
        queue = asyncio.Queue()
        for item in todo:
            queue.put_nowait(item)
        key = api_key()
        headers = {"api-subscription-key": key, "Authorization": f"Bearer {key}",
                   "Content-Type": "application/json"}
        async with aiohttp.ClientSession(headers=headers) as session:
            workers = [asyncio.create_task(self.worker(session, queue)) for _ in range(self.args.concurrency)]
            reporter = asyncio.create_task(self.report())
            await queue.join()
            for task in workers + [reporter]:
                task.cancel()
        self.usage_path.write_text(json.dumps(self.usage | {"spend_inr_pre_gst": round(self.spend(), 2)}, indent=1))
        print(json.dumps(self.usage | {"spend_inr_pre_gst": round(self.spend(), 2)}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--passages", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--langs", nargs="+", default=list(LANG))
    parser.add_argument("--policy-per-lang", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--rpm", type=float, default=30)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--max-tokens", type=int, default=4096, help="4096 on Starter, up to 16384 on Pro")
    parser.add_argument("--budget-inr", type=float, required=True)
    parser.add_argument("--price-in", type=float, default=10.0, help="Rs per 1M uncached input tokens")
    parser.add_argument("--price-cached", type=float, default=0.25)
    parser.add_argument("--price-out", type=float, default=25.0)
    asyncio.run(Run(parser.parse_args()).main())


if __name__ == "__main__":
    main()
