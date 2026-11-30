"""Romanized-Indic chats: the user types without an Indic keyboard, the assistant replies in native script.

  roman_gen.py gen    OUT_DIR --budget-inr N
  roman_gen.py accept OUT_DIR RECORDS.jsonl

The user turn is Latin-script Hindi, Tamil, Bengali, Telugu, Kannada, Marathi or Gujarati,
often mixed with English and an address word (bro, da, yaar). The assistant answers in the
native script and leaves English technical terms unchanged. A conversation is kept only
when the user turn is mostly Latin and the assistant turn is in the target script. Records
set ``input_lang`` so the renderer treats the Latin text as that language and opens the
reasoning with "The language is Tamil, my response has to be in Tamil."
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
from pathlib import Path
import random
import time

from spark_cpt.target_language import SCRIPT_OF, script_counts

LANG = {"hi": "Hindi", "bn": "Bengali", "ta": "Tamil", "te": "Telugu", "kn": "Kannada",
        "mr": "Marathi", "gu": "Gujarati"}

TOPICS = (
    "a training run that is about to move to the next stage",
    "a phone that is slow after an update",
    "booking a train ticket for tomorrow morning",
    "a power cut during an online class",
    "whether to take an auto or the metro",
    "a friend who is late to a movie",
    "ordering food for the office",
    "a laptop that will not charge",
    "rain delaying a cricket match",
    "helping a parent join a video call",
    "a delivery that shows the wrong address",
    "choosing a plan for a new SIM",
    "a scooter that will not start",
    "rent due at the end of the week",
    "a group project and who writes the slides",
    "finding an ATM that still has cash",
    "a doctor appointment moved to the evening",
    "Wi-Fi dropping during a match stream",
    "packing for a one-day trip",
    "a wrong UPI payment to a friend",
    "the milk shop being shut",
    "a school fee receipt that did not arrive",
    "sharing a photo from the weekend",
    "a meeting moved from the office to a call",
    "the washing machine stopping halfway",
    "which charger fits this phone",
    "a cousin asking for notes before an exam",
    "traffic on the way to the station",
    "a subscription that renewed by itself",
    "the gas cylinder arriving late",
    "setting an alarm for a 6 am train",
    "a neighbour's dog barking at night",
    "splitting a dinner bill",
    "a password that stopped working",
    "whether the shop takes cards",
    "a child asking for the tablet",
)
ADDRESS = ("bro", "da", "yaar", "bhai", "anna", "macha", "machan", "guru", "dude")
SYSTEM = (
    "You write short training chats for an assistant used across India. The user types the requested "
    "Indian language in Latin script, the way people message without an Indic keyboard, and mixes in "
    "ordinary English words. Some user messages start with an address word such as bro, da, yaar, bhai, "
    "anna or macha. English technical terms stay in English in both turns. The assistant replies only in "
    "the native script, in a casual spoken register, and does not translate the address word into an "
    "unrelated word. Never mention that a topic or task was given. Each conversation has rationale_en: "
    "two plain English sentences on how the reply was worked out. Return JSON that matches the schema.")
TASK = (
    "Write 4 short two-turn conversations about this situation, in {lang}: {topic}. "
    "Each user turn is {lang} typed in Latin letters, with a few English words, and at least two of the "
    "four start with bro, da, yaar, bhai, anna or macha. Each assistant turn is {lang} in its native "
    "script only, casual, and keeps any English term from the user unchanged.")
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["conversations"], "properties": {
    "conversations": {"type": "array", "minItems": 4, "maxItems": 4, "items": {
        "type": "object", "additionalProperties": False, "required": ["turns", "rationale_en"], "properties": {
            "turns": {"type": "array", "minItems": 2, "maxItems": 2, "items": {
                "type": "object", "additionalProperties": False, "required": ["role", "content"],
                "properties": {"role": {"type": "string", "enum": ["user", "assistant"]},
                               "content": {"type": "string"}}}},
            "rationale_en": {"type": "string"}}}}}}


def latin_user(text):
    counts = script_counts(text)
    total = sum(counts.values())
    return total >= 12 and counts.get("Latin", 0) / total >= 0.75


def native_reply(text, lang):
    counts = script_counts(text)
    total = sum(counts.values())
    script = SCRIPT_OF[lang]
    return total >= 12 and counts.get(script, 0) / total >= 0.6


def keep(conv, lang):
    turns = conv.get("turns") or []
    if [t.get("role") for t in turns] != ["user", "assistant"]:
        return "shape"
    user, reply = ((t.get("content") or "").strip() for t in turns)
    if not user or not reply or not (conv.get("rationale_en") or "").strip():
        return "empty"
    if not latin_user(user):
        return "user_not_latin"
    if not native_reply(reply, lang):
        return "reply_not_native"
    return None


def request_body(seed, max_tokens):
    task = TASK.format(lang=LANG[seed["lang"]], topic=seed["topic"])
    return {"model": "sarvam-105b", "reasoning_effort": None, "temperature": 0.8, "max_tokens": max_tokens,
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": task}],
            "response_format": {"type": "json_schema", "json_schema": {"name": "conversations", "strict": True,
                                                                       "schema": SCHEMA}}}


def seeds():
    rows = []
    for lang in LANG:
        for k, topic in enumerate(TOPICS):
            rows.append({"id": f"roman-{lang}-{k:02d}", "lang": lang, "topic": topic})
    return rows


class Gen:
    def __init__(self, args):
        self.args = args
        self.out = Path(args.out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.usage_path = self.out / "usage.json"
        self.usage = json.loads(self.usage_path.read_text()) if self.usage_path.exists() else {
            "requests": 0, "ok": 0, "failed": 0, "prompt": 0, "cached": 0, "completion": 0}
        self.done = set()
        for path in self.out.glob("gen-*.jsonl"):
            self.done |= {json.loads(line)["id"] for line in path.open() if line.strip()}
        self.sinks = {}
        self.interval = 60 / args.rpm
        self.next_send = time.monotonic()
        self.lock = asyncio.Lock()

    def spend(self):
        u, a = self.usage, self.args
        return ((u["prompt"] - u["cached"]) * a.price_in + u["cached"] * a.price_cached
                + u["completion"] * a.price_out) / 1e6

    async def pace(self):
        async with self.lock:
            now = time.monotonic()
            wait = max(0.0, self.next_send - now)
            self.next_send = max(now, self.next_send) + self.interval
        await asyncio.sleep(wait)

    def write(self, seed, body, reply, usage):
        sink = self.sinks.setdefault(seed["lang"], (self.out / f"gen-{seed['lang']}.jsonl").open("a"))
        sink.write(json.dumps({"id": seed["id"], "lang": seed["lang"], "topic": seed["topic"],
                               "conversations": reply["conversations"], "usage": usage,
                               "request_sha256": hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()},
                              ensure_ascii=False) + "\n")
        sink.flush()

    async def one(self, session, seed):
        import aiohttp
        from spark_cpt.sarvam_gen import URL
        body = request_body(seed, self.args.max_tokens)
        for attempt in range(6):
            if self.spend() >= self.args.budget_inr:
                return
            await self.pace()
            try:
                async with session.post(URL, json=body, timeout=aiohttp.ClientTimeout(total=300)) as response:
                    text = await response.text()
                    if response.status in (429, 500, 502, 503, 504):
                        self.usage["requests"] += 1
                        await asyncio.sleep(min(120, 5 * 2 ** attempt) + random.random() * 3)
                        continue
                    if response.status != 200:
                        self.usage["requests"] += 1
                        self.usage["failed"] += 1
                        print("error", response.status, seed["id"], text[:160], flush=True)
                        return
                data = json.loads(text)
            except (aiohttp.ClientError, asyncio.TimeoutError, json.JSONDecodeError) as exc:
                print("retry", seed["id"], type(exc).__name__, flush=True)
                await asyncio.sleep(5 * 2 ** attempt)
                continue
            usage = data.get("usage") or {}
            cached = ((usage.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0
            self.usage["requests"] += 1
            self.usage["prompt"] += usage.get("prompt_tokens", 0)
            self.usage["cached"] += cached
            self.usage["completion"] += usage.get("completion_tokens", 0)
            try:
                reply = json.loads(data["choices"][0]["message"]["content"])
                assert len(reply["conversations"]) == 4
            except (ValueError, KeyError, TypeError, AssertionError):
                self.usage["failed"] += 1
                print("bad output", seed["id"], flush=True)
                return
            self.usage["ok"] += 1
            self.write(seed, body, reply, {"prompt": usage.get("prompt_tokens"), "cached": cached,
                                           "completion": usage.get("completion_tokens")})
            return
        self.usage["failed"] += 1

    async def main(self):
        import aiohttp
        from spark_cpt.sarvam_gen import api_key
        todo = [seed for seed in seeds() if seed["id"] not in self.done]
        if self.args.limit:
            todo = todo[:self.args.limit]
        print(f"{len(todo)} topics to generate, {len(self.done)} already done", flush=True)
        queue = asyncio.Queue()
        for seed in todo:
            queue.put_nowait(seed)
        key = api_key()
        headers = {"api-subscription-key": key, "Authorization": f"Bearer {key}", "Content-Type": "application/json"}

        async def worker(session):
            while True:
                seed = await queue.get()
                try:
                    await self.one(session, seed)
                finally:
                    queue.task_done()

        async with aiohttp.ClientSession(headers=headers) as session:
            workers = [asyncio.create_task(worker(session)) for _ in range(self.args.concurrency)]
            await queue.join()
            for task in workers:
                task.cancel()
        for sink in self.sinks.values():
            sink.close()
        self.usage_path.write_text(json.dumps(self.usage | {"spend_inr_pre_gst": round(self.spend(), 2)}, indent=1))
        print(json.dumps(self.usage | {"spend_inr_pre_gst": round(self.spend(), 2)}), flush=True)


def accept(out_dir, records_path):
    from collections import Counter
    stats = Counter()
    kept = 0
    with open(records_path, "w") as out:
        for path in sorted(Path(out_dir).glob("gen-*.jsonl")):
            for line in path.open():
                if not line.strip():
                    continue
                record = json.loads(line)
                for n, conv in enumerate(record["conversations"]):
                    reason = keep(conv, record["lang"])
                    stats[f"{record['lang']}/{reason or 'keep'}"] += 1
                    if reason:
                        continue
                    user, reply = conv["turns"]
                    kept += 1
                    if any(word in user["content"].lower() for word in ADDRESS):
                        stats["address_word"] += 1
                    out.write(json.dumps({
                        "id": f"{record['id']}-{n}", "lang": record["lang"], "source": "roman_indic",
                        "input_lang": record["lang"],
                        "turns": [{"role": "user", "content": user["content"].strip()},
                                  {"role": "assistant", "content": reply["content"].strip(),
                                   "think": conv["rationale_en"].strip()}]}, ensure_ascii=False) + "\n")
    print(json.dumps({"kept": kept, "stats": dict(sorted(stats.items()))}, indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    gen = sub.add_parser("gen")
    gen.add_argument("out")
    gen.add_argument("--budget-inr", type=float, required=True)
    gen.add_argument("--limit", type=int, default=0)
    gen.add_argument("--rpm", type=float, default=15)
    gen.add_argument("--concurrency", type=int, default=6)
    gen.add_argument("--max-tokens", type=int, default=4096)
    gen.add_argument("--price-in", type=float, default=10.0)
    gen.add_argument("--price-cached", type=float, default=0.25)
    gen.add_argument("--price-out", type=float, default=25.0)
    acc = sub.add_parser("accept")
    acc.add_argument("out_dir")
    acc.add_argument("records")
    args = parser.parse_args()
    if args.cmd == "gen":
        asyncio.run(Gen(args).main())
    else:
        accept(args.out_dir, args.records)


if __name__ == "__main__":
    main()
