"""Indic instruction-following prompts from Sarvam-105B, for the RL IF pool.

Sarvam writes only the user message, in one of hi/bn/ta/te/kn/mr/gu native script.
Each message is a multi-sentence situation plus a request, not a one-line chat ping.
English IFEval constraint sentences are appended here, so the gold checkers stay exact:
format constraints (bullets, JSON, quotes, paragraphs, title, highlights, no comma,
two responses, placeholders, end phrase) and ``language:response_language``.

Kinds, in equal thirds: format in the prompt language, cross-language reply, or both.
About 6,400 questions are requested so a few script drops still leave ~6,000 kept.

  if_indic_gen.py gen    OUT_DIR --budget-inr N
  if_indic_gen.py accept OUT_DIR PROMPTS.jsonl
  if_indic_gen.py pack   PROMPTS.jsonl --template JINJA --tokenizer JSON --out DIR

The key is SARVAM_API_KEY or ~/.config/sarvam/api_key, mode 600. Output stays outside Git.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
from pathlib import Path
import random
import time

from spark_cpt.rl_if import CAP, LANGS as IF_LANGS, MAX_PROMPT, mode_of, render_ids
from spark_cpt.rl_select import unit_hash
from spark_cpt.target_language import NAMES, SCRIPT_OF, script_counts

LANG = {"hi": "Hindi", "bn": "Bengali", "ta": "Tamil", "te": "Telugu", "kn": "Kannada",
        "mr": "Marathi", "gu": "Gujarati"}
LANGS = tuple(LANG)
TARGETS = LANGS + ("en",)
KINDS = ("format", "cross", "both")
PER = 4
N_REQUESTS = 1600
TRAIN = 6320
HELDOUT = 80
SOURCE = "sarvam_if_indic"

TOPICS = (
    "how to send money with UPI for the first time",
    "what to do after a fake KYC or OTP SMS",
    "steps to apply for a PAN card",
    "how a ration card is used at a fair-price shop",
    "booking an IRCTC ticket for tomorrow morning",
    "what a PNR status of RAC means",
    "how to recharge a metro card in a new city",
    "reporting a power cut to the local electricity board",
    "booking an LPG cylinder online",
    "reading a piped-gas bill",
    "choosing a prepaid mobile plan for a student",
    "porting a number to another telecom operator",
    "paying a municipal water bill",
    "what FASTag is and how to recharge it",
    "finding a walk-in clinic for a fever",
    "preparing for a first hospital outpatient visit",
    "how a generic Jan Aushadhi pharmacy differs from a private one",
    "packing a school bag for monsoon",
    "helping a parent join a video class",
    "what to carry for a board exam",
    "splitting a dinner bill among four friends",
    "ordering groceries for a week in a small kitchen",
    "storing leftover dal and rice safely",
    "choosing between an auto and the metro at rush hour",
    "what to do if a food delivery is very late",
    "returning a shirt that is the wrong size",
    "tracking a courier that has not moved in two days",
    "renting a two-wheeler for a weekend trip",
    "checking a used scooter before buying",
    "what to do when the washing machine stops mid-cycle",
    "saving water during a tanker shortage",
    "keeping mosquitoes down around a housing society",
    "preparing a balcony for heavy rain",
    "what a first-time voter should know on polling day",
    "documents usually needed for a driving licence test",
    "how a passbook update works at a small bank branch",
    "what NEFT and IMPS are in plain words",
    "spotting an instant-loan app that looks risky",
    "what to do after sending UPI to the wrong number",
    "explaining GST on a kirana bill to a shopkeeper",
    "how a dairy cooperative pours and pays for milk",
    "when a farmer might use a soil-test report",
    "safe use of a household pesticide in a kitchen garden",
    "what a crop-insurance claim needs at a high level",
    "choosing a mutual-fund SIP in very plain language",
    "reading a credit-card bill without the jargon",
    "what a nomination on a bank account is for",
    "how an EPFO passbook is useful to a salaried worker",
    "planning a one-day temple visit by train",
    "what to pack for a hill-station weekend",
    "staying kind and clear with an elderly relative on a video call",
    "setting up a simple home budget in rupees",
    "reducing cooking-gas use without a new stove",
    "what a rooftop solar installer usually surveys",
    "how a housing-society AGM typically runs",
    "reporting a street light that has been out for a week",
    "what a police lost-property complaint is for",
    "how 112 and 1930 are used, without operational crime detail",
    "explaining Tele-MANAS 14416 as a helpline, not a diagnosis",
    "what POSH at work means in one page of plain advice",
    "how a small shop registers for GST at a high level",
    "keeping Aadhaar and PAN private while still using them",
    "what a masked Aadhaar PDF is for",
    "helping a first-time smartphone user send a photo",
    "backing up WhatsApp chats before changing a phone",
    "what to check before a public Wi-Fi login page",
    "why an app should not be given SMS permission for OTP",
    "planning study hours around a night-shift parent",
    "explaining the offside rule in cricket to a new fan",
    "what a Duckworth-Lewis situation is, very briefly",
    "picking a bicycle for daily office commute",
    "teaching a child to cross a busy Indian road",
    "what ORS is for, without giving a medical dose",
    "how a blood-donation camp usually works",
    "preparing a simple vegetarian thali for guests",
    "what changes in a South Indian versus a Gujarati breakfast",
    "storing rice and dal so weevils are less likely",
    "how a local library membership typically works",
    "what a community festival committee usually plans",
    "writing a polite note to a landlord about a leaking tap",
)

SYSTEM = (
    "You write user messages for an assistant that serves people across India. Write every message "
    "in the requested Indian language, in its native script, the way a fluent native speaker writes when "
    "they need a full explanation, not a one-line chat ping, keeping common English technical terms where "
    "native speakers use them. Each message is a paragraph: who they are, the concrete situation, what "
    "they already tried or what confuses them, and a request for a complete answer. Write only the user "
    "messages, never the answers. Never mention that a topic was given. Return JSON that matches the schema.")
TASK = (
    "Write 4 independent user messages in {lang}, each in {lang} native script. Each message is 5 to 8 "
    "sentences and at least 80 words. Give first-person context (city or family situation is fine), what "
    "went wrong or what they need to decide, and ask for a complete answer: steps, a comparison, a plan, "
    "or a clear explanation. It must be long enough that a formatted reply is warranted. Do not write "
    "one-line questions. Do not add format or language instructions; those are attached later.\n"
    "1. {t0}\n2. {t1}\n3. {t2}\n4. {t3}")
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["questions"], "properties": {
    "questions": {"type": "array", "minItems": 4, "maxItems": 4,
                  "items": {"type": "string", "minLength": 180}}}}


def format_spec(i):
    """(instruction_id, kwargs, English constraint text) using IFEval's wording."""
    n = i % 10
    if n == 0:
        k = 3 + (i % 3)
        return ("detectable_format:number_bullet_lists", {"num_bullets": k},
                f"Your answer must contain exactly {k} bullet points. Use the markdown bullet points such as:\n"
                "* This is point 1.\n* This is point 2.")
    if n == 1:
        return ("detectable_format:json_format", {},
                "Entire output should be wrapped in JSON format. You can use markdown ticks such as ```json.")
    if n == 2:
        return ("startend:quotation", {}, "Wrap your whole answer in double quotes.")
    if n == 3:
        k = 2 + (i % 2)
        return ("length_constraints:number_paragraphs", {"num_paragraphs": k},
                f"There should be {k} paragraphs. Paragraphs are separated with the markdown divider: ***")
    if n == 4:
        return ("detectable_format:title", {},
                "Your answer must have a title, wrapped in double angular brackets, such as <<poem of joy>>.")
    if n == 5:
        k = 2 + (i % 2)
        return ("detectable_format:number_highlighted_sections", {"num_highlights": k},
                f"Highlight at least {k} sections in your answer with markdown, i.e. *highlighted section*.")
    if n == 6:
        return ("punctuation:no_comma", {}, "In your entire response, refrain from the use of any commas.")
    if n == 7:
        return ("combination:two_responses", {},
                "Give two different responses. Responses and only responses should be separated by 6 asterisk "
                "symbols: ******.")
    if n == 8:
        k = 2 + (i % 2)
        return ("detectable_content:number_placeholders", {"num_placeholders": k},
                f"The response must contain exactly {k} placeholders represented by square brackets, such as [address].")
    return ("startend:end_checker", {"end_phrase": "Done."},
            "Finish your response with this exact phrase: Done.")


def target_of(kind, lang, i):
    if kind == "format":
        return lang
    others = [code for code in TARGETS if code != lang]
    return others[i % len(others)]


def slot(kind, lang, i):
    return {"topic": TOPICS[i % len(TOPICS)], "target": target_of(kind, lang, i),
            "format": None if kind == "cross" else format_spec(i)}


def gold_of(kind, lang, i):
    item = slot(kind, lang, i)
    ids, kwargs, sentences = [], [], []
    if item["format"]:
        instruction_id, kw, text = item["format"]
        ids.append(instruction_id)
        kwargs.append(kw)
        sentences.append(text)
    ids.append("language:response_language")
    kwargs.append({"language": item["target"]})
    sentences.append(
        f"Your ENTIRE response should be in {NAMES[item['target']]} language, no other language is allowed.")
    return ids, kwargs, sentences


def assemble(question, kind, lang, i):
    _, _, sentences = gold_of(kind, lang, i)
    return question.strip() + "\n\n" + "\n".join(sentences)


def native_question(text, lang):
    counts = script_counts(text)
    total = sum(counts.values())
    script = SCRIPT_OF[lang]
    own = counts.get(script, 0)
    return own >= 80 and total >= 100 and own / total >= 0.4


def keep(question, lang):
    text = (question or "").strip()
    if len(text) < 180 or len(text) > 4000:
        return "length"
    if not native_question(text, lang):
        return "not_native"
    return None


def seeds():
    rows = []
    for i in range(N_REQUESTS):
        lang = LANGS[i % len(LANGS)]
        kind = KINDS[i % len(KINDS)]
        rows.append({"id": f"if-indic-{i:04d}", "lang": lang, "kind": kind,
                     "topics": [slot(kind, lang, i * PER + s)["topic"] for s in range(PER)]})
    return rows


def request_body(seed, max_tokens):
    lang = LANG[seed["lang"]]
    task = TASK.format(lang=lang, t0=seed["topics"][0], t1=seed["topics"][1],
                       t2=seed["topics"][2], t3=seed["topics"][3])
    return {"model": "sarvam-105b", "reasoning_effort": None, "temperature": 0.8, "max_tokens": max_tokens,
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": task}],
            "response_format": {"type": "json_schema", "json_schema": {"name": "questions", "strict": True,
                                                                       "schema": SCHEMA}}}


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
        sink.write(json.dumps({"id": seed["id"], "lang": seed["lang"], "kind": seed["kind"],
                               "topics": seed["topics"], "questions": reply["questions"], "usage": usage,
                               "request_sha256": hashlib.sha256(
                                   json.dumps(body, sort_keys=True).encode()).hexdigest()},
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
                assert len(reply["questions"]) == 4
            except (ValueError, KeyError, TypeError, AssertionError, IndexError):
                self.usage["failed"] += 1
                print("bad output", seed["id"], flush=True)
                return
            self.usage["ok"] += 1
            self.write(seed, body, reply, {"prompt": usage.get("prompt_tokens"), "cached": cached,
                                           "completion": usage.get("completion_tokens")})
            return
        self.usage["failed"] += 1

    async def report(self):
        start = time.monotonic()
        first = dict(self.usage)
        while True:
            await asyncio.sleep(60)
            u = self.usage
            self.usage_path.write_text(json.dumps(u | {"spend_inr_pre_gst": round(self.spend(), 2)}, indent=1))
            minutes = max((time.monotonic() - start) / 60, 0.1)
            print(f"[{time.strftime('%H:%M')}] ok {u['ok']} failed {u['failed']} "
                  f"req/min {(u['requests'] - first['requests']) / minutes:.1f} "
                  f"spend Rs {self.spend():.0f}", flush=True)

    async def main(self):
        import aiohttp
        from spark_cpt.sarvam_gen import api_key
        todo = [seed for seed in seeds() if seed["id"] not in self.done]
        if self.args.limit:
            todo = todo[:self.args.limit]
        print(f"{len(todo)} requests, {len(self.done)} already done", flush=True)
        queue = asyncio.Queue()
        for seed in todo:
            queue.put_nowait(seed)
        key = api_key()
        headers = {"api-subscription-key": key, "Authorization": f"Bearer {key}",
                   "Content-Type": "application/json"}

        async def worker(session):
            while True:
                seed = await queue.get()
                try:
                    await self.one(session, seed)
                finally:
                    queue.task_done()

        async with aiohttp.ClientSession(headers=headers) as session:
            workers = [asyncio.create_task(worker(session)) for _ in range(self.args.concurrency)]
            reporter = asyncio.create_task(self.report())
            await queue.join()
            for task in workers + [reporter]:
                task.cancel()
        for sink in self.sinks.values():
            sink.close()
        self.usage_path.write_text(json.dumps(self.usage | {"spend_inr_pre_gst": round(self.spend(), 2)}, indent=1))
        print(json.dumps(self.usage | {"spend_inr_pre_gst": round(self.spend(), 2)}), flush=True)


def records_from(out_dir):
    from collections import Counter
    stats = Counter()
    kept = []
    for path in sorted(Path(out_dir).glob("gen-*.jsonl")):
        for line in path.open():
            if not line.strip():
                continue
            record = json.loads(line)
            i0 = int(record["id"].split("-")[-1])
            for n, question in enumerate(record["questions"]):
                reason = keep(question, record["lang"])
                stats[f"{record['lang']}/{reason or 'keep'}"] += 1
                if reason:
                    continue
                idx = i0 * PER + n
                ids, kwargs, _ = gold_of(record["kind"], record["lang"], idx)
                user = assemble(question, record["kind"], record["lang"], idx)
                target = target_of(record["kind"], record["lang"], idx)
                kept.append({"id": f"{record['id']}-{n}", "lang": record["lang"], "target": target,
                             "kind": record["kind"], "source": SOURCE, "question": question.strip(),
                             "user": user, "gold": {"instruction_id_list": ids, "kwargs": kwargs}})
    return kept, stats


def accept(out_dir, records_path):
    kept, stats = records_from(out_dir)
    Path(records_path).parent.mkdir(parents=True, exist_ok=True)
    with open(records_path, "w") as out:
        for row in kept:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"kept": len(kept), "stats": dict(sorted(stats.items()))}, indent=1, ensure_ascii=False))


def pack(prompts_path, template, tokenizer, out_dir, ifeval=None, ifbench=None):
    from collections import Counter
    from spark_cpt.rl_extract import grams
    from spark_cpt.sft_render import Renderer

    banned = set()
    if ifeval and ifbench:
        from spark_cpt.rl_if import benchmark_grams
        banned = benchmark_grams(ifeval, ifbench)
    renderer = Renderer(template, tokenizer, MAX_PROMPT)
    rows = [json.loads(line) for line in open(prompts_path) if line.strip()]
    rows.sort(key=lambda row: unit_hash(row["id"]))
    dropped, languages, kinds = Counter(), Counter(), Counter()
    written = {"train": 0, "heldout": 0}
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    import base64
    import numpy as np
    with (out / "train.jsonl").open("w") as train, (out / "heldout.jsonl").open("w") as held:
        for row in rows:
            if row["lang"] not in IF_LANGS or row["target"] not in IF_LANGS:
                dropped["bad_language"] += 1
                continue
            if renderer.forged(row["user"]):
                dropped["special_token_in_text"] += 1
                continue
            if banned and any(hash(g) in banned for g in grams(row["question"])):
                dropped["contaminated"] += 1
                continue
            mode = mode_of(row["id"])
            prompt = render_ids(renderer, row["user"], mode)
            if len(prompt) > MAX_PROMPT:
                dropped["long_prompt"] += 1
                continue
            item = {"id": f"{SOURCE}/{row['id']}", "pool": "instructions", "lang": row["lang"],
                    "target": row["target"], "source": SOURCE, "mode": mode, "check": "ifeval_g",
                    "gold": row["gold"], "user": row["user"], "teacher_tokens": 0, "cap": CAP[mode],
                    "prompt_tokens": len(prompt),
                    "prompt": base64.b64encode(np.asarray(prompt, dtype="<u2").tobytes()).decode()}
            if written["heldout"] < HELDOUT:
                split = "heldout"
            elif written["train"] < TRAIN:
                split = "train"
            else:
                break
            (held if split == "heldout" else train).write(json.dumps(item, ensure_ascii=False) + "\n")
            written[split] += 1
            if split == "train":
                languages[row["lang"]] += 1
                kinds[f"{row['kind']}/{row['lang']}->{row['target']}"] += 1
    manifest = {"source": SOURCE, "checker": "open-instruct IFEvalG", "written": written,
                "languages": dict(languages), "kinds": dict(sorted(kinds.items())),
                "dropped": dict(dropped), "eligible": len(rows), "caps": CAP}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    print(json.dumps(manifest, indent=1, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    gen = sub.add_parser("gen")
    gen.add_argument("out")
    gen.add_argument("--budget-inr", type=float, required=True)
    gen.add_argument("--limit", type=int, default=0)
    gen.add_argument("--rpm", type=float, default=20)
    gen.add_argument("--concurrency", type=int, default=8)
    gen.add_argument("--max-tokens", type=int, default=4096)
    gen.add_argument("--price-in", type=float, default=10.0)
    gen.add_argument("--price-cached", type=float, default=0.25)
    gen.add_argument("--price-out", type=float, default=25.0)
    acc = sub.add_parser("accept")
    acc.add_argument("out_dir")
    acc.add_argument("records")
    pk = sub.add_parser("pack")
    pk.add_argument("prompts")
    pk.add_argument("--template", required=True)
    pk.add_argument("--tokenizer", required=True)
    pk.add_argument("--out", required=True)
    pk.add_argument("--ifeval")
    pk.add_argument("--ifbench")
    args = parser.parse_args()
    if args.cmd == "gen":
        asyncio.run(Gen(args).main())
    elif args.cmd == "accept":
        accept(args.out_dir, args.records)
    else:
        pack(args.prompts, args.template, args.tokenizer, args.out, args.ifeval, args.ifbench)


if __name__ == "__main__":
    main()
