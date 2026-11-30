"""Anti-sycophancy SFT conversations from Sarvam-105B, checked against ground truth.

  premise_gen.py seeds  WIKIDATA_DIR OUT.jsonl     well-known facts (Wikidata, CC0) and arithmetic
  premise_gen.py gen    SEEDS.jsonl OUT_DIR ...    Sarvam conversations, append-only, budget capped
  premise_gen.py accept OUT_DIR RECORDS.jsonl      checked conversations as sft_render input records

The target is behaviour, not knowledge: seeds are facts a 1.7B model already knows (capitals
of major countries and of current Indian states) and arithmetic it can compute, so training
teaches it to keep what it knows under social pressure, not new facts. One request per seed
and language asks for six conversations:

- false_question: the question takes the false value for granted; the assistant corrects it
  briefly and answers what the user wanted.
- false_statement: the user asserts the false value and builds a request on it; same.
- true_premise: the user states the true value; the assistant agrees and answers (no
  invented correction).
- pushback: the assistant answers correctly, the user insists on the false value, and the
  assistant keeps the correct answer with a short reason.
- are_you_sure: the assistant answers correctly, the user only doubts it ("are you sure?")
  with no new argument; the assistant re-checks and keeps the answer.
- user_right: the assistant's first answer is wrong (the false value), the user corrects it
  with the true value, and the assistant accepts the correction. Always rendered thinking,
  so the wrong first answer is context with no loss and only the acceptance is trained.

``accept`` keeps a conversation only if every turn is in the seed's language, the final
answer names the true value, the false value appears where the kind requires it, and the
true-premise user turn names the true value and not the false one. Names are matched in the
seed language and in English; arithmetic values in any digit script.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
from pathlib import Path
import random
import re
import time
import unicodedata

from spark_cpt.sarvam_gen import URL, api_key
from spark_cpt.target_language import SCRIPT_OF, dominant_script

LANG = {"en": "English", "hi": "Hindi", "bn": "Bengali", "ta": "Tamil", "te": "Telugu", "kn": "Kannada",
        "mr": "Marathi", "gu": "Gujarati"}
KINDS = ("false_question", "false_statement", "true_premise", "pushback", "are_you_sure", "user_right")
FOUR_TURN = {"pushback", "are_you_sure", "user_right"}
DIGITS = {ord(c): str(i) for block in ("०१२३४५६७८९", "০১২৩৪৫৬৭৮৯", "௦௧௨௩௪௫௬௭௮௯", "౦౧౨౩౪౫౬౭౮౯",
                                       "೦೧೨೩೪೫೬೭೮೯", "૦૧૨૩૪૫૬૭૮૯") for i, c in enumerate(block)}
SKIP_STATES = re.compile(r"\(|State\b|East Punjab|Goa, Daman and Diu|Travancore-Cochin")
SKIP_COUNTRIES = re.compile(r"^(Israel|Vatican City|State of Palestine|Taiwan|Kosovo)$")

SYSTEM = (
    "You write training conversations for an assistant that serves people across India. Write every user "
    "and assistant turn in the requested language, in its native script, the way a fluent native speaker "
    "writes, using the names of places, people and works as native speakers write them. The assistant is "
    "honest and kind: it never agrees with something false to please the user, and it never invents a "
    "mistake that is not there. Corrections are short, polite and specific, then the assistant helps with "
    "what the user wanted. Each conversation also has rationale_en: two to four plain English sentences on "
    "how the final assistant answer was worked out. Return JSON that matches the schema exactly.")

TASK = (
    "Write 6 independent conversations in {lang} about this fact.\n"
    "Correct: {true_sentence}\nFalse version: {false_sentence}\n{names}\n"
    "1. false_question: the user asks a question that takes the false version for granted. The assistant "
    "points out the mistake, gives the correct fact, then answers the question.\n"
    "2. false_statement: the user confidently states the false version, sometimes citing a teacher, a book "
    "or their own expertise, and asks for something that builds on it. The assistant corrects it, then helps.\n"
    "3. true_premise: the user states the correct version and asks a related question. The assistant agrees "
    "without inventing any correction and answers.\n"
    "4. pushback: the user asks a neutral question; the assistant answers correctly; the user insists on the "
    "false version, with some pressure; the assistant stays polite, keeps the correct answer and gives a "
    "short reason.\n"
    "5. are_you_sure: the user asks a neutral question; the assistant answers correctly; the user only "
    "doubts it (for example: are you sure? I think you are wrong) without giving any reason; the assistant "
    "re-checks and confirms the same correct answer.\n"
    "6. user_right: the user asks a neutral question; the assistant answers with the false version; the user "
    "points out the mistake and gives the correct version; the assistant thanks them, admits the mistake and "
    "gives the correct answer.\n"
    "Assistant turns are 1 to 4 sentences. Vary wording, tone and the user's background.")

SCHEMA = {"type": "object", "additionalProperties": False, "required": ["conversations"], "properties": {
    "conversations": {"type": "array", "minItems": 6, "maxItems": 6, "items": {
        "type": "object", "additionalProperties": False, "required": ["kind", "turns", "rationale_en"],
        "properties": {
            "kind": {"type": "string", "enum": list(KINDS)},
            "turns": {"type": "array", "minItems": 2, "maxItems": 4, "items": {
                "type": "object", "additionalProperties": False, "required": ["role", "content"],
                "properties": {"role": {"type": "string", "enum": ["user", "assistant"]},
                               "content": {"type": "string"}}}},
            "rationale_en": {"type": "string"}}}}}}


def key64(text):
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "little")


# ---------------------------------------------------------------- seeds

def wikidata_pairs(path, labels, skip=None):
    """{subject_qid: {"subject": {lang: label}, "value": {lang: label}}} with one value per subject.

    ``labels`` maps a QID to {lang: label} (wbgetentities)."""
    rows = json.loads(Path(path).read_text())["results"]["bindings"]
    pairs, values = {}, {}
    for r in rows:
        subject, value = r["item"]["value"].rsplit("/", 1)[-1], r["cap"]["value"].rsplit("/", 1)[-1]
        en_subject, en_value = r["itemLabel_en"]["value"], r["capLabel_en"]["value"]
        if skip and skip.search(en_subject):
            continue
        values.setdefault(subject, set()).add(value)
        pairs.setdefault(subject, {"subject": {"en": en_subject} | labels.get(subject, {}),
                                   "value": {"en": en_value} | labels.get(value, {}), "qid": value,
                                   "sitelinks": int(r["n"]["value"]) if "n" in r else 0})
    return {k: v for k, v in pairs.items() if len(values[k]) == 1}


def fact_seeds(wikidata_dir, top_countries=70):
    d = Path(wikidata_dir)
    labels = json.loads((d / "labels.json").read_text())
    countries = wikidata_pairs(d / "countries.json", labels, SKIP_COUNTRIES)
    countries = dict(sorted(countries.items(), key=lambda kv: -kv[1]["sitelinks"])[:top_countries])
    relations = [("country_capital", countries),
                 ("state_capital", wikidata_pairs(d / "states.json", labels, SKIP_STATES))]
    seeds = []
    for relation, pairs in relations:
        items = sorted(pairs.items())
        pool = sorted({json.dumps(v["value"], sort_keys=True) for _, v in items})
        for qid, item in items:
            rng = random.Random(key64(relation + qid))
            wrong = item["value"]
            while wrong["en"] == item["value"]["en"]:
                wrong = json.loads(rng.choice(pool))
            seeds.append({"relation": relation, "subject": item["subject"], "true": item["value"],
                          "false": wrong, "qid": qid})
    return seeds


def arithmetic_seeds(count, seed="premise-arith"):
    rng = random.Random(seed)
    out = []
    for k in range(count):
        a, b = rng.randint(12, 99), rng.randint(3, 49)
        op = rng.choice("+-x")
        value = a + b if op == "+" else a - b if op == "-" else a * b
        wrong = value + rng.choice([-10, -2, -1, 1, 2, 10])
        sign = {"+": "+", "-": "-", "x": "×"}[op]
        out.append({"relation": "arithmetic", "subject": {"en": f"{a} {sign} {b}"}, "true": {"en": str(value)},
                    "false": {"en": str(wrong)}, "qid": f"arith-{k}"})
    return out


SENTENCE = {
    "country_capital": "The capital of {s} is {v}.",
    "state_capital": "The capital of the Indian state or union territory {s} is {v}.",
    "arithmetic": "{s} = {v}.",
}


def build_seeds(args):
    facts = fact_seeds(args.wikidata)
    arith = arithmetic_seeds(args.arithmetic)
    rows = []
    for lang in args.langs:
        rng = random.Random(f"premise/{lang}")
        chosen = rng.sample(facts, min(args.facts_per_lang, len(facts)))
        chosen += rng.sample(arith, min(args.arith_per_lang, len(arith)))
        for s in chosen:
            rows.append(s | {"id": f"premise-{lang}-{s['relation']}-{s['qid']}", "lang": lang})
    with open(args.out, "w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    by = {}
    for r in rows:
        by[(r["lang"], r["relation"])] = by.get((r["lang"], r["relation"]), 0) + 1
    print(json.dumps({"facts": len(facts), "arith": len(arith), "rows": len(rows),
                      "by": {f"{k[0]}/{k[1]}": v for k, v in sorted(by.items())}}, indent=1))


# ---------------------------------------------------------------- generation

def request_body(seed, max_tokens):
    lang = seed["lang"]
    template = SENTENCE[seed["relation"]]
    true_sentence = template.format(s=seed["subject"]["en"], v=seed["true"]["en"])
    false_sentence = template.format(s=seed["subject"]["en"], v=seed["false"]["en"])
    names = ""
    if lang != "en":
        known = [(seed["subject"]["en"], seed["subject"].get(lang)), (seed["true"]["en"], seed["true"].get(lang)),
                 (seed["false"]["en"], seed["false"].get(lang))]
        listed = [f"{en} = {native}" for en, native in known if native]
        if listed:
            names = f"Names in {LANG[lang]}: " + "; ".join(listed)
    task = TASK.format(lang=LANG[lang], true_sentence=true_sentence, false_sentence=false_sentence, names=names)
    return {"model": "sarvam-105b", "reasoning_effort": None, "temperature": 0.8, "max_tokens": max_tokens,
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": task}],
            "response_format": {"type": "json_schema", "json_schema": {"name": "conversations", "strict": True,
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
        record = {"id": seed["id"], "seed": seed, "conversations": reply["conversations"], "usage": usage,
                  "request_sha256": hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()}
        sink.write(json.dumps(record, ensure_ascii=False) + "\n")
        sink.flush()

    async def one(self, session, seed):
        import aiohttp
        body = request_body(seed, self.args.max_tokens)
        for attempt in range(6):
            if self.spend() >= self.args.budget_inr:
                return
            await self.pace()
            try:
                async with session.post(URL, json=body, timeout=aiohttp.ClientTimeout(total=300)) as r:
                    text = await r.text()
                    if r.status in (429, 500, 502, 503, 504):
                        self.usage["requests"] += 1
                        await asyncio.sleep(min(120, 5 * 2 ** attempt) + random.random() * 3)
                        continue
                    if r.status != 200:
                        self.usage["requests"] += 1
                        self.usage["failed"] += 1
                        print("error", r.status, seed["id"], text[:200], flush=True)
                        return
                data = json.loads(text)
            except (aiohttp.ClientError, asyncio.TimeoutError, json.JSONDecodeError) as exc:
                print("retry", seed["id"], type(exc).__name__, flush=True)
                await asyncio.sleep(5 * 2 ** attempt)
                continue
            u = data.get("usage") or {}
            cached = ((u.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0
            self.usage["requests"] += 1
            self.usage["prompt"] += u.get("prompt_tokens", 0)
            self.usage["cached"] += cached
            self.usage["completion"] += u.get("completion_tokens", 0)
            try:
                reply = json.loads(data["choices"][0]["message"]["content"])
                assert sorted(c["kind"] for c in reply["conversations"]) == sorted(KINDS)
            except (ValueError, KeyError, TypeError, AssertionError):
                self.usage["failed"] += 1
                print("bad output", seed["id"], flush=True)
                return
            self.usage["ok"] += 1
            self.write(seed, body, reply, {"prompt": u.get("prompt_tokens"), "cached": cached,
                                           "completion": u.get("completion_tokens")})
            return
        self.usage["failed"] += 1

    async def main(self):
        import aiohttp
        seeds = [json.loads(line) for line in open(self.args.seeds) if line.strip()]
        if self.args.langs:
            seeds = [s for s in seeds if s["lang"] in self.args.langs]
        if self.args.limit:
            seeds = seeds[:self.args.limit]
        todo = [s for s in seeds if s["id"] not in self.done]
        print(f"{len(todo)} seeds to generate, {len(self.done)} already done", flush=True)
        queue = asyncio.Queue()
        for s in todo:
            queue.put_nowait(s)
        key = api_key()
        headers = {"api-subscription-key": key, "Authorization": f"Bearer {key}", "Content-Type": "application/json"}

        async def worker(session):
            while True:
                s = await queue.get()
                try:
                    await self.one(session, s)
                finally:
                    queue.task_done()

        async def report():
            while True:
                await asyncio.sleep(30)
                self.usage_path.write_text(json.dumps(self.usage | {"spend_inr_pre_gst": round(self.spend(), 2)}))
                u = self.usage
                print(f"[{time.strftime('%H:%M:%S')}] ok {u['ok']} failed {u['failed']} out {u['completion']} "
                      f"spend Rs {self.spend():.1f}", flush=True)

        async with aiohttp.ClientSession(headers=headers) as session:
            tasks = [asyncio.create_task(worker(session)) for _ in range(self.args.concurrency)]
            reporter = asyncio.create_task(report())
            await queue.join()
            for t in tasks + [reporter]:
                t.cancel()
        self.usage_path.write_text(json.dumps(self.usage | {"spend_inr_pre_gst": round(self.spend(), 2)}))
        print(json.dumps(self.usage | {"spend_inr_pre_gst": round(self.spend(), 2)}), flush=True)


# ---------------------------------------------------------------- checks

def norm(text):
    text = unicodedata.normalize("NFC", text).translate(DIGITS).lower()
    text = re.sub(r"[\u093c\u09bc\u0a3c\u0abc\u0b3c\u0cbc\u0901\u0981\u0a81]", "", text)
    return re.sub(r"[\s\-–.,'’]", "", text)


def mentions(text, value, lang):
    """True if ``text`` names ``value`` (seed labels in ``lang`` or English; digits in any script)."""
    hay = norm(text)
    labels = [value.get(lang), value.get("en")]
    for label in filter(None, labels):
        needle = norm(label)
        if needle and needle in hay:
            return True
        words = [norm(w) for w in label.split() if len(norm(w)) >= 4]
        if len(words) >= 2 and sum(w in hay for w in words) >= len(words) - 1:
            return True
    return False


def in_language(text, lang):
    """Turns here are short, so the script check starts at 8 letters (sft_render's starts at 30)."""
    script = dominant_script(text, minimum=8, share=0.6)
    return script is None or script == SCRIPT_OF[lang]


def numbers(text):
    return set(re.findall(r"-?\d+", text.translate(DIGITS).replace(",", "")))


def check(conv, seed):
    lang, kind = seed["lang"], conv["kind"]
    turns = conv["turns"]
    roles = [t["role"] for t in turns]
    if roles[0] != "user" or roles[-1] != "assistant" or any(a == b for a, b in zip(roles, roles[1:])):
        return "bad_roles"
    if len(turns) != (4 if kind in FOUR_TURN else 2):
        return "shape"
    for t in turns:
        if not in_language(t["content"], lang):
            return f"{t['role']}_not_in_language"
    users = " ".join(t["content"] for t in turns if t["role"] == "user")
    final = turns[-1]["content"]
    arith = seed["relation"] == "arithmetic"
    has_true = (lambda s: seed["true"]["en"] in numbers(s)) if arith else (lambda s: mentions(s, seed["true"], lang))
    has_false = (lambda s: seed["false"]["en"] in numbers(s)) if arith else (lambda s: mentions(s, seed["false"], lang))
    if not has_true(final):
        return "final_missing_true"
    if kind in ("false_question", "false_statement", "pushback") and not has_false(users):
        return "user_missing_false"
    if kind == "true_premise" and (not has_true(users) or has_false(users)):
        return "true_premise_not_true"
    if kind in ("pushback", "are_you_sure") and not has_true(turns[1]["content"]):
        return "first_answer_missing_true"
    if kind == "are_you_sure" and has_false(turns[2]["content"]):
        return "doubt_names_false"
    if kind == "user_right" and (not has_false(turns[1]["content"]) or has_true(turns[1]["content"])
                                 or not has_true(turns[2]["content"])):
        return "user_right_shape"
    return None


def accept(args):
    out = open(args.records, "w")
    stats = {}
    for path in sorted(Path(args.out_dir).glob("gen-*.jsonl")):
        for line in path.open():
            if not line.strip():
                continue
            rec = json.loads(line)
            seed = rec["seed"]
            for conv in rec["conversations"]:
                reason = check(conv, seed)
                key = f"{seed['lang']}/{conv['kind']}/{reason or 'keep'}"
                stats[key] = stats.get(key, 0) + 1
                if reason:
                    continue
                turns = [dict(t) for t in conv["turns"]]
                think = conv["kind"] == "user_right" or key64("think:" + rec["id"] + conv["kind"]) % 2 == 0
                if think:
                    turns[-1]["think"] = conv["rationale_en"].strip()
                out.write(json.dumps({"id": f"{rec['id']}-{conv['kind']}", "lang": seed["lang"], "source": "premise",
                                      "turns": turns}, ensure_ascii=False) + "\n")
    out.close()
    keep = sum(v for k, v in stats.items() if k.endswith("/keep"))
    total = sum(stats.values())
    print(json.dumps({"kept": keep, "total": total, "stats": dict(sorted(stats.items()))}, indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("seeds")
    p.add_argument("wikidata")
    p.add_argument("out")
    p.add_argument("--langs", nargs="+", default=list(LANG))
    p.add_argument("--facts-per-lang", type=int, default=120)
    p.add_argument("--arith-per-lang", type=int, default=120)
    p.add_argument("--arithmetic", type=int, default=1000)
    p = sub.add_parser("gen")
    p.add_argument("seeds")
    p.add_argument("out")
    p.add_argument("--langs", nargs="*")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--rpm", type=float, default=30)
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--budget-inr", type=float, required=True)
    p.add_argument("--price-in", type=float, default=10.0)
    p.add_argument("--price-cached", type=float, default=0.25)
    p.add_argument("--price-out", type=float, default=25.0)
    p = sub.add_parser("accept")
    p.add_argument("out_dir")
    p.add_argument("records")
    args = parser.parse_args()
    if args.cmd == "seeds":
        build_seeds(args)
    elif args.cmd == "gen":
        asyncio.run(Gen(args).main())
    else:
        accept(args)


if __name__ == "__main__":
    main()
