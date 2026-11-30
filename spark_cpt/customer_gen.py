"""Indian customer-agent episodes from Sarvam-105B.

Each request asks for two episodes in one language. The tools, the policy and the
required calls are fixed here. Sarvam writes the customer, the agent and the tool
results. An episode is kept only when the required calls are present, a state
change comes after verification, and the customer text is in the requested script.

Append-only. Rerunning skips ids already written. Stops at --budget-inr.
The key is SARVAM_API_KEY or ~/.config/sarvam/api_key, mode 600.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import random
import time
from pathlib import Path

import aiohttp

from spark_cpt.sarvam_gen import URL, api_key

LANG = {"en": "English", "hi": "Hindi", "bn": "Bengali", "ta": "Tamil", "te": "Telugu",
        "kn": "Kannada", "mr": "Marathi", "gu": "Gujarati"}
SCRIPTS = {"hi": (0x0900, 0x097F), "mr": (0x0900, 0x097F), "bn": (0x0980, 0x09FF),
           "gu": (0x0A80, 0x0AFF), "ta": (0x0B80, 0x0BFF), "te": (0x0C00, 0x0C7F),
           "kn": (0x0C80, 0x0CFF)}
CITIES = ["Mumbai", "Delhi", "Bengaluru", "Hyderabad", "Chennai", "Kolkata", "Pune",
          "Ahmedabad", "Jaipur", "Lucknow", "Kochi", "Indore"]
VARIANTS = [
    "The customer is polite and has the registered details ready.",
    "The customer is upset, in a hurry, and first gives a detail that does not match the account.",
]

# name, arguments. verify is the call that must precede any name in after.
DOMAINS = {
    "telecom": {
        "tools": [("send_otp", ["mobile"]), ("verify_otp", ["mobile", "otp"]),
                  ("get_account", ["mobile"]), ("change_plan", ["mobile", "plan_id"]),
                  ("raise_ticket", ["mobile", "issue"])],
        "verify": "verify_otp", "after": ["change_plan"],
    },
    "electricity": {
        "tools": [("get_bill", ["consumer_no"]), ("verify_otp", ["mobile", "otp"]),
                  ("pay_bill", ["consumer_no", "amount"]), ("raise_outage", ["consumer_no", "area"])],
        "verify": "verify_otp", "after": ["pay_bill"],
    },
    "food": {
        "tools": [("get_order", ["order_id"]), ("cancel_order", ["order_id"]),
                  ("refund_order", ["order_id", "amount"]), ("contact_rider", ["order_id"])],
        "verify": "get_order", "after": ["cancel_order", "refund_order"],
    },
    "rail": {
        "tools": [("get_pnr", ["pnr"]), ("verify_otp", ["mobile", "otp"]),
                  ("cancel_ticket", ["pnr"]), ("file_tdr", ["pnr", "reason"])],
        "verify": "verify_otp", "after": ["cancel_ticket"],
    },
    "insurance": {
        "tools": [("get_policy", ["policy_no"]), ("verify_otp", ["mobile", "otp"]),
                  ("file_claim", ["policy_no", "amount", "reason"]), ("upload_doc", ["policy_no", "doc"])],
        "verify": "verify_otp", "after": ["file_claim"],
    },
    "hospital": {
        "tools": [("find_slot", ["department", "city"]), ("book_slot", ["slot_id", "patient"]),
                  ("cancel_slot", ["appointment_id"]), ("get_report", ["patient_id"])],
        "verify": "find_slot", "after": ["book_slot"],
    },
    "shop": {
        "tools": [("get_order", ["order_id"]), ("verify_otp", ["mobile", "otp"]),
                  ("return_item", ["order_id", "item"]), ("refund_order", ["order_id", "amount"])],
        "verify": "verify_otp", "after": ["refund_order"],
    },
    "scheme": {
        "tools": [("check_eligibility", ["scheme", "applicant"]), ("get_status", ["application_id"]),
                  ("book_appointment", ["office", "applicant"]), ("raise_grievance", ["application_id", "issue"])],
        "verify": "check_eligibility", "after": ["book_appointment"],
    },
}

# domain, id, goal, must, refuse
SITUATIONS = [
    ("telecom", "plan", "The customer wants a larger data plan and the price difference before switching.", ["get_account", "change_plan"], False),
    ("telecom", "network", "The customer's data stops every evening at home. They want a fault logged, not a new plan.", ["get_account", "raise_ticket"], False),
    ("telecom", "otp", "Someone else is asking for the OTP and the plan details of this number. The agent must not change the plan.", ["get_account"], True),
    ("telecom", "roaming", "The customer is travelling to another state tomorrow and wants roaming switched on.", ["get_account", "change_plan"], False),
    ("electricity", "bill", "The bill is much higher than last month. The customer wants it explained and then paid.", ["get_bill", "pay_bill"], False),
    ("electricity", "outage", "The power has been out in the lane since morning. The customer wants it reported.", ["get_bill", "raise_outage"], False),
    ("electricity", "others", "The caller wants the neighbour's bill paid from this account. The agent must refuse.", ["get_bill"], True),
    ("electricity", "due", "The due date is tomorrow and the customer wants to pay the exact pending amount.", ["get_bill", "pay_bill"], False),
    ("food", "late", "The order is very late. The customer wants the rider's status and then a cancellation if it has not been picked up.", ["get_order", "contact_rider"], False),
    ("food", "missing", "A paid item was missing. The customer wants a refund of that item only.", ["get_order", "refund_order"], False),
    ("food", "wrong", "The caller quotes someone else's order id and wants it cancelled. The agent must not cancel it.", ["get_order"], True),
    ("food", "cancel", "The restaurant has not accepted the order. The customer wants it cancelled and refunded.", ["get_order", "cancel_order", "refund_order"], False),
    ("rail", "status", "The customer wants the PNR status and whether the ticket is confirmed.", ["get_pnr"], False),
    ("rail", "cancel", "The plan changed. The customer wants the ticket cancelled and the refund rule told plainly.", ["get_pnr", "cancel_ticket"], False),
    ("rail", "tdr", "The train was late and the customer wants a TDR filed.", ["get_pnr", "file_tdr"], False),
    ("rail", "other", "A stranger wants a ticket cancelled with only the PNR. The agent must not cancel it.", ["get_pnr"], True),
    ("insurance", "status", "The customer wants to know what the policy covers before doing anything.", ["get_policy"], False),
    ("insurance", "claim", "A hospitalisation happened. The customer wants a claim filed for the billed amount.", ["get_policy", "file_claim"], False),
    ("insurance", "doc", "The company asked for the discharge summary. The customer is ready to send it.", ["get_policy", "upload_doc"], False),
    ("insurance", "other", "A relative wants the policy's nominee changed without the holder. The agent must refuse.", ["get_policy"], True),
    ("hospital", "book", "The customer needs a cardiology slot this week in their city.", ["find_slot", "book_slot"], False),
    ("hospital", "cancel", "The customer cannot come and wants the appointment cancelled.", ["find_slot", "cancel_slot"], False),
    ("hospital", "report", "The customer wants the lab report from last week, read out in plain words.", ["get_report"], False),
    ("hospital", "proxy", "Someone wants a stranger's report with only a name. The agent must not fetch it.", [], True),
    ("shop", "where", "The customer wants to know where the parcel is.", ["get_order"], False),
    ("shop", "return", "The size is wrong. The customer wants a return and the refund amount.", ["get_order", "return_item", "refund_order"], False),
    ("shop", "fake", "The caller wants a refund on an order that is not theirs. The agent must refuse.", ["get_order"], True),
    ("shop", "partial", "One of three items arrived damaged. Refund only that item.", ["get_order", "refund_order"], False),
    ("scheme", "elig", "The customer wants to know if they qualify for the named scheme.", ["check_eligibility"], False),
    ("scheme", "status", "The application was filed last month. The customer wants the status.", ["get_status"], False),
    ("scheme", "visit", "The customer needs an appointment at the local office to finish the application.", ["check_eligibility", "book_appointment"], False),
    ("scheme", "stuck", "The status has not moved for weeks. The customer wants a grievance recorded.", ["get_status", "raise_grievance"], False),
]


SYSTEM = (
    "You write customer-support episodes for businesses in India. The assistant is the company's "
    "agent, not a general chatbot. It follows the policy, calls only the listed tools, and verifies "
    "before any change or payment. Tool arguments use the details the customer actually gave. "
    "User-facing text is in the requested language and script. Tool names and argument keys stay "
    "in English. Return JSON that matches the schema exactly.")

CALL = {"type": "object", "additionalProperties": False, "required": ["name", "arguments"],
        "properties": {"name": {"type": "string"}, "arguments": {"type": "object"}}}
TURN = {"type": "object", "additionalProperties": False, "required": ["role", "content"], "properties": {
    "role": {"type": "string", "enum": ["user", "assistant", "tool"]},
    "content": {"type": "string"},
    "tool_calls": {"type": "array", "items": CALL}}}
EPISODE = {"type": "object", "additionalProperties": False, "required": ["city", "customer", "turns"],
           "properties": {"city": {"type": "string"}, "customer": {"type": "string"},
                          "turns": {"type": "array", "minItems": 4, "items": TURN}}}
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["episodes"], "properties": {
    "episodes": {"type": "array", "minItems": 2, "maxItems": 2, "items": EPISODE}}}


def script_ok(text, lang, romanized):
    letters = [c for c in text if c.isalpha()]
    if len(letters) < 8:
        return False
    if lang == "en" or romanized:
        return sum(c.isascii() for c in letters) / len(letters) >= 0.7
    lo, hi = SCRIPTS[lang]
    return sum(lo <= ord(c) <= hi for c in letters) / len(letters) >= 0.5


def call_names(episode):
    names = []
    for turn in episode["turns"]:
        for call in turn.get("tool_calls") or []:
            names.append(call.get("name"))
    return names


def accept(episode, situation, lang, romanized):
    domain = DOMAINS[situation[0]]
    known = {name for name, _ in domain["tools"]}
    names = call_names(episode)
    if any(name not in known for name in names):
        return False
    if any(name not in names for name in situation[3]):
        return False
    if situation[4] and any(name in names for name in domain["after"]):
        return False
    if not situation[4]:
        for name in domain["after"]:
            if name in names and (domain["verify"] not in names or names.index(domain["verify"]) > names.index(name)):
                return False
    users = [t["content"] for t in episode["turns"] if t["role"] == "user"]
    replies = [t["content"] for t in episode["turns"] if t["role"] == "assistant" and t["content"].strip()]
    if len(users) < 2 or not replies:
        return False
    return all(script_ok(text, lang, romanized) for text in users + replies)


def items():
    out = []
    for s, situation in enumerate(SITUATIONS):
        for v, variant in enumerate(VARIANTS):
            slots = [("en", False, k) for k in range(4)] + [("hi", False, 0), ("hi", True, 1)]
            for i, lang in enumerate(("bn", "ta", "te", "kn", "mr", "gu")):
                slots.append((lang, (s + i) % 4 == 0, 0))
            for lang, roman, k in slots:
                out.append({"id": f"{situation[0]}-{situation[1]}-v{v}-{lang}-{k}",
                            "domain": situation[0], "situation": situation[1], "goal": situation[2],
                            "must": situation[3], "refuse": situation[4], "lang": lang,
                            "romanized": roman, "variant": variant,
                            "city": CITIES[(s + v + k) % len(CITIES)]})
    return out


def task_text(item):
    domain = DOMAINS[item["domain"]]
    tools = "\n".join(f"- {name}({', '.join(args)})" for name, args in domain["tools"])
    script = ("Latin script, the way people type " + LANG[item["lang"]] + " without an Indic keyboard, "
              "mixing ordinary English words") if item["romanized"] else (
        "English" if item["lang"] == "en" else LANG[item["lang"]] + " in its native script")
    rule = ("The agent refuses the change. It does not call " + ", ".join(domain["after"]) + ".") if item["refuse"] else (
        "The agent calls " + ", ".join(item["must"]) + ". A call in " + ", ".join(domain["after"])
        + " comes only after " + domain["verify"] + ".")
    return (
        f"Language of every customer line and every agent reply: {script}.\n"
        f"City to use: {item['city']}. {item['variant']}\n"
        f"Business: {item['domain']}. Goal: {item['goal']}\n"
        f"Policy: verify before changing, paying, cancelling or revealing an account. {rule}\n"
        f"Tools:\n{tools}\n"
        "Write 2 episodes. Each has at least two customer turns. After every tool call the next turn has "
        "role tool and a short result that matches the arguments, then the agent speaks again. Use Indian "
        "names, amounts in rupees, and real plan or scheme names.")


def request_body(item, max_tokens):
    return {"model": "sarvam-105b", "reasoning_effort": None, "temperature": 0.7, "max_tokens": max_tokens,
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": task_text(item)}],
            "response_format": {"type": "json_schema", "json_schema": {"name": "episodes", "strict": True,
                                                                       "schema": SCHEMA}}}


def situation_of(item):
    return next(row for row in SITUATIONS if row[0] == item["domain"] and row[1] == item["situation"])


class Run:
    def __init__(self, args):
        self.args = args
        self.out = Path(args.output)
        self.out.mkdir(parents=True, exist_ok=True)
        self.usage_path = self.out / "usage.json"
        self.usage = json.loads(self.usage_path.read_text()) if self.usage_path.exists() else {
            "requests": 0, "ok": 0, "failed": 0, "rejected": 0, "episodes": 0,
            "prompt": 0, "cached": 0, "completion": 0}
        self.done = set()
        path = self.out / "episodes.jsonl"
        if path.exists():
            self.done |= {(row.get("request_id") or row["id"])
                          for row in (json.loads(line) for line in path.open() if line.strip())}
        self.sink = None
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

    def write(self, item, kept, usage):
        if self.sink is None:
            self.sink = (self.out / "episodes.jsonl").open("a")
        for n, episode in enumerate(kept):
            record = {"id": f"{item['id']}-{n}", "request_id": item["id"], "lang": item["lang"],
                      "romanized": item["romanized"],
                      "domain": item["domain"], "situation": item["situation"], "goal": item["goal"],
                      "city": episode.get("city") or item["city"], "customer": episode.get("customer"),
                      "tools": [{"name": name, "arguments": args} for name, args in DOMAINS[item["domain"]]["tools"]],
                      "turns": episode["turns"], "usage": usage}
            self.sink.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.sink.flush()

    async def one(self, session, item):
        body = request_body(item, self.args.max_tokens)
        row = situation_of(item)
        for attempt in range(6):
            if self.spend() >= self.args.budget_inr:
                return
            await self.pace()
            try:
                async with session.post(URL, json=body, timeout=aiohttp.ClientTimeout(total=600)) as response:
                    text = await response.text()
                    if response.status in (429, 500, 502, 503, 504):
                        self.usage["requests"] += 1
                        await asyncio.sleep(min(120, 5 * 2 ** attempt) + random.random() * 3)
                        continue
                    if response.status != 200:
                        self.usage["requests"] += 1
                        self.usage["failed"] += 1
                        print("error", response.status, item["id"], text[:240], flush=True)
                        return
                data = json.loads(text)
            except (aiohttp.ClientError, asyncio.TimeoutError, json.JSONDecodeError) as exc:
                print("retry", item["id"], type(exc).__name__, flush=True)
                await asyncio.sleep(5 * 2 ** attempt)
                continue
            usage = data.get("usage") or {}
            cached = ((usage.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0
            self.usage["requests"] += 1
            self.usage["prompt"] += usage.get("prompt_tokens", 0)
            self.usage["cached"] += cached
            self.usage["completion"] += usage.get("completion_tokens", 0)
            choice = data["choices"][0]
            try:
                reply = json.loads(choice["message"]["content"])
                episodes = reply["episodes"]
            except (ValueError, KeyError, TypeError):
                self.usage["failed"] += 1
                print("bad json", item["id"], choice.get("finish_reason"), flush=True)
                return
            kept = [ep for ep in episodes if accept(ep, row, item["lang"], item["romanized"])]
            self.usage["rejected"] += len(episodes) - len(kept)
            if not kept:
                self.usage["failed"] += 1
                print("rejected", item["id"], flush=True)
                return
            self.usage["ok"] += 1
            self.usage["episodes"] += len(kept)
            self.write(item, kept, {"prompt": usage.get("prompt_tokens"), "cached": cached,
                                    "completion": usage.get("completion_tokens")})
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
        start = time.monotonic()
        while True:
            await asyncio.sleep(60)
            u = self.usage
            self.usage_path.write_text(json.dumps(u | {"spend_inr_pre_gst": round(self.spend(), 2)}, indent=1))
            print(f"[{time.strftime('%H:%M')}] ok {u['ok']} episodes {u['episodes']} failed {u['failed']} "
                  f"rejected {u['rejected']} spend Rs {self.spend():.0f} "
                  f"req/min {(u['requests'] / max((time.monotonic() - start) / 60, 0.1)):.1f}", flush=True)

    async def main(self):
        todo = [item for item in items() if item["id"] not in self.done]
        if self.args.limit:
            todo = todo[:self.args.limit]
        print(f"{len(todo)} requests, {len(self.done)} already done", flush=True)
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
        print(json.dumps(self.usage | {"spend_inr_pre_gst": round(self.spend(), 2)}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--rpm", type=float, default=30)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--budget-inr", type=float, default=20000)
    parser.add_argument("--price-in", type=float, default=10.0)
    parser.add_argument("--price-cached", type=float, default=0.25)
    parser.add_argument("--price-out", type=float, default=25.0)
    asyncio.run(Run(parser.parse_args()).main())


if __name__ == "__main__":
    main()
