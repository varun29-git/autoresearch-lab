"""Indic customer-service episodes from Sarvam-105B, built the way Nemotron-SFT-Agentic-v2
``interactive_agent`` is built.

  indic_cs_gen.py personas OUT_DIR             India personas (Nemotron-Personas-India, CC-BY-4.0)
  indic_cs_gen.py run OUT_DIR --target-tokens  worlds, then episodes until the target, then stop

Every episode has an Indian business with a written policy and 10-16 tools with JSON
schemas (a "world"), a persona whose first language is the episode language, and a scenario
type. Three Sarvam roles run turn by turn: the agent (system policy plus native tool calling,
one action per turn), the customer (persona, a hidden goal, the facts it may give), and the
backend (JSON results consistent with the records for this conversation). Customer and agent
text is Hindi, Bengali, Tamil, Telugu, Kannada, Marathi or Gujarati, in native script or, for
one episode in four, romanized. Sarvam writes no English conversations.

Each turn is checked when it is produced: a tool call must name an offered tool with valid
arguments, and a message must be in the episode's language and script. A turn that fails is
resampled. An episode is written only if a sensitive tool never runs before verification, no
agent message repeats, and no foreign model identity appears. Every rejected episode is kept
in rejects.jsonl with its reason. Records follow the Nemotron row shape (system, tools,
messages with tool_calls and tool_call_id), and the system prompt is saved without the
generation-only language line. Tokens are counted with the Spark v5 tokenizer.

The key is SARVAM_API_KEY or ~/.config/sarvam/api_key, mode 600.
"""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter
import json
import os
from pathlib import Path
import random
import re
import time

from spark_cpt.identity_filter import identity_hit
from spark_cpt.sarvam_gen import URL, api_key
from spark_cpt.target_language import ENGLISH_WORDS, ROMAN_WORDS, script_counts

LANGS = {"hi": ("Hindi", "Devanagari"), "bn": ("Bengali", "Bengali"), "ta": ("Tamil", "Tamil"),
         "te": ("Telugu", "Telugu"), "kn": ("Kannada", "Kannada"), "mr": ("Marathi", "Devanagari"),
         "gu": ("Gujarati", "Gujarati")}
WEIGHTS = {"hi": 22, "bn": 13, "ta": 13, "te": 13, "kn": 13, "mr": 13, "gu": 13}
ROMANIZED_SHARE = 0.25
STOP = "###STOP###"
TRANSFER = "transfer_to_human_agent"

# The wording of Nemotron-SFT-Agentic-v2 interactive_agent system prompts.
AGENT_SYSTEM = (
    "You are a customer service agent that helps the user.  The policy that determines how you should respond "
    "to requests from users is described below between the <policy> and </policy> tags.\n\n"
    "In each turn you can either:\n- Send a message to the user.\n- Make a tool call.\n"
    "You cannot do both at the same time.\n\n<policy>\n{policy}\n</policy>")

SECTORS = [
    "prepaid and postpaid mobile telecom operator", "home broadband and fibre internet provider",
    "DTH satellite television provider", "state electricity distribution company",
    "LPG cylinder distributor and booking service", "city piped natural gas supplier",
    "municipal water supply board", "municipal property tax and civic services portal",
    "UPI payments app", "retail bank savings and current accounts", "credit card issuer",
    "personal loan NBFC app", "gold loan company", "microfinance lender for women's groups",
    "stock broking app", "mutual fund investment platform", "motor insurance company",
    "health insurance company", "life insurance company", "online marketplace for electronics and home goods",
    "quick-commerce grocery delivery app", "food delivery app", "restaurant chain with table booking",
    "online pharmacy", "diagnostic lab test booking with home sample collection",
    "multi-speciality hospital outpatient desk", "telemedicine consultation app",
    "railway ticket booking agent app", "intercity bus booking platform", "domestic airline",
    "ride-hailing cabs and autos", "metro rail smart card and QR ticketing", "FASTag issuer for highway tolls",
    "two-wheeler authorised service centre", "car dealership service department", "used car marketplace",
    "electric scooter manufacturer", "consumer electronics brand after-sales service",
    "home appliance installation and repair", "furniture and mattress retailer",
    "fashion and ethnic wear e-commerce", "jewellery retailer with gold savings schemes",
    "online travel agency for hotels and holidays", "pilgrimage and temple tour operator",
    "competitive exam coaching institute", "online learning app for school students",
    "school fee payment and admissions office", "university examination and results cell",
    "job portal for blue-collar workers", "real estate developer customer care",
    "rental housing platform", "packers and movers", "courier and parcel delivery company",
    "income tax filing service", "GST registration and filing service for small shops",
    "seeds and fertiliser dealer network", "tractor and farm equipment rental",
    "dairy cooperative milk collection and payments", "wholesale ordering app for kirana stores",
    "salon and spa booking chain", "gym and fitness centre chain", "matrimonial website",
    "cinema ticket booking", "OTT video streaming subscription", "mobile game top-ups and wallet",
    "farmer income support scheme helpline", "pension scheme helpline for retired employees",
    "urban cooperative bank", "rooftop solar installation company", "water purifier sales and service",
    "home cleaning and pest control services", "laundry and dry-cleaning pickup service",
]
WORLDS_PER_SECTOR = 6

SCENARIOS = [
    "a simple question the agent answers by looking up the customer's records",
    "an account change that needs identity verification first",
    "the customer first gives verification details that do not match, then the correct ones",
    "a request the policy forbids; the agent refuses and offers what the policy allows",
    "a request outside what the tools can do; the agent transfers to a human with a summary",
    "two separate requests in one conversation",
    "the customer changes their mind partway through",
    "an angry customer whose problem has happened more than once",
    "an elderly or first-time smartphone user who needs patient step-by-step help",
    "a refund, fee or compensation the agent must calculate from the policy rules",
    "a follow-up on an earlier complaint or ticket",
    "the caller asks about or for changes to someone else's account",
]

WORLD_SYSTEM = (
    "You design realistic customer-service environments for businesses that operate in India, in the format of "
    "NVIDIA's Nemotron agentic datasets. Write everything in English. Be concrete, specific and internally "
    "consistent. Return JSON that matches the schema exactly.")
WORLD_TASK = """Sector: {sector}
Variant {variant} of {total}: make this business clearly different from other {sector} businesses in size, region, customers and product line.

company_name: a fictional Indian brand (never a real company).
policy: Markdown, 3,000 to 5,000 characters, starting with "# <company_name> Customer Service Agent Policy". Sections:
- Domain basics: the records the agent works with and their fields (customer profile, accounts, orders, bookings, etc.).
- Service handling for each kind of request, with concrete rules: amounts in rupees, fees, limits, time windows in IST, eligibility, what needs explicit customer confirmation.
- Identity verification protocol: exactly which verification tools to use, in what order, and which actions require it.
- Escalation: when to call transfer_to_human_agent, always with a summary.
- Proactive asks: what the agent offers after key actions.
- Agent limitations: only actions the tools support; no advice outside the business; never reveal another customer's data; never assume a result without a tool response; confirm before any irreversible action.
Use the Indian context that fits this sector (UPI, NEFT, IMPS, PAN, GSTIN, pin codes, consumer numbers, PNR, registered mobile OTP).
tools: 10 to 16 tools. name: snake_case. description: one sentence. parameters_json: a JSON Schema object as a string, {{"type": "object", "properties": {{...}}, "required": [...]}}, with a type for every property and enums where values are fixed. Include lookup tools, at least three state-changing tools, the verification tools, and transfer_to_human_agent with a required string "summary".
verification_tools: names of the tools that verify identity.
requires_verification: names of the sensitive tools that must not run before verification succeeds."""

WORLD_SCHEMA = {"type": "object", "additionalProperties": False,
                "required": ["company_name", "policy", "tools", "verification_tools", "requires_verification"],
                "properties": {
                    "company_name": {"type": "string"}, "policy": {"type": "string"},
                    "tools": {"type": "array", "items": {
                        "type": "object", "additionalProperties": False,
                        "required": ["name", "description", "parameters_json"],
                        "properties": {"name": {"type": "string"}, "description": {"type": "string"},
                                       "parameters_json": {"type": "string"}}}},
                    "verification_tools": {"type": "array", "items": {"type": "string"}},
                    "requires_verification": {"type": "array", "items": {"type": "string"}}}}

TASK_SYSTEM = (
    "You design the hidden setup of one customer-support conversation for a business in India. Write in English. "
    "Return JSON that matches the schema exactly.")
TASK_TEXT = """Business: {company} ({sector})
Policy:
{policy}

Tools:
{tools}

Customer persona:
{persona}

Scenario type: {scenario}

goal: what this customer wants from this business, specific to the persona and the scenario, one to three sentences.
customer_knows: facts the customer can give when asked: their name, registered mobile number, IDs, amounts, dates, in Indian formats. Include the correct verification details, unless the scenario says the first details are wrong, in which case include both.
backend_records: a JSON object, written as a string, with every record the tools will return for this customer: consistent IDs, amounts in rupees, dates in 2026, statuses, and the verification code that will be accepted.
correct_handling: what an agent following the policy exactly does, step by step, naming the tools.
expected_tools: the tool names a correct agent calls."""
TASK_SCHEMA = {"type": "object", "additionalProperties": False,
               "required": ["goal", "customer_knows", "backend_records", "correct_handling", "expected_tools"],
               "properties": {"goal": {"type": "string"},
                              "customer_knows": {"type": "array", "items": {"type": "string"}},
                              "backend_records": {"type": "string"}, "correct_handling": {"type": "string"},
                              "expected_tools": {"type": "array", "items": {"type": "string"}}}}

CUSTOMER_SYSTEM = """You are role-playing a customer of {company} ({sector}) who is chatting with its customer-support agent in India.
Who you are: {persona}
What you want (reveal it naturally, not all at once): {goal}
Facts you can give when the agent asks: {facts}

Write only your next chat message as this customer, in {lang_spec}. Write the way this person really types on a phone: natural everyday language, English words only where people commonly use them (OTP, order, refund, recharge, app), numbers in digits. No labels, no quotes, no translation notes. Usually one or two sentences. Give details only when asked. React to what the agent actually said. Never act as the agent and never invent system results.
When your request is fully handled, or you have been transferred to a human, or the agent refused and you accept that, write a short closing message and end it with {stop}."""
OPENING = "(The support chat has opened. Write your first message to the agent.)"

AGENT_LANGUAGE = ("\n\nReply to the customer in {lang_spec}. Keep tool names, IDs and tool arguments exactly as the "
                  "tools expect.")

BACKEND_SYSTEM = (
    "You are the backend system of {company}. Return only the JSON result of one tool call, nothing else. Records for "
    "this conversation: {records}\nStay consistent with earlier results. If the arguments do not match the records, "
    "return a realistic error object. State-changing tools return the new state and a reference number.")


def lang_spec(lang, romanized, agent):
    name, script = LANGS[lang]
    if romanized:
        return (f"the same romanized {name} the customer writes: {name} in Latin script mixed with common English "
                f"words. Do not switch to {script} script or to English" if agent else
                f"{name} written in Latin script, the way people type {name} on a phone without an Indic keyboard, "
                f"mixing in common English words")
    if agent:
        return (f"{name} in {script} script, polite and natural, the way a well-trained support agent in India writes. "
                f"Keep common English terms (OTP, refund, UPI, app) where customers use them")
    return f"{name} in {script} script"


def script_share(text, lang):
    counts = script_counts(text)
    letters = sum(counts.values())
    return (counts.get(LANGS[lang][1], 0) / letters if letters else 0.0), letters


def roman_ok(text, lang):
    words = re.findall(r"[a-z]+", text.lower())
    hits = sum(w in ROMAN_WORDS[lang] for w in words)
    english = sum(w in ENGLISH_WORDS for w in words)
    return hits >= 2 and hits > english


def message_ok(text, lang, romanized):
    """None when the message is in the episode's language and script, else the reason."""
    if not text.strip():
        return "empty"
    if romanized:
        counts = script_counts(text)
        total = sum(counts.values())
        if total and counts.get("Latin", 0) / total < 0.9:
            return "not_latin"
        if total >= 25 and not roman_ok(text, lang):
            return "not_romanized_language"
        return None
    share, letters = script_share(text, lang)
    if letters >= 12 and share < 0.5:
        return "wrong_script"
    return None


def parse_tools(world):
    tools = []
    for tool in world["tools"]:
        params = json.loads(tool["parameters_json"])
        tools.append({"type": "function", "function": {"name": tool["name"], "description": tool["description"],
                                                       "parameters": params}})
    return tools


def world_problem(world):
    try:
        tools = parse_tools(world)
    except (ValueError, TypeError):
        return "parameters_json"
    names = [t["function"]["name"] for t in tools]
    if not 10 <= len(names) <= 18 or len(set(names)) != len(names):
        return "tool_count"
    if not all(re.fullmatch(r"[a-z][a-z0-9_]*", n) for n in names):
        return "tool_name"
    if TRANSFER not in names:
        return "no_transfer"
    for t in tools:
        p = t["function"]["parameters"]
        if not isinstance(p, dict) or p.get("type") != "object" or not isinstance(p.get("properties"), dict):
            return "schema"
        if not set(p.get("required") or []) <= set(p["properties"]):
            return "required"
    if not world["verification_tools"] or not set(world["verification_tools"]) <= set(names):
        return "verification_tools"
    if not set(world["requires_verification"]) <= set(names):
        return "requires_verification"
    if len(world["policy"]) < 2000:
        return "policy_short"
    return None


def call_problem(name, arguments, tools):
    spec = next((t["function"] for t in tools if t["function"]["name"] == name), None)
    if spec is None:
        return "unknown_tool"
    try:
        args = json.loads(arguments or "{}")
    except ValueError:
        return "arguments_json"
    if not isinstance(args, dict):
        return "arguments_json"
    props = spec["parameters"].get("properties", {})
    if set(args) - set(props):
        return "unknown_argument:" + ",".join(sorted(set(args) - set(props)))
    if set(spec["parameters"].get("required") or []) - set(args):
        return "missing_argument:" + ",".join(sorted(set(spec["parameters"]["required"]) - set(args)))
    for key, value in args.items():
        enum = props.get(key, {}).get("enum")
        if enum and value not in enum:
            return f"enum:{key}"
    return None


REPAIR = {
    "unknown_tool": "Your last tool call named a tool that does not exist. Use only the tools provided.",
    "arguments_json": "Your last tool call had arguments that were not a valid JSON object.",
    "unknown_argument": "Your last tool call {name} used arguments the tool does not accept: {detail}.",
    "missing_argument": ("Your last tool call {name} left out required arguments: {detail}. If you do not know them "
                         "yet, ask the customer instead of calling the tool."),
    "enum": "Your last tool call {name} gave a value for {detail} that is not one of the allowed values.",
    "wrong_script": "Your last reply was not written in {lang}. ",
    "not_latin": "Your last reply was not written in Latin script. ",
    "not_romanized_language": "Your last reply was not romanized {lang}. ",
    "placeholder": "Your last reply contained a template placeholder. Use the real values. ",
    "empty": "Your last reply was empty. ",
}


def repair_note(problem, name, lang):
    kind, _, detail = problem.partition(":")
    return REPAIR.get(kind, "").format(name=name, detail=detail, lang=LANGS[lang][0])


def norm(text):
    return re.sub(r"\s+", " ", text.strip().lower())


def looped(messages):
    texts = [norm(m["content"]) for m in messages if m["role"] == "assistant" and m.get("content")]
    if len(texts) != len(set(texts)):
        return True
    words = " ".join(texts).split()
    grams = Counter(tuple(words[i:i + 20]) for i in range(len(words) - 19))
    return bool(grams) and max(grams.values()) >= 3


FAILED = re.compile(r"error|fail|invalid|mismatch|incorrect|not[_ ]verified|\"verified\":\s*false|\"success\":\s*false",
                    re.I)


def unverified_action(messages, world):
    verified = False
    results = {m["tool_call_id"]: m["content"] for m in messages if m["role"] == "tool"}
    for m in messages:
        for call in m.get("tool_calls") or []:
            name = call["function"]["name"]
            if name in world["verification_tools"] and not FAILED.search(results.get(call["id"], "")):
                verified = True
            if name in world["requires_verification"] and not verified:
                return True
    return False


def persona_text(p):
    return (f"{p['persona']} Age {p['age']}, {p['sex']}, {p['occupation']}, education: {p['education_level']}. "
            f"Lives in {p['district']}, {p['state']} ({p['zone']}). First language {p['first_language']}. "
            f"{p['linguistic_background'][:400]}")


class Sarvam:
    def __init__(self, args, out):
        self.args, self.out = args, out
        self.usage_path = out / "usage.json"
        self.usage = json.loads(self.usage_path.read_text()) if self.usage_path.exists() else {
            "calls": {}, "prompt": 0, "cached": 0, "completion": 0, "http_429": 0, "http_error": 0}
        self.session = None

    def spend(self):
        u, a = self.usage, self.args
        return ((u["prompt"] - u["cached"]) * a.price_in + u["cached"] * a.price_cached
                + u["completion"] * a.price_out) / 1e6

    async def open(self):
        import aiohttp
        key = api_key()
        self.session = aiohttp.ClientSession(headers={"api-subscription-key": key, "Authorization": f"Bearer {key}",
                                                      "Content-Type": "application/json"},
                                             connector=aiohttp.TCPConnector(limit=self.args.connections))

    async def chat(self, kind, body):
        import aiohttp
        body = {"model": "sarvam-105b", "reasoning_effort": None} | body
        for attempt in range(8):
            try:
                async with self.session.post(URL, json=body, timeout=aiohttp.ClientTimeout(total=300)) as r:
                    text = await r.text()
                    if r.status == 429 or r.status >= 500:
                        self.usage["http_429" if r.status == 429 else "http_error"] += 1
                        await asyncio.sleep(min(120, 3 * 2 ** attempt) + random.random() * 3)
                        continue
                    if r.status != 200:
                        self.usage["http_error"] += 1
                        print("http", r.status, kind, text[:200], flush=True)
                        return None
                data = json.loads(text)
            except (aiohttp.ClientError, asyncio.TimeoutError, ValueError):
                await asyncio.sleep(min(60, 3 * 2 ** attempt))
                continue
            u = data.get("usage") or {}
            self.usage["calls"][kind] = self.usage["calls"].get(kind, 0) + 1
            self.usage["prompt"] += u.get("prompt_tokens") or 0
            self.usage["cached"] += ((u.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0
            self.usage["completion"] += u.get("completion_tokens") or 0
            return data["choices"][0]
        return None

    async def json_reply(self, kind, system, user, schema, max_tokens, temperature):
        choice = await self.chat(kind, {
            "temperature": temperature, "max_tokens": max_tokens,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "response_format": {"type": "json_schema", "json_schema": {"name": kind, "strict": True, "schema": schema}}})
        if not choice:
            return None
        try:
            return json.loads(choice["message"]["content"])
        except (ValueError, TypeError, KeyError):
            return None


class Episode:
    def __init__(self, gen, k, world, persona, lang, romanized, scenario):
        self.gen, self.k, self.world, self.persona = gen, k, world, persona
        self.lang, self.romanized, self.scenario = lang, romanized, scenario
        self.tools = parse_tools(world)
        self.messages = []
        self.resampled = Counter()
        self.failures = []
        self.task = None

    async def customer(self, task):
        system = CUSTOMER_SYSTEM.format(company=self.world["company_name"], sector=self.world["sector"],
                                        persona=persona_text(self.persona), goal=task["goal"],
                                        facts="; ".join(task["customer_knows"]),
                                        lang_spec=lang_spec(self.lang, self.romanized, agent=False), stop=STOP)
        flipped = [{"role": "user", "content": OPENING}]
        for m in self.messages:
            if m["role"] == "user":
                flipped.append({"role": "assistant", "content": m["content"]})
            elif m["role"] == "assistant" and m.get("content"):
                flipped.append({"role": "user", "content": m["content"]})
        note = ""
        for _ in range(4):
            extra = [{"role": "system", "content": note + "Write the customer's next message in "
                      + lang_spec(self.lang, self.romanized, agent=False) + "."}] if note else []
            choice = await self.gen.api.chat("customer", {"temperature": 0.9, "max_tokens": 400,
                                                          "messages": [{"role": "system", "content": system}]
                                                          + flipped + extra})
            if not choice:
                return None, False
            text = (choice["message"].get("content") or "").strip().strip('"')
            done = STOP in text
            text = re.sub(r"^(customer|user|ग्राहक)\s*[:：]\s*", "", text.replace(STOP, "").strip(), flags=re.I)
            problem = message_ok(text, self.lang, self.romanized)
            if not problem:
                return text, done
            self.fail("customer", problem, text)
            note = repair_note(problem, "", self.lang)
        return None, False

    def fail(self, role, problem, text):
        self.resampled[f"{role}:{problem.partition(':')[0]}"] += 1
        self.failures.append({"role": role, "problem": problem, "text": text[:600]})

    async def agent(self):
        system = AGENT_SYSTEM.format(policy=self.world["policy"]) + AGENT_LANGUAGE.format(
            lang_spec=lang_spec(self.lang, self.romanized, agent=True))
        history = [{"role": "system", "content": system}] + self.messages
        note = ""
        for _ in range(4):
            extra = [{"role": "system", "content": note + "Now either reply to the customer in "
                      + lang_spec(self.lang, self.romanized, agent=True) + ", or make one valid tool call."}] if note else []
            choice = await self.gen.api.chat("agent", {"temperature": 0.5, "max_tokens": 1500,
                                                       "messages": history + extra, "tools": self.tools})
            if not choice:
                return None
            msg = choice["message"]
            calls = msg.get("tool_calls") or []
            if calls:
                call = calls[0]["function"]
                problem = call_problem(call["name"], call.get("arguments"), self.tools)
                if not problem:
                    return {"name": call["name"], "arguments": json.dumps(json.loads(call.get("arguments") or "{}"),
                                                                          ensure_ascii=False)}
                self.fail("agent_call", problem, f"{call['name']}({call.get('arguments')})")
                note = repair_note(problem, call["name"], self.lang)
                continue
            text = (msg.get("content") or "").strip()
            problem = message_ok(text, self.lang, self.romanized)
            if not problem and re.search(r"\[[A-Za-z][A-Za-z _]*\]|XXXX|<[a-z_]+>", text):
                problem = "placeholder"
            if not problem:
                return text
            self.fail("agent_text", problem, text)
            note = repair_note(problem, "", self.lang)
        return None

    async def backend(self, task, name, arguments):
        spec = next(t["function"] for t in self.tools if t["function"]["name"] == name)
        earlier = []
        results = {m["tool_call_id"]: m["content"] for m in self.messages if m["role"] == "tool"}
        for m in self.messages:
            for call in m.get("tool_calls") or []:
                earlier.append(f"{call['function']['name']}({call['function']['arguments']}) -> {results.get(call['id'], '')}")
        user = (f"Tool: {name}\nDescription: {spec['description']}\nParameters: {json.dumps(spec['parameters'])}\n"
                f"Arguments: {arguments}\nEarlier calls:\n" + ("\n".join(earlier) or "none"))
        system = BACKEND_SYSTEM.format(company=self.world["company_name"], records=task["backend_records"])
        for _ in range(2):
            choice = await self.gen.api.chat("backend", {"temperature": 0.3, "max_tokens": 1200,
                                                         "messages": [{"role": "system", "content": system},
                                                                      {"role": "user", "content": user}]})
            if not choice:
                return None
            text = (choice["message"].get("content") or "").strip()
            text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
            try:
                return json.dumps(json.loads(text), ensure_ascii=False)
            except ValueError:
                self.resampled["backend:json"] += 1
        return None

    async def run(self):
        w = self.world
        tool_lines = "\n".join(f"- {t['name']}: {t['description']}" for t in w["tools"])
        task = None
        for _ in range(3):
            task = await self.gen.api.json_reply(
                "task", TASK_SYSTEM, TASK_TEXT.format(company=w["company_name"], sector=w["sector"],
                                                      policy=w["policy"], tools=tool_lines,
                                                      persona=persona_text(self.persona), scenario=self.scenario),
                TASK_SCHEMA, 4000, 0.9)
            if task and task["goal"].strip() and task["customer_knows"] and len(task["backend_records"]) > 50:
                break
            self.fail("task", "incomplete", json.dumps(task, ensure_ascii=False) if task else "")
            task = None
        if not task:
            return None, "task"
        self.task = task
        text, done = await self.customer(task)
        if text is None:
            return None, "customer_language"
        self.messages.append({"role": "user", "content": text})
        calls_in_row = 0
        for _ in range(self.gen.args.max_messages):
            reply = await self.agent()
            if reply is None:
                return None, "agent_turn"
            if isinstance(reply, dict):
                calls_in_row += 1
                if calls_in_row > 6:
                    return None, "tool_chain"
                cid = f"call_{self.k}_{len(self.messages)}"
                result = await self.backend(task, reply["name"], reply["arguments"])
                if result is None:
                    return None, "backend"
                self.messages.append({"role": "assistant", "content": "", "tool_calls": [
                    {"id": cid, "type": "function", "function": reply}]})
                self.messages.append({"role": "tool", "tool_call_id": cid, "content": result})
                continue
            calls_in_row = 0
            self.messages.append({"role": "assistant", "content": reply})
            if done:
                return self.finish()
            text, done = await self.customer(task)
            if text is None:
                return None, "customer_language"
            self.messages.append({"role": "user", "content": text})
        return None, "too_long"

    def finish(self):
        users = [m for m in self.messages if m["role"] == "user"]
        calls = [c for m in self.messages for c in m.get("tool_calls") or []]
        if len(users) < 2:
            return None, "short"
        if not calls:
            return None, "no_tool_call"
        if unverified_action(self.messages, self.world):
            return None, "unverified_action"
        if looped(self.messages):
            return None, "loop"
        if identity_hit(self.messages, self.lang):
            return None, "identity"
        return self.messages, None


class Generator:
    def __init__(self, args):
        self.args = args
        self.out = Path(args.out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.api = Sarvam(args, self.out)
        from tokenizers import Tokenizer
        self.tok = Tokenizer.from_file(args.tokenizer)
        self.kept_tokens = 0
        self.stats = Counter()
        self.done = set()
        for name in ("episodes.jsonl", "rejects.jsonl"):
            path = self.out / name
            if path.exists():
                for line in path.open():
                    if line.strip():
                        row = json.loads(line)
                        self.done.add(row["id"])
                        if name == "episodes.jsonl":
                            self.kept_tokens += row["tokens"]["dialogue"]
                            self.stats["kept"] += 1
                        else:
                            self.stats[f"reject:{row['reason']}"] += 1
        self.sinks = {}

    def write(self, name, row):
        sink = self.sinks.get(name)
        if sink is None:
            sink = self.sinks[name] = (self.out / name).open("a")
        sink.write(json.dumps(row, ensure_ascii=False) + "\n")
        sink.flush()

    def count(self, text):
        return len(self.tok.encode(text, add_special_tokens=False).ids)

    async def worlds(self):
        path = self.out / "worlds.jsonl"
        have = {}
        if path.exists():
            for line in path.open():
                if line.strip():
                    row = json.loads(line)
                    have[row["id"]] = row
        sectors = range(0, len(SECTORS), len(SECTORS) // self.args.sectors) if self.args.sectors else range(len(SECTORS))
        todo = [(s, v) for s in sectors for v in range(self.args.worlds_per_sector) if f"w{s:03d}-{v}" not in have]
        slots = asyncio.Semaphore(self.args.world_concurrency)

        async def one(s, v):
            async with slots:
                for attempt in range(4):
                    world = await self.api.json_reply(
                        "world", WORLD_SYSTEM, WORLD_TASK.format(sector=SECTORS[s], variant=v + 1,
                                                                 total=self.args.worlds_per_sector),
                        WORLD_SCHEMA, 12000, 0.9)
                    if not world:
                        continue
                    world["requires_verification"] = [n for n in world["requires_verification"] if n != TRANSFER]
                    problem = world_problem(world)
                    if problem:
                        self.stats[f"world_reject:{problem}"] += 1
                        continue
                    row = world | {"id": f"w{s:03d}-{v}", "sector": SECTORS[s]}
                    self.write("worlds.jsonl", row)
                    have[row["id"]] = row
                    return
                self.stats["world_failed"] += 1

        if todo:
            print(f"{len(todo)} worlds to build, {len(have)} built", flush=True)
            await asyncio.gather(*(one(s, v) for s, v in todo))
        self.api.usage_path.write_text(json.dumps(self.api.usage | {"spend_inr_pre_gst": round(self.api.spend(), 2)}))
        return sorted(have.values(), key=lambda w: w["id"])

    def plan(self, k, worlds, personas):
        rng = random.Random(f"indic-cs/{k}")
        lang = rng.choices(list(WEIGHTS), weights=list(WEIGHTS.values()))[0]
        return {"world": worlds[rng.randrange(len(worlds))], "persona": rng.choice(personas[lang]), "lang": lang,
                "romanized": rng.random() < ROMANIZED_SHARE, "scenario": rng.choice(SCENARIOS)}

    async def episode(self, k, worlds, personas):
        p = self.plan(k, worlds, personas)
        ep = Episode(self, k, p["world"], p["persona"], p["lang"], p["romanized"], p["scenario"])
        try:
            messages, reason = await ep.run()
        except Exception as exc:  # noqa: BLE001 - one bad episode must not stop the run
            messages, reason = None, f"exception:{type(exc).__name__}"
        meta = {"id": f"ep{k:07d}", "lang": p["lang"], "romanized": p["romanized"], "scenario": p["scenario"],
                "world_id": p["world"]["id"], "sector": p["world"]["sector"], "company": p["world"]["company_name"],
                "persona_uuid": p["persona"]["uuid"], "resampled": dict(ep.resampled)}
        if messages is None:
            self.stats[f"reject:{reason}"] += 1
            self.write("rejects.jsonl", meta | {"reason": reason, "failures": ep.failures, "messages": ep.messages,
                                                "task": ep.task})
            return
        system = AGENT_SYSTEM.format(policy=p["world"]["policy"])
        dialogue = 0
        for m in messages:
            dialogue += self.count(m.get("content") or "")
            for call in m.get("tool_calls") or []:
                dialogue += self.count(call["function"]["name"] + call["function"]["arguments"])
        context = self.count(system) + self.count(json.dumps(ep.tools, ensure_ascii=False))
        self.kept_tokens += dialogue
        self.stats["kept"] += 1
        self.write("episodes.jsonl", meta | {
            "domain": p["world"]["sector"], "system": system, "tools": ep.tools,
            "messages": [{"role": "system", "content": system}] + messages, "task": ep.task,
            "tokens": {"dialogue": dialogue, "context": context}, "model": "sarvam-105b"})

    async def report(self, started, start_tokens):
        while True:
            await asyncio.sleep(60)
            hours = (time.time() - started) / 3600
            rate = (self.kept_tokens - start_tokens) / max(hours, 1e-6)
            left = max(0, self.args.target_tokens - self.kept_tokens)
            rejects = {k.split(":", 1)[1]: v for k, v in self.stats.items() if k.startswith("reject:")}
            line = {"time": time.strftime("%Y-%m-%d %H:%M"), "kept": self.stats["kept"],
                    "tokens": self.kept_tokens, "tokens_per_hour": round(rate),
                    "eta_hours": round(left / rate, 1) if rate else None, "rejects": rejects,
                    "spend_inr_pre_gst": round(self.api.spend(), 0), "calls": self.api.usage["calls"],
                    "http_429": self.api.usage["http_429"], "http_error": self.api.usage["http_error"]}
            print(json.dumps(line, ensure_ascii=False), flush=True)
            self.api.usage_path.write_text(json.dumps(self.api.usage | {"spend_inr_pre_gst": round(self.api.spend(), 2)}))

    async def run(self):
        await self.api.open()
        worlds = await self.worlds()
        print(f"{len(worlds)} worlds ready", flush=True)
        personas = {lang: [] for lang in LANGS}
        for line in open(self.args.personas):
            row = json.loads(line)
            personas[row["lang"]].append(row)
        missing = [lang for lang, rows in personas.items() if not rows]
        if missing:
            raise SystemExit(f"no personas for {missing}")
        started, start_tokens = time.time(), self.kept_tokens
        reporter = asyncio.create_task(self.report(started, start_tokens))
        slots = asyncio.Semaphore(self.args.concurrency)
        running = set()
        k = 0
        while self.kept_tokens < self.args.target_tokens and self.api.spend() < self.args.budget_inr:
            if self.args.limit and k >= self.args.limit:
                break
            if f"ep{k:07d}" in self.done:
                k += 1
                continue
            await slots.acquire()
            task = asyncio.create_task(self.episode(k, worlds, personas))
            running.add(task)
            task.add_done_callback(lambda t: (running.discard(t), slots.release()))
            k += 1
        if running:
            await asyncio.gather(*running)
        reporter.cancel()
        self.api.usage_path.write_text(json.dumps(self.api.usage | {"spend_inr_pre_gst": round(self.api.spend(), 2)}))
        summary = {"kept": self.stats["kept"], "tokens": self.kept_tokens, "target": self.args.target_tokens,
                   "spend_inr_pre_gst": round(self.api.spend(), 2), "stats": dict(self.stats)}
        print(json.dumps(summary), flush=True)
        if self.kept_tokens >= self.args.target_tokens or self.api.spend() >= self.args.budget_inr:
            (self.out / "DONE").write_text(json.dumps(summary))
        await self.api.session.close()


PERSONA_COLUMNS = ["uuid", "persona", "linguistic_background", "sex", "age", "occupation", "education_level",
                   "first_language", "zone", "state", "district"]


def personas(out, files):
    """India personas whose first language is one of the seven, as JSONL."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()
    names = {name.lower(): code for code, (name, _) in LANGS.items()}
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    with (out / "personas.jsonl").open("w") as sink:
        for i in range(files):
            path = f"datasets/nvidia/Nemotron-Personas-India/data/en_IN-{i:05d}-of-00011.parquet"
            with fs.open(path, "rb", block_size=32 << 20) as handle:
                pf = pq.ParquetFile(handle)
                for g in range(pf.metadata.num_row_groups):
                    for row in pf.read_row_group(g, columns=PERSONA_COLUMNS).to_pylist():
                        code = names.get(str(row["first_language"]).strip().lower())
                        if code:
                            counts[code] += 1
                            sink.write(json.dumps(row | {"lang": code}, ensure_ascii=False) + "\n")
    print(json.dumps(dict(counts)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("personas")
    p.add_argument("out")
    p.add_argument("--files", type=int, default=2)
    r = sub.add_parser("run")
    r.add_argument("out")
    r.add_argument("--personas", required=True)
    r.add_argument("--tokenizer", required=True)
    r.add_argument("--target-tokens", type=int, default=200_000_000)
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--sectors", type=int, default=0, help="spread over this many sectors (pilot); 0 uses all")
    r.add_argument("--worlds-per-sector", type=int, default=WORLDS_PER_SECTOR)
    r.add_argument("--concurrency", type=int, default=48)
    r.add_argument("--world-concurrency", type=int, default=24)
    r.add_argument("--connections", type=int, default=256)
    r.add_argument("--max-messages", type=int, default=40)
    r.add_argument("--budget-inr", type=float, default=100_000)
    r.add_argument("--price-in", type=float, default=10.0)
    r.add_argument("--price-cached", type=float, default=0.25)
    r.add_argument("--price-out", type=float, default=25.0)
    args = parser.parse_args()
    if args.command == "personas":
        personas(args.out, args.files)
    else:
        asyncio.run(Generator(args).run())


if __name__ == "__main__":
    main()
