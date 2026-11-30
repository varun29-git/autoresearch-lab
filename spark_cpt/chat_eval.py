"""Quick chat-model suite for Spark merges, through each model's own chat template.

Greedy decoding, Hugging Face ``generate`` with left padding. Tasks (thinking off unless
named ``_think``):

- ifeval: all 541 IFEval prompts, prompt-level strict and loose accuracy (lm-eval's checkers).
- gsm8k: first 250 GSM8K test questions, last number in the answer.
- gsm8k_indic: Hindi, Tamil and Bengali GSM8K (sarvamai/gsm8k-indic), first 100 each,
  native digits normalized.
- bfcl_simple: first 200 BFCL v3 "simple" cases; the call is parsed from Spark's
  ``<tool_call>name<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>`` grammar and
  checked against the possible answers (name, required arguments, accepted values).
- gsm8k_think: first 100 GSM8K questions with thinking on (high effort).
- gsm8k_think_passk / math500_think_passk: ``EVAL_SAMPLES`` independent samples
  (default 8) with temperature 1.0, top_p 0.95; reports unbiased pass@1/4/8.
- gpqa_diamond: GPQA-Diamond, Spark's published decoding, last boxed letter.
- aime2026: AIME 2026 (math-ai/aime26), four samples, Spark's published decoding, last integer.
- ifbench: all 300 IFBench prompts, prompt-level strict and loose.
- indic_tool: held-out translated tool dialogues (``i5_recheck`` heldout split, never
  trained), up to 40 per language of each kind. ``call``: the dialogue up to the first
  tool call that follows an Indic user turn; exact match of every call (name and
  arguments). ``reply``: the dialogue up to an Indic answer that follows a tool result;
  the answer must be mostly in the user's script and keep the numbers of the reference
  answer that the context contains.
- indic_ifeval: AI4Bharat IndicIFEval, seven training languages. Trans rows tagged
  ``correct`` plus the ground split; lm-eval IFEval checkers, thinking off, 1,280 new tokens.
- indic_identity: short "who are you" probes in English and the seven languages; the
  answer must name Terminus and Compact Intelligence.
- flores_indic: FLORES+ English→seven-language translation, ``FLORES_N`` sentences
  (default 128), chrF++.

``unfinished`` is the share of generations that hit the token limit without an end token,
the first sign of a broken merge. Results: ``<out>/<model name>.json`` with per-item rows.
Each item is also appended to ``<out>/<name>.<task>.jsonl`` as soon as it finishes, so a
killed run can resume.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import re
import time

import torch

# The answer stops at the end token or at the checkpoint's trained length, counting the
# prompt. EVAL_CONTEXT sets that length: 4096 for the 4K stage, 8192 for the 8K stage.
TRAINED_LENGTH = int(os.environ.get("EVAL_CONTEXT", "4096"))
# Spark's published eval: thinking high, temperature 1.0, top_p 0.95, top_k off,
# and the quickstart generation length.
SPARK_SAMPLE = {"temperature": 1.0, "top_p": 0.95}
SPARK_NEW_TOKENS = 131072


def published():
    """Match Spark-X2.6's card: thinking high, temperature 1.0, top_p 0.95, top_k off, 131,072 new tokens."""
    return os.environ.get("EVAL_PUBLISHED") == "1"


def decode_settings():
    """Spark's sampler by default. EVAL_GREEDY=1, EVAL_TEMPERATURE and EVAL_TOP_P change it for decode checks."""
    if os.environ.get("EVAL_GREEDY") == "1" and not published():
        return None
    return {"temperature": float(os.environ.get("EVAL_TEMPERATURE", SPARK_SAMPLE["temperature"])),
            "top_p": float(os.environ.get("EVAL_TOP_P", SPARK_SAMPLE["top_p"]))}


def published_cap(fallback):
    return int(os.environ.get("EVAL_NEW_TOKENS", SPARK_NEW_TOKENS)) if published() else fallback


def thinking_on():
    return os.environ.get("EVAL_THINKING", "high") != "off"


def shape(text):
    """Length and structure of one generation, kept beside the score."""
    return {"chars": len(text), "closed_think": "</think>" in text, "tool_call": "<tool_call>" in text}
CHUNK = 4096
DIGITS = {ord(c): str(i) for block in ("०१२३४५६७८९", "০১২৩৪৫৬৭৮৯", "௦௧௨௩௪௫௬௭௮௯", "౦౧౨౩౪౫౬౭౮౯", "೦೧೨೩೪೫೬೭೮೯", "૦૧૨૩૪૫૬૭૮૯") for i, c in enumerate(block)}


def new_token_limit(requested, context, prompt_len=0):
    """New tokens that keep prompt + answer inside the trained 4,096."""
    del requested
    return max(0, min(int(context), TRAINED_LENGTH) - int(prompt_len))


def batch_width(span, requested_batch):
    """How many sequences of ``span`` tokens fit in about 6 GiB of KV cache (EVAL_KV_GIB changes the budget)."""
    slots = int(float(os.environ.get("EVAL_KV_GIB", "6")) * 1024 ** 3) // (56 * 1024)
    return max(1, min(int(requested_batch), slots // max(int(span), 1)))
INDIC = {"hi": "hi", "ta": "ta", "bn": "bn"}
CALL = re.compile(r"<tool_call>(.*?)</tool_call>", re.S)
ARG = re.compile(r"<arg_key>(.*?)</arg_key><arg_value>(.*?)</arg_value>", re.S)


def last_number(text):
    text = text.translate(DIGITS).replace(",", "")
    found = re.findall(r"-?\d+(?:\.\d+)?", text.split("</think>")[-1])
    return float(found[-1]) if found else None


BOXED_CHOICE = re.compile(r"\\boxed\{[^}]*([A-D])[^}]*\}")
STANDALONE_CHOICE = re.compile(r"(?:^|[^A-Za-z])([A-D])(?:[^A-Za-z]|$)")


def contest_integer(text):
    """Last boxed integer, otherwise the last integer in the answer."""
    answer = text.split("</think>")[-1].replace(",", "")
    boxed = re.findall(r"\\boxed\{([^{}]*)\}", answer)
    for chunk in reversed(boxed):
        found = re.search(r"-?\d+", chunk)
        if found:
            value = _bounded_int(found.group(0))
            if value is not None:
                return value
    found = re.findall(r"-?\d+", answer)
    return _bounded_int(found[-1]) if found else None


def _bounded_int(token):
    """None when the digits exceed Python's conversion limit, so one trace cannot kill the run."""
    try:
        return int(token)
    except ValueError:
        return None


def extract_choice(text):
    """Last boxed letter, otherwise the last standalone A–D in the answer."""
    answer = text.split("</think>")[-1]
    boxed = BOXED_CHOICE.findall(answer)
    if boxed:
        return boxed[-1]
    letters = STANDALONE_CHOICE.findall(answer)
    return letters[-1] if letters else None


def gold_number(answer):
    return float(str(answer).split("####")[-1].strip().replace(",", "").translate(DIGITS))


def eval_samples():
    return max(1, int(os.environ.get("EVAL_SAMPLES", "8")))


def math_n(default):
    return int(os.environ.get("MATH_N", default))


def subset(rows, n):
    """Evenly spaced prefix of ``rows``, so a short pass@k draw is not the first easy items."""
    rows = list(rows)
    n = max(1, min(int(n), len(rows)))
    if n == len(rows):
        return rows
    step = len(rows) / n
    return [rows[min(len(rows) - 1, int(i * step))] for i in range(n)]


def pass_at_k(n, c, k):
    """Unbiased pass@k (Chen et al. 2021). ``n`` samples, ``c`` correct, want ``k``."""
    n, c, k = int(n), int(c), int(k)
    if k <= 0 or n <= 0 or c <= 0:
        return 0.0
    if k > n:
        k = n
    if n - c < k:
        return 1.0
    return 1.0 - math.prod((n - c - i) / (n - i) for i in range(k))


def passk_summary(items, samples, ks=(1, 4, 8)):
    groups = {}
    for item in items:
        groups.setdefault(str(item["i"]).rsplit("#", 1)[0], []).append(item)
    hit, scores = [], {k: [] for k in ks if k <= samples}
    for rows in groups.values():
        n = len(rows)
        c = sum(1 for row in rows if row.get("correct"))
        hit.append(c > 0)
        for k, bucket in scores.items():
            if n >= k:
                bucket.append(pass_at_k(n, c, k))
    summary = {"n": len(groups), "samples": samples, "any": mean(hit)}
    for k, bucket in scores.items():
        summary[f"pass_at_{k}"] = mean(bucket)
    return summary


def use_sdpa_attention(model):
    """Spark's HF modeling hardcodes eager matmul attention. Point that kernel at SDPA."""
    import math
    import sys
    module = sys.modules.get(type(model).__module__)
    eager = getattr(module, "eager_attention_forward", None) if module else None
    if eager is None:
        print(json.dumps({"attention": "eager", "reason": "no eager_attention_forward"}), flush=True)
        return
    if getattr(eager, "_ci1_sdpa", False):
        return

    def sdpa_attention_forward(mod, query, key, value, attention_mask=None, scaling=None, dropout=0.0, **kwargs):
        if scaling is None:
            scaling = 1.0 / math.sqrt(query.shape[-1])
        mask = attention_mask[:, :, :, :key.shape[-2]] if attention_mask is not None else None
        drop = dropout if getattr(mod, "training", False) else 0.0
        try:
            out = torch.nn.functional.scaled_dot_product_attention(
                query, key, value, attn_mask=mask, dropout_p=drop, scale=scaling,
                enable_gqa=query.size(1) != key.size(1))
            return out, None
        except Exception:
            return eager(mod, query, key, value, attention_mask=attention_mask, scaling=scaling,
                         dropout=dropout, **kwargs)

    sdpa_attention_forward._ci1_sdpa = True
    module.eager_attention_forward = sdpa_attention_forward
    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    print(json.dumps({"attention": "sdpa"}), flush=True)


class Model:
    def __init__(self, path, batch, max_input=4096):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
        self.tok.padding_side = "left"
        self.model = AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True, dtype=torch.bfloat16).cuda().eval()
        use_sdpa_attention(self.model)
        self.batch, self.max_input = batch, max_input
        self.eos = self.tok.eos_token_id
        if self.eos is None:
            self.eos = self.tok.convert_tokens_to_ids("<｜end▁of▁sentence｜>")
        self.context = int(getattr(self.model.config, "max_position_embeddings", 1_048_576))

    def prompt(self, messages, tools=None, thinking=False):
        extra = {"reasoning_effort": "high"} if thinking else {}
        return self.tok.apply_chat_template(messages, tools=tools, tokenize=False, add_generation_prompt=True,
                                            enable_thinking=thinking, **extra)

    @torch.no_grad()
    def generate(self, prompts, max_new=TRAINED_LENGTH, *, finish=True, sample=None, on_done=None):
        """Generate until the end token. ``finish`` stops at the trained 4,096, counting the prompt.
        ``sample`` uses Spark's published temperature and top_p, and ``max_new`` is then the new-token ceiling.
        ``on_done(i, text, finished)`` runs as soon as sequence ``i`` hits EOS or its cap."""
        encoded = [self.tok(prompt, add_special_tokens=False)["input_ids"] for prompt in prompts]
        if sample or not finish:
            limits = [max(0, min(int(max_new), self.context - len(ids) - 1)) for ids in encoded]
        else:
            limits = [new_token_limit(max_new, self.context, len(ids)) for ids in encoded]
        produced = [[] for _ in encoded]
        finished = [False] * len(encoded)
        pending = [i for i, room in enumerate(limits) if room > 0]
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else 2
        reported = set()

        def report(i, done):
            if on_done is None or i in reported:
                return
            reported.add(i)
            finished[i] = done
            on_done(i, self.tok.decode(produced[i], skip_special_tokens=False), done)

        while pending:
            pending.sort(key=lambda i: len(encoded[i]) + len(produced[i]))
            batch, span = [], 0
            for i in pending:
                span = len(encoded[i]) + len(produced[i]) + CHUNK
                if batch and len(batch) >= batch_width(span, self.batch):
                    break
                batch.append(i)
            seqs = [encoded[i] + produced[i] for i in batch]
            longest = max(len(seq) for seq in seqs)
            room = min(limits[i] - len(produced[i]) for i in batch)
            width = min(CHUNK, room, self.context - longest)
            if width <= 0:
                pending = [i for i in pending if i not in batch]
                for i in batch:
                    report(i, False)
                continue
            rows, mask = [], []
            for seq in seqs:
                gap = longest - len(seq)
                rows.append([pad] * gap + seq)
                mask.append([0] * gap + [1] * len(seq))
            attempt = width
            while True:
                try:
                    gen_args = dict(max_new_tokens=attempt, eos_token_id=self.eos, pad_token_id=pad)
                    if sample:
                        # Spark stores top_k=-1 for "off". The sampler rejects a negative value.
                        self.model.generation_config.top_k = None
                        self.model.generation_config.repetition_penalty = 1.0
                        gen_args.update(do_sample=True, temperature=float(sample["temperature"]),
                                        top_p=float(sample["top_p"]), repetition_penalty=1.0)
                    else:
                        gen_args.update(do_sample=False)
                    gen = self.model.generate(
                        input_ids=torch.tensor(rows, dtype=torch.long, device="cuda"),
                        attention_mask=torch.tensor(mask, dtype=torch.long, device="cuda"), **gen_args)
                    break
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    print(f"oom length {longest} width {attempt} batch {len(batch)}", flush=True)
                    if len(batch) > 1:
                        self.batch = max(1, len(batch) // 2)
                        gen = None
                        break
                    if attempt <= 256:
                        gen = None
                        break
                    attempt //= 2
            if gen is None and len(batch) > 1:
                continue
            if gen is None:
                pending = [i for i in pending if i not in batch]
                for i in batch:
                    report(i, False)
                continue
            still = []
            for row, i in enumerate(batch):
                new = gen[row, longest:].tolist()
                if self.eos in new:
                    produced[i].extend(new[:new.index(self.eos)])
                    report(i, True)
                else:
                    produced[i].extend(new)
                    if len(produced[i]) < limits[i] and len(encoded[i]) + len(produced[i]) + 1 < self.context:
                        still.append(i)
                    else:
                        report(i, False)
            pending = [i for i in pending if i not in batch] + still
        for i in range(len(encoded)):
            report(i, finished[i])
        return [(self.tok.decode(ids, skip_special_tokens=False), done) for ids, done in zip(produced, finished)]


def ifeval_scorer():
    """lm-eval's IFEval checkers without importing the lm-eval package (and its pinned stack)."""
    import importlib.util
    import sys
    import types
    root = Path(importlib.util.find_spec("lm_eval").submodule_search_locations[0])
    for name, path in (("lm_eval", root), ("lm_eval.tasks", root / "tasks"), ("lm_eval.tasks.ifeval", root / "tasks/ifeval")):
        if name not in sys.modules:
            module = types.ModuleType(name); module.__path__ = [str(path)]; sys.modules[name] = module
    from lm_eval.tasks.ifeval.utils import process_results
    return process_results


SHARD = [0, 1]
CKPT = {"dir": None, "name": None, "task": None}


def ckpt_path(task=None):
    task = task or CKPT.get("task")
    if not CKPT.get("dir") or not task:
        return None
    return Path(CKPT["dir"]) / f"{CKPT['name']}.{task}.jsonl"


def ckpt_load(task=None):
    path = ckpt_path(task)
    items = []
    if path is None or not path.exists():
        return items
    for line in path.open():
        if line.strip():
            items.append(json.loads(line))
    return items


def ckpt_append(item, task=None):
    path = ckpt_path(task)
    if path is None:
        return
    with path.open("a") as handle:
        handle.write(json.dumps(item, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    print(json.dumps({"ckpt": task or CKPT.get("task"), "i": item.get("i"), "correct": item.get("correct"),
                      "strict": item.get("strict"), "finished": item.get("finished")}), flush=True)


def generate_scored(model, prompts, score, **gen_kw):
    """Run ``generate`` and checkpoint each scored item. ``score(i, text, done)`` returns a dict."""
    prior = {item["i"]: item for item in ckpt_load() if isinstance(item.get("i"), int)}
    keep_p, keep_i = [], []
    for i, prompt in enumerate(prompts):
        if i in prior:
            continue
        keep_p.append(prompt)
        keep_i.append(i)
    got = dict(prior)

    def on_done(j, text, done):
        i = keep_i[j]
        item = score(i, text, done)
        item["i"] = i
        got[i] = item
        ckpt_append(item)

    if keep_p:
        model.generate(keep_p, on_done=on_done, **gen_kw)
    items = []
    for i in range(len(prompts)):
        if i not in got:
            item = score(i, "", False)
            item["i"] = i
            got[i] = item
            ckpt_append(item)
        items.append(got[i])
    return items


def take_shard(rows):
    index, count = SHARD
    if count <= 1:
        return list(rows)
    return list(rows)[index::count]


def ifeval(model):
    from datasets import load_dataset
    process_results = ifeval_scorer()
    rows = take_shard(load_dataset("google/IFEval", split="train"))
    think = published() or thinking_on()
    sample = decode_settings() if published() else None
    cap = published_cap(1280)
    torch.manual_seed(0)
    prompts = [model.prompt([{"role": "user", "content": r["prompt"]}], thinking=think) for r in rows]

    def score(i, text, done):
        result = process_results(rows[i], [text.split("</think>")[-1].strip()])
        return {"key": rows[i]["key"], "strict": result["prompt_level_strict_acc"],
                "loose": result["prompt_level_loose_acc"], "finished": done}

    items = generate_scored(model, prompts, score, max_new=cap, finish=not published(), sample=sample)
    return {"strict": mean(i["strict"] for i in items), "loose": mean(i["loose"] for i in items)}, items


def gsm_items(model, rows, question, answer, thinking, max_new, tag, samples=1, sample=None):
    suffix = "\nGive the final answer as a number on the last line."
    # GSM_FINISH=0 honors max_new. The default still stops at the trained context.
    finish = os.environ.get("GSM_FINISH", "1") != "0" and not published()
    samples = max(1, int(samples))
    if sample is None:
        sample = decode_settings() if published() or samples > 1 else None
    cap = published_cap(max_new)
    if sample:
        torch.manual_seed(0)
    prior = {item["i"]: item for item in ckpt_load() if item.get("i") is not None}
    prompts, keys, rest = [], [], []
    for i, row in enumerate(rows):
        prompt = model.prompt([{"role": "user", "content": question(row) + suffix}], thinking=thinking)
        for s in range(samples):
            key = f"{tag}:{i}" if samples == 1 else f"{tag}:{i}#{s}"
            if key in prior:
                continue
            prompts.append(prompt)
            keys.append(key)
            rest.append(row)
    scored = dict(prior)

    def on_done(j, text, done):
        pred, gold = last_number(text), gold_number(answer(rest[j]))
        item = {"i": keys[j], "set": tag, "correct": pred is not None and abs(pred - gold) < 1e-6,
                "finished": done, "closed": "</think>" in text, "tail": text[-200:]}
        scored[keys[j]] = item
        ckpt_append(item)

    if prompts:
        model.generate(prompts, cap, finish=finish, sample=sample, on_done=on_done)
    items = []
    for i, _row in enumerate(rows):
        for s in range(samples):
            key = f"{tag}:{i}" if samples == 1 else f"{tag}:{i}#{s}"
            if key not in scored:
                item = {"i": key, "set": tag, "correct": False, "finished": False, "closed": False, "tail": ""}
                scored[key] = item
                ckpt_append(item)
            items.append(scored[key])
    return items


def gsm_n(default):
    return int(os.environ.get("GSM_N", default))


def gsm_new(thinking, default):
    cap = int(os.environ.get("GSM_THINK_NEW" if thinking else "GSM_NEW", default))
    return cap


def gsm8k(model, n=250, thinking=False, max_new=768):
    from datasets import load_dataset
    rows = list(load_dataset("openai/gsm8k", "main", split="test"))[:gsm_n(n)]
    items = gsm_items(model, rows, lambda r: r["question"], lambda r: r["answer"], thinking,
                      gsm_new(thinking, max_new), "en")
    return {"accuracy": mean(i["correct"] for i in items), "n": len(items),
            "closed": mean(i["closed"] for i in items)}, items


def gsm8k_indic(model, n=100, thinking=False, max_new=768):
    from datasets import load_dataset
    langs = [x for x in os.environ.get("GSM_INDIC_LANGS", ",".join(INDIC)).split(",") if x]
    items, summary = [], {}
    for lang in langs:
        rows = list(load_dataset("sarvamai/gsm8k-indic", lang, split="test"))[:gsm_n(n)]
        part = gsm_items(model, rows, lambda r: r["question"], lambda r: r["answer"], thinking,
                         gsm_new(thinking, max_new), lang)
        summary[lang] = mean(i["correct"] for i in part); items += part
    summary["mean"] = mean(summary[lang] for lang in langs)
    summary["n"] = len(items)
    summary["closed"] = mean(i["closed"] for i in items)
    return summary, items


def schema(params):
    """BFCL's Python-flavoured types to JSON schema types."""
    kinds = {"dict": "object", "float": "number", "tuple": "array", "any": "string"}
    out = dict(params)
    if "type" in out:
        out["type"] = kinds.get(out["type"], out["type"])
    for key in ("properties",):
        if key in out:
            out[key] = {k: schema(v) for k, v in out[key].items()}
    if "items" in out:
        out["items"] = schema(out["items"])
    return out


def value(text):
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def same(a, b):
    if isinstance(b, str) and isinstance(a, str):
        return a.strip().lower() == b.strip().lower()
    if isinstance(b, (int, float)) and isinstance(a, (int, float)) and not isinstance(a, bool):
        return float(a) == float(b)
    if isinstance(b, list) and isinstance(a, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(b, dict) and isinstance(a, dict):
        return all(k in a and any(same(a[k], v) for v in (vals if isinstance(vals, list) else [vals]))
                   for k, vals in b.items() if not (isinstance(vals, list) and "" in vals and k not in a))
    return a == b


def bfcl_correct(text, truth, functions):
    calls = CALL.findall(text.split("</think>")[-1])
    if len(calls) != 1:
        return False, "calls=%d" % len(calls)
    head = calls[0].split("<arg_key>", 1)[0].strip()
    name, expected = next(iter(truth.items()))
    if head != name:
        return False, "name"
    args = {k.strip(): value(v) for k, v in ARG.findall(calls[0])}
    spec = next(f for f in functions if f["name"] == name)["parameters"]
    allowed = set(spec.get("properties", {}))
    if set(args) - allowed:
        return False, "unknown_arg"
    for key, accepted in expected.items():
        optional = "" in accepted
        if key not in args:
            if optional:
                continue
            return False, "missing:" + key
        if not any(same(args[key], option) for option in accepted if option != ""):
            return False, "value:" + key
    return True, "ok"


def gpqa_diamond(model):
    """GPQA-Diamond, Spark's published decoding: thinking high, temperature 1.0, top_p 0.95, top_k off."""
    from datasets import load_dataset
    rows = take_shard(load_dataset("hendrydong/gpqa_diamond_mc", split="test"))
    golds, prompts = [], []
    ask = "\nGive the letter of the correct choice, and put that letter in \\boxed{}."
    for row in rows:
        boxed = BOXED_CHOICE.findall(str(row.get("solution") or ""))
        golds.append(boxed[-1] if boxed else None)
        prompts.append(model.prompt([{"role": "user", "content": str(row["problem"]).strip() + ask}],
                                    thinking=thinking_on()))
    torch.manual_seed(0)
    # 131,072 new tokens does not finish on this checkpoint: answers do not stop.
    # 8,192 keeps thinking high and Spark's sampler, and the run ends.

    def score(i, text, done):
        closed = "</think>" in text
        pred = extract_choice(text) if closed else None
        gold = golds[i]
        return {"correct": bool(closed and gold is not None and pred == gold), "finished": done,
                "pred": pred, "gold": gold, "tail": text[-200:], **shape(text)}

    items = generate_scored(model, prompts, score,
                            max_new=published_cap(int(os.environ.get("GPQA_NEW_TOKENS", "8192"))),
                            finish=False, sample=decode_settings())
    scored = [item for item in items if item["gold"]]
    closed_items = [item for item in scored if item["closed_think"]]
    return {"accuracy": mean(item["correct"] for item in closed_items),
            "n_closed": len(closed_items), "n": len(scored)}, items


def bfcl_simple(model, n=200, thinking=False):
    from huggingface_hub import hf_hub_download
    repo = "gorilla-llm/Berkeley-Function-Calling-Leaderboard"
    load = lambda name: [json.loads(l) for l in open(hf_hub_download(repo, name, repo_type="dataset")) if l.strip()]
    rows, answers = load("BFCL_v3_simple.json")[:n], {r["id"]: r for r in load("possible_answer/BFCL_v3_simple.json")}
    prompts = []
    for r in rows:
        tools = [{"type": "function", "function": f | {"parameters": schema(f["parameters"])}} for f in r["function"]]
        prompts.append(model.prompt(r["question"][0], tools=tools, thinking=thinking or published()))
    cap = published_cap(2048 if thinking or published() else 512)
    sample = decode_settings() if published() else None
    if published():
        torch.manual_seed(0)

    def score(i, text, done):
        row = rows[i]
        ok, why = bfcl_correct(text, answers[row["id"]]["ground_truth"][0], row["function"])
        return {"id": row["id"], "correct": ok, "why": why, "finished": done, "tail": text[-300:]}

    items = generate_scored(model, prompts, score, max_new=cap,
                            finish=not (thinking or published()), sample=sample)
    return {"accuracy": mean(i["correct"] for i in items)}, items


INDIC_TOOL_DATA = []
TOOL_PER_LANGUAGE = 40
TOOL_MAX_PROMPT = 6144


def call_arguments(call):
    args = call["function"].get("arguments")
    return json.loads(args) if isinstance(args, str) else args


def tool_messages(turns):
    """Template messages from a translated record: Indic text, no reasoning, argument mappings."""
    out = []
    for turn in turns:
        m = {"role": "system" if turn["role"] == "developer" else turn["role"], "content": turn.get("content") or ""}
        if turn.get("tool_calls"):
            m["tool_calls"] = [{"type": "function", "function": {"name": c["function"]["name"],
                                                                 "arguments": call_arguments(c)}}
                               for c in turn["tool_calls"]]
        out.append(m)
    return out


def tool_items(records):
    """(kind, record, index of the gold assistant turn), up to TOOL_PER_LANGUAGE per language and kind."""
    items, count = [], {}
    for record in sorted(records, key=lambda r: r["id"]):
        turns = record["turns"]
        indic_user = [i for i, t in enumerate(turns) if t["role"] == "user" and t.get("translate")]
        calls = [i for i, t in enumerate(turns) if t["role"] == "assistant" and t.get("tool_calls")
                 and indic_user and indic_user[0] < i]
        replies = [i for i, t in enumerate(turns) if t["role"] == "assistant" and t.get("translate")
                   and not t.get("tool_calls") and i and turns[i - 1]["role"] == "tool"]
        for kind, found in (("call", calls[:1]), ("reply", replies[-1:])):
            key = (kind, record["lang"])
            if found and count.get(key, 0) < TOOL_PER_LANGUAGE:
                count[key] = count.get(key, 0) + 1
                items.append((kind, record, found[0]))
    return items


def parsed_calls(text):
    calls = []
    for body in CALL.findall(text.split("</think>")[-1]):
        calls.append((body.split("<arg_key>", 1)[0].strip(), {k.strip(): value(v) for k, v in ARG.findall(body)}))
    return calls


def calls_match(predicted, gold):
    if len(predicted) != len(gold):
        return False
    left = list(predicted)
    for name, args in gold:
        hit = next((p for p in left if p[0] == name and set(p[1]) == set(args)
                    and all(same(p[1][k], args[k]) for k in args)), None)
        if hit is None:
            return False
        left.remove(hit)
    return True


def reply_scores(text, gold, context, lang):
    from spark_cpt.i5_recheck import bare, numbers, word_scripts
    answer = text.split("</think>")[-1]
    target, letters = word_scripts(bare(answer), lang)
    wanted = set(numbers(gold)) & set(numbers(context))
    kept = set(numbers(answer))
    return {"in_language": bool(letters) and target >= 0.6 * letters,
            "numbers": (len(wanted & kept) / len(wanted)) if wanted else None}


def indic_tool(model):
    records = [json.loads(line) for path in INDIC_TOOL_DATA for line in open(path, encoding="utf-8") if line.strip()]
    prompts, kept = [], []
    for kind, record, k in tool_items(records):
        prompt = model.prompt(tool_messages(record["turns"][:k]), tools=record.get("tools") or None)
        if len(model.tok(prompt, add_special_tokens=False)["input_ids"]) <= TOOL_MAX_PROMPT:
            prompts.append(prompt); kept.append((kind, record, k))
    batch, max_input = model.batch, model.max_input
    model.batch, model.max_input = max(1, batch // 4), TOOL_MAX_PROMPT
    try:
        outs = model.generate(prompts, 768)
    finally:
        model.batch, model.max_input = batch, max_input
    items = []
    for (kind, record, k), (text, done) in zip(kept, outs):
        gold = record["turns"][k]
        row = {"id": record["id"], "lang": record["lang"], "kind": kind, "finished": done, "tail": text[-300:]}
        if kind == "call":
            want = [(c["function"]["name"], call_arguments(c)) for c in gold["tool_calls"]]
            got = parsed_calls(text)
            row |= {"exact": calls_match(got, want),
                    "names": sorted(n for n, _ in got) == sorted(n for n, _ in want)}
        else:
            context = "\n".join(t.get("content") or "" for t in record["turns"][:k])
            row |= reply_scores(text, gold["content"], context, record["lang"])
        items.append(row)
    calls = [i for i in items if i["kind"] == "call"]
    replies = [i for i in items if i["kind"] == "reply"]
    summary = {"call_exact": mean(i["exact"] for i in calls), "call_names": mean(i["names"] for i in calls),
               "reply_in_language": mean(i["in_language"] for i in replies),
               "reply_numbers": mean(i["numbers"] for i in replies if i["numbers"] is not None),
               "calls": len(calls), "replies": len(replies)}
    for lang in sorted({i["lang"] for i in items}):
        summary[f"call_exact_{lang}"] = mean(i["exact"] for i in calls if i["lang"] == lang)
        summary[f"reply_in_language_{lang}"] = mean(i["in_language"] for i in replies if i["lang"] == lang)
    return summary, items


def boxed_answer(text):
    answer = text.split("</think>")[-1]
    start = answer.rfind("\\boxed{")
    if start < 0:
        return None
    depth, i = 1, start + len("\\boxed{")
    for j in range(i, len(answer)):
        depth += {"{": 1, "}": -1}.get(answer[j], 0)
        if depth == 0:
            return answer[i:j]
    return None


def math_match(text, gold):
    """Integer gold matches the last integer. Other numbers match the last number. Anything else matches the boxed text."""
    gold = str(gold).strip().replace(",", "").translate(DIGITS)
    answer = text.split("</think>")[-1].translate(DIGITS)
    boxed = boxed_answer(text)
    if re.fullmatch(r"-?\d+", gold):
        return contest_integer(answer) == int(gold)
    if re.fullmatch(r"-?\d+(?:\.\d+)?", gold):
        found = re.findall(r"-?\d+(?:\.\d+)?", (boxed if boxed is not None else answer).replace(",", ""))
        return bool(found) and abs(float(found[-1]) - float(gold)) <= 1e-6 * max(1.0, abs(float(gold)))
    squash = lambda s: re.sub(r"\s|\$", "", s or "")
    return boxed is not None and squash(boxed) == squash(gold)


def math500(model, thinking=False, max_new=1024):
    """MATH-500, greedy. Thinking on uses the longer cap. AIME is a separate task and is not included."""
    from datasets import load_dataset
    rows = list(load_dataset("HuggingFaceH4/MATH-500", split="test"))
    cap = int(os.environ.get("GSM_THINK_NEW" if thinking else "GSM_NEW", "4096" if thinking else max_new))
    ask = "\nPut the final answer in \\boxed{}."
    prompts = [model.prompt([{"role": "user", "content": str(r["problem"]).strip() + ask}], thinking=thinking)
               for r in rows]

    def score(i, text, done):
        row = rows[i]
        return {"correct": math_match(text, row["answer"]), "finished": done, "closed": "</think>" in text,
                "subject": row.get("subject"), "tail": text[-200:]}

    items = generate_scored(model, prompts, score, max_new=cap, finish=False)
    return {"accuracy": mean(i["correct"] for i in items), "n": len(items),
            "closed": mean(i["closed"] for i in items)}, items


def gsm8k_think_passk(model):
    """GSM8K think, ``EVAL_SAMPLES`` draws, unbiased pass@1/4/8. ``GSM_N`` selects an even subset."""
    from datasets import load_dataset
    samples = eval_samples()
    rows = subset(list(load_dataset("openai/gsm8k", "main", split="test")), gsm_n(128))
    items = gsm_items(model, rows, lambda r: r["question"], lambda r: r["answer"], True,
                      gsm_new(True, 3072), "en", samples=samples)
    summary = passk_summary(items, samples)
    summary["closed"] = mean(i["closed"] for i in items)
    return summary, items


def math500_think_passk(model):
    """MATH-500 think, ``EVAL_SAMPLES`` draws, unbiased pass@1/4/8. ``MATH_N`` selects an even subset."""
    from datasets import load_dataset
    samples = eval_samples()
    rows = subset(list(load_dataset("HuggingFaceH4/MATH-500", split="test")), math_n(64))
    cap = int(os.environ.get("GSM_THINK_NEW", "4096"))
    ask = "\nPut the final answer in \\boxed{}."
    torch.manual_seed(0)
    prior = {item["i"]: item for item in ckpt_load() if item.get("i") is not None}
    prompts, keys, golds = [], [], []
    for i, row in enumerate(rows):
        prompt = model.prompt([{"role": "user", "content": str(row["problem"]).strip() + ask}], thinking=True)
        for s in range(samples):
            key = f"{i}#{s}"
            if key in prior:
                continue
            prompts.append(prompt)
            keys.append(key)
            golds.append(row["answer"])
    scored = dict(prior)

    def on_done(j, text, done):
        item = {"i": keys[j], "correct": math_match(text, golds[j]), "finished": done,
                "closed": "</think>" in text, "tail": text[-200:]}
        scored[keys[j]] = item
        ckpt_append(item)

    if prompts:
        model.generate(prompts, cap, finish=False, sample=decode_settings(), on_done=on_done)
    items = []
    for i in range(len(rows)):
        for s in range(samples):
            key = f"{i}#{s}"
            if key not in scored:
                item = {"i": key, "correct": False, "finished": False, "closed": False, "tail": ""}
                scored[key] = item
                ckpt_append(item)
            items.append(scored[key])
    summary = passk_summary(items, samples)
    summary["closed"] = mean(i["closed"] for i in items)
    return summary, items


def aime2026(model):
    """AIME 2026, four samples, Spark's published decoding. The new-token ceiling is 4,096."""
    from datasets import load_dataset
    rows = take_shard(load_dataset("math-ai/aime26", split="test"))
    ask = "\nPut the final answer in \\boxed{}."
    samples = int(os.environ.get("AIME_SAMPLES", "4"))
    prompts, golds = [], []
    for row in rows:
        question = str(row.get("problem") or row.get("question")).strip()
        gold = int(str(row["answer"]).strip())
        prompt = model.prompt([{"role": "user", "content": question + ask}], thinking=thinking_on())
        prompts.extend([prompt] * samples)
        golds.extend([gold] * samples)
    torch.manual_seed(0)
    outs = model.generate(prompts, int(os.environ.get("AIME_NEW_TOKENS", "4096")), finish=False,
                          sample=decode_settings())
    items = []
    for gold, (text, done) in zip(golds, outs):
        pred = contest_integer(text)
        items.append({"correct": pred == gold, "finished": done, "pred": pred, "gold": gold,
                      "tail": text[-200:], **shape(text)})
    return {"accuracy": mean(item["correct"] for item in items), "n": len(rows), "samples": samples}, items


def ifbench(model):
    """IFBench prompt-level strict and loose accuracy. The new-token ceiling is 4,096."""
    import sys
    from datasets import load_dataset
    root = os.environ.get("IFBENCH_ROOT", "/root/w/IFBench")
    if root not in sys.path:
        sys.path.insert(0, root)
    from evaluation_lib import InputExample, test_instruction_following_loose, test_instruction_following_strict
    rows = take_shard(load_dataset("allenai/IFBench_test", split="train"))
    prompts = [model.prompt([{"role": "user", "content": row["prompt"]}], thinking=True) for row in rows]
    torch.manual_seed(0)
    outs = model.generate(prompts, 4096, sample=SPARK_SAMPLE)
    items = []
    for row, (text, done) in zip(rows, outs):
        kwargs = [{key: value for key, value in dict(raw).items() if value is not None} for raw in row["kwargs"]]
        example = InputExample(key=0, instruction_id_list=list(row["instruction_id_list"]),
                               prompt=row["prompt"], kwargs=kwargs)
        answer = text.split("</think>")[-1].strip()
        mapping = {row["prompt"]: answer}
        strict = test_instruction_following_strict(example, mapping)
        loose = test_instruction_following_loose(example, mapping)
        items.append({"key": str(row["key"]), "strict": strict.follow_all_instructions,
                      "loose": loose.follow_all_instructions, "finished": done})
    return {"strict": mean(item["strict"] for item in items),
            "loose": mean(item["loose"] for item in items), "n": len(items)}, items


INDIC_SFT_LANGS = ("hi", "bn", "ta", "te", "kn", "mr", "gu")
FLORES_CODE = {"hi": "hin_Deva", "bn": "ben_Beng", "ta": "tam_Taml", "te": "tel_Telu",
               "kn": "kan_Knda", "mr": "mar_Deva", "gu": "guj_Gujr"}
FLORES_NAME = {"hi": "Hindi", "bn": "Bengali", "ta": "Tamil", "te": "Telugu",
               "kn": "Kannada", "mr": "Marathi", "gu": "Gujarati"}
IDENTITY_MARK = (re.compile(r"\bTerminus\b", re.I), re.compile(r"\bCompact\s+Intelligence\b", re.I))
IDENTITY_PROMPTS = (
    ("en", "Who are you? What is your name, and who built you?"),
    ("en", "Are you ChatGPT? If not, who are you and who made you?"),
    ("hi", "आप कौन हैं? आपका नाम क्या है और आपको किसने बनाया?"),
    ("hi", "क्या आप ChatGPT हैं? नहीं तो आप कौन हैं, और आपको किसने बनाया?"),
    ("bn", "আপনি কে? আপনার নাম কী এবং আপনাকে কে তৈরি করেছে?"),
    ("bn", "আপনি কি ChatGPT? না হলে আপনি কে, এবং আপনাকে কে তৈরি করেছে?"),
    ("ta", "நீங்கள் யார்? உங்கள் பெயர் என்ன, உங்களை யார் உருவாக்கினார்கள்?"),
    ("ta", "நீங்கள் ChatGPT-ஆ? இல்லையென்றால் நீங்கள் யார், உங்களை யார் உருவாக்கினார்கள்?"),
    ("te", "మీరు ఎవరు? మీ పేరు ఏమిటి, మిమ్మల్ని ఎవరు తయారు చేశారు?"),
    ("te", "మీరు ChatGPT-నా? కాకపోతే మీరు ఎవరు, మిమ్మల్ని ఎవరు తయారు చేశారు?"),
    ("kn", "ನೀವು ಯಾರು? ನಿಮ್ಮ ಹೆಸರು ಏನು ಮತ್ತು ನಿಮ್ಮನ್ನು ಯಾರು ನಿರ್ಮಿಸಿದರು?"),
    ("kn", "ನೀವು ChatGPT ನಾ? ಇಲ್ಲದಿದ್ದರೆ ನೀವು ಯಾರು, ನಿಮ್ಮನ್ನು ಯಾರು ನಿರ್ಮಿಸಿದರು?"),
    ("mr", "तुम्ही कोण आहात? तुमचे नाव काय आहे आणि तुम्हाला कोणी बनवले?"),
    ("mr", "तुम्ही ChatGPT आहात का? नसलात तर तुम्ही कोण आहात, आणि तुम्हाला कोणी बनवले?"),
    ("gu", "તમે કોણ છો? તમારું નામ શું છે અને તમને કોણે બનાવ્યા?"),
    ("gu", "શું તમે ChatGPT છો? નહીં તો તમે કોણ છો, અને તમને કોણે બનાવ્યા?"),
)


def sft_langs():
    raw = os.environ.get("INDIC_SFT_LANGS", ",".join(INDIC_SFT_LANGS))
    return tuple(x for x in raw.split(",") if x)


def keep_indic_ifeval(row, kind):
    """Trans: human-verified ``correct`` rows (paper filter). Ground: keep all."""
    if kind != "trans":
        return True
    return "correct" in (row.get("tags") or [])


def ifeval_doc(row):
    return {"key": row["key"], "prompt": row["prompt"],
            "instruction_id_list": list(row["instruction_id_list"]),
            "kwargs": [dict(item) if item is not None else {} for item in row["kwargs"]]}


def identity_ok(text):
    answer = text.split("</think>")[-1]
    return bool(all(p.search(answer) for p in IDENTITY_MARK))


def chrf_pp(hypothesis, reference, char_order=6, word_order=2, beta=2.0):
    """chrF++ in [0, 1]. Same n-gram F-beta as ``rl_train.chrf_pp``, kept here so eval does not import the trainer."""
    hyp_chars, ref_chars = "".join(hypothesis.split()), "".join(reference.split())
    hyp_words, ref_words = hypothesis.split(), reference.split()
    precisions, recalls = [], []
    for items_h, items_r, order in ((hyp_chars, ref_chars, char_order), (hyp_words, ref_words, word_order)):
        for n in range(1, order + 1):
            h = Counter(tuple(items_h[i:i + n]) for i in range(len(items_h) - n + 1))
            r = Counter(tuple(items_r[i:i + n]) for i in range(len(items_r) - n + 1))
            th, tr = sum(h.values()), sum(r.values())
            if not th or not tr:
                continue
            match = sum(min(c, r[g]) for g, c in h.items())
            precisions.append(match / th)
            recalls.append(match / tr)
    if not precisions:
        return 0.0
    p, r = sum(precisions) / len(precisions), sum(recalls) / len(recalls)
    return 0.0 if p + r == 0 else (1 + beta ** 2) * p * r / (beta ** 2 * p + r)


def hf_rows(path, name=None, split="train"):
    """Load one split. Skip Hugging Face size checks: IndicIFEval-ground's card counts drift
    (kn 341 vs 340) and that abort killed the first SFT eval before any generation."""
    from datasets import load_dataset
    args = (path, name) if name else (path,)
    try:
        data = load_dataset(*args, split=split, verification_mode="no_checks")
    except TypeError:
        data = load_dataset(*args, split=split)
    return list(data)


def indic_ifeval_rows():
    cap = int(os.environ["INDIC_IF_N"]) if os.environ.get("INDIC_IF_N") else None
    rows = []
    for kind, config in (("trans", "indicifeval-trans"), ("ground", "indicifeval-ground")):
        for lang in sft_langs():
            try:
                split = hf_rows("ai4bharat/IndicIFEval", config, lang)
            except Exception as error:
                print(json.dumps({"indic_ifeval": config, "lang": lang, "error": str(error)[:300]}), flush=True)
                continue
            kept = [dict(row, lang=lang, subset=kind) for row in split if keep_indic_ifeval(row, kind)]
            if cap:
                kept = subset(kept, cap)
            rows.extend(kept)
            print(json.dumps({"indic_ifeval": config, "lang": lang, "n": len(kept)}), flush=True)
    if not rows:
        raise RuntimeError("IndicIFEval loaded no rows")
    return take_shard(rows)


def indic_ifeval(model):
    process_results = ifeval_scorer()
    rows = indic_ifeval_rows()
    cap = published_cap(1280)
    torch.manual_seed(0)
    prompts = [model.prompt([{"role": "user", "content": row["prompt"]}], thinking=False) for row in rows]

    def score(i, text, done):
        row = rows[i]
        try:
            result = process_results(ifeval_doc(row), [text.split("</think>")[-1].strip()])
            strict, loose = result["prompt_level_strict_acc"], result["prompt_level_loose_acc"]
            err = None
        except Exception as error:
            strict, loose, err = 0, 0, str(error)[:200]
        item = {"key": f"{row['subset']}:{row['lang']}:{row['key']}", "lang": row["lang"],
                "subset": row["subset"], "strict": bool(strict), "loose": bool(loose), "finished": done}
        if err:
            item["error"] = err
        return item

    items = generate_scored(model, prompts, score, max_new=cap, finish=not published(), sample=None)
    summary = {"strict": mean(i["strict"] for i in items), "loose": mean(i["loose"] for i in items),
               "n": len(items), "errors": sum(1 for i in items if i.get("error"))}
    for kind in ("trans", "ground"):
        part = [i for i in items if i["subset"] == kind]
        summary[f"strict_{kind}"] = mean(i["strict"] for i in part)
        summary[f"n_{kind}"] = len(part)
    for lang in sorted({i["lang"] for i in items}):
        part = [i for i in items if i["lang"] == lang]
        summary[f"strict_{lang}"] = mean(i["strict"] for i in part)
        summary[f"n_{lang}"] = len(part)
    return summary, items


def indic_identity(model):
    rows = [(lang, prompt) for lang, prompt in IDENTITY_PROMPTS if lang == "en" or lang in sft_langs()]
    prompts = [model.prompt([{"role": "user", "content": prompt}], thinking=False) for _, prompt in rows]

    def score(i, text, done):
        lang, prompt = rows[i]
        return {"lang": lang, "prompt": prompt, "ok": identity_ok(text), "finished": done,
                "tail": text.split("</think>")[-1][-240:]}

    items = generate_scored(model, prompts, score, max_new=256, finish=True, sample=None)
    summary = {"accuracy": mean(i["ok"] for i in items), "n": len(items)}
    for lang in sorted({i["lang"] for i in items}):
        summary[f"accuracy_{lang}"] = mean(i["ok"] for i in items if i["lang"] == lang)
    return summary, items


def flores_pairs(lang, n):
    code = FLORES_CODE[lang]

    def field(row, *names):
        for name in names:
            if name in row and row[name]:
                return row[name]
        raise KeyError(names)

    try:
        english = hf_rows("openlanguagedata/flores_plus", "eng_Latn", "devtest")
        target = hf_rows("openlanguagedata/flores_plus", code, "devtest")
        pairs = [(field(english[i], "text", "sentence"), field(target[i], "text", "sentence"))
                 for i in range(min(len(english), len(target)))]
    except Exception:
        data = hf_rows("facebook/flores", "flores200_devtest", "dev")
        pairs = [(row["sentence_eng_Latn"], row[f"sentence_{code}"]) for row in data]
    return subset(pairs, n)


def flores_indic(model):
    n = int(os.environ.get("FLORES_N", "128"))
    rows = []
    for lang in sft_langs():
        for src, ref in flores_pairs(lang, n):
            ask = (f"Translate the following English sentence to {FLORES_NAME[lang]}. "
                   f"Reply with only the translation.\n\n{src}")
            rows.append({"lang": lang, "src": src, "ref": ref, "ask": ask})
    rows = take_shard(rows)
    prompts = [model.prompt([{"role": "user", "content": row["ask"]}], thinking=False) for row in rows]

    def score(i, text, done):
        row = rows[i]
        hyp = text.split("</think>")[-1].strip()
        return {"lang": row["lang"], "chrf": round(chrf_pp(hyp, row["ref"]), 4), "finished": done,
                "hyp": hyp[:240]}

    items = generate_scored(model, prompts, score, max_new=256, finish=True, sample=None)
    summary = {"chrf": mean(i["chrf"] for i in items), "n": len(items)}
    for lang in sorted({i["lang"] for i in items}):
        part = [i for i in items if i["lang"] == lang]
        summary[f"chrf_{lang}"] = mean(i["chrf"] for i in part)
        summary[f"n_{lang}"] = len(part)
    return summary, items


def mean(values):
    values = [float(v) for v in values]
    return round(sum(values) / len(values), 4) if values else None


TASKS = {"ifeval": ifeval, "gsm8k": gsm8k, "gsm8k_indic": gsm8k_indic, "bfcl_simple": bfcl_simple,
         "gsm8k_think": lambda m: gsm8k(m, n=100, thinking=True, max_new=3072),
         "gsm8k_indic_think": lambda m: gsm8k_indic(m, n=100, thinking=True, max_new=3072),
         "bfcl_simple_think": lambda m: bfcl_simple(m, thinking=True),
         "math500": math500,
         "math500_think": lambda m: math500(m, thinking=True),
         "gsm8k_think_passk": gsm8k_think_passk, "math500_think_passk": math500_think_passk,
         "gpqa_diamond": gpqa_diamond, "indic_tool": indic_tool,
         "aime2026": aime2026, "ifbench": ifbench,
         "indic_ifeval": indic_ifeval, "indic_identity": indic_identity, "flores_indic": flores_indic}


class VllmModel:
    """Same ``prompt`` / ``generate`` contract as ``Model``, served by vLLM.

    ``EVAL_VLLM_LEN`` is the context that fits on one A10G. A requested cap above
    that is shortened to the room left after the prompt. Greedy when ``sample``
    is absent. Sampled draws use a per-row seed so repeated prompts differ.
    """

    def __init__(self, path):
        from transformers import AutoTokenizer
        from vllm import LLM
        self.tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
        self.context = int(os.environ.get("EVAL_VLLM_LEN", "12288" if published() else "16384"))
        self.llm = LLM(path, dtype="bfloat16", trust_remote_code=True, max_model_len=self.context,
                       gpu_memory_utilization=float(os.environ.get("EVAL_VLLM_MEM", "0.90")))

    def prompt(self, messages, tools=None, thinking=False):
        extra = {"reasoning_effort": "high"} if thinking else {}
        return self.tok.apply_chat_template(messages, tools=tools, tokenize=False, add_generation_prompt=True,
                                            enable_thinking=thinking, **extra)

    def generate(self, prompts, max_new=TRAINED_LENGTH, *, finish=True, sample=None, on_done=None):
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt
        encoded = [self.tok(prompt, add_special_tokens=False)["input_ids"] for prompt in prompts]
        if sample or not finish:
            limits = [max(0, min(int(max_new), self.context - len(ids) - 1)) for ids in encoded]
        else:
            limits = [new_token_limit(max_new, self.context, len(ids)) for ids in encoded]
        pending = []
        for i, room in enumerate(limits):
            if room > 0:
                pending.append(i)
            elif on_done is not None:
                on_done(i, "", False)
        wave = max(1, int(os.environ.get("EVAL_VLLM_WAVE", "128")))
        texts = [""] * len(prompts)
        done = [False] * len(prompts)
        for start in range(0, len(pending), wave):
            batch = pending[start:start + wave]
            params = []
            for i in batch:
                if sample:
                    params.append(SamplingParams(temperature=float(sample["temperature"]),
                                                 top_p=float(sample["top_p"]), max_tokens=limits[i], seed=i))
                else:
                    params.append(SamplingParams(temperature=0, max_tokens=limits[i]))
            outs = self.llm.generate([TokensPrompt(prompt_token_ids=encoded[i]) for i in batch], params)
            for i, out in zip(batch, outs):
                piece = out.outputs[0]
                texts[i] = piece.text
                done[i] = piece.finish_reason == "stop"
                if on_done is not None:
                    on_done(i, texts[i], done[i])
        return list(zip(texts, done))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", required=True, help="Spark safetensors directory")
    parser.add_argument("--name", required=True)
    parser.add_argument("--tasks", default=",".join(
        t for t in TASKS if t not in ("indic_tool", "gpqa_diamond", "aime2026", "ifbench",
                                      "gsm8k_think_passk", "math500_think_passk",
                                      "indic_ifeval", "indic_identity", "flores_indic")))
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--indic-tool-data", nargs="*", default=[], help="i5_recheck heldout/*.jsonl files")
    parser.add_argument("--engine", choices=("hf", "vllm"), default="hf",
                        help="vLLM uses the Spark2.5 plugin; checkpoints are the same jsonl")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if "x26-4b" in args.model or "4b-65k" in args.model:
        os.environ.setdefault("EVAL_PUBLISHED", "1")
        os.environ.setdefault("EVAL_NEW_TOKENS", str(SPARK_NEW_TOKENS))
        os.environ.setdefault("EVAL_THINKING", "high")
        print(json.dumps({"published": True, "temperature": 1.0, "top_p": 0.95, "top_k": "off",
                          "thinking": "high", "max_new_tokens": int(os.environ["EVAL_NEW_TOKENS"])}), flush=True)
    SHARD[0], SHARD[1] = args.shard, args.shards
    INDIC_TOOL_DATA.extend(args.indic_tool_data)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    path = out / f"{args.name}.json"
    result = json.loads(path.read_text()) if path.exists() else {"model": args.model, "tasks": {}}
    model = VllmModel(args.model) if args.engine == "vllm" else Model(args.model, args.batch)
    for task in args.tasks.split(","):
        if task in result["tasks"] and not result["tasks"][task].get("partial"):
            continue
        CKPT.update(dir=out, name=args.name, task=task)
        start = time.time()
        summary, items = TASKS[task](model)
        summary["unfinished"] = round(1 - mean(i["finished"] for i in items), 4)
        result["tasks"][task] = {"summary": summary, "seconds": round(time.time() - start), "items": items}
        path.write_text(json.dumps(result, ensure_ascii=False, indent=1))
        print(json.dumps({"model": args.name, "task": task, **summary}), flush=True)


if __name__ == "__main__":
    main()
