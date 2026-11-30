"""Greedy generations from stock Spark and a transplanted checkpoint, side by side.

Base checkpoints get raw-text prompts; post-trained checkpoints get chat prompts
through each checkpoint's own chat template. Kept rows are bit-identical and
English text tokenizes identically, so English greedy outputs should match
unless a new (mean-initialized) row wins an argmax.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_PROMPTS = [
    ("en", "The capital of France is"),
    ("en", "Photosynthesis is the process by which"),
    ("en", "In machine learning, overfitting occurs when"),
    ("en", "The French Revolution began in 1789 when"),
    ("en", "Once upon a time, in a small village,"),
    ("en", "The theory of general relativity states that"),
    ("code", "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n"),
    ("code", "import numpy as np\n\n# Compute the mean of each row of a matrix\n"),
    ("code", "SELECT name, COUNT(*) AS orders\nFROM customers c\nJOIN orders o ON"),
    ("math", "Q: What is 17 * 23?\nA:"),
    ("math", "Solve for x: 2x + 3 = 11.\nSolution:"),
    ("math", "The derivative of x^2 sin(x) is"),
    ("hi", "भारत की राजधानी नई दिल्ली है। यह शहर"),
    ("mr", "महाराष्ट्राची राजधानी मुंबई आहे. हे शहर"),
    ("bn", "বাংলাদেশের রাজধানী ঢাকা। এই শহরটি"),
    ("gu", "ગુજરાતની રાજધાની ગાંધીનગર છે. આ શહેર"),
    ("ta", "தமிழ்நாட்டின் தலைநகரம் சென்னை. இந்த நகரம்"),
    ("te", "తెలంగాణ రాజధాని హైదరాబాద్. ఈ నగరం"),
    ("kn", "ಕರ್ನಾಟಕದ ರಾಜಧಾನಿ ಬೆಂಗಳೂರು. ಈ ನಗರ"),
    ("hi-latn", "Bharat ki rajdhani Nayi Dilli hai. Yeh shahar"),
]
CHAT_PROMPTS = [
    ("en", "Explain what a hash table is in two sentences."),
    ("code", "Write a Python function that checks whether a string is a palindrome."),
    ("math", "What is the derivative of x^3 * sin(x)? Show the steps briefly."),
    ("en", "Give me three tips for a job interview."),
    ("en", "Summarize the causes of World War I in three bullet points."),
    ("math", "A train travels 120 km in 1.5 hours. What is its average speed?"),
    ("en", "Write a haiku about the monsoon."),
    ("en", "What is the difference between TCP and UDP?"),
    ("hi", "भारत की राजधानी क्या है? एक वाक्य में उत्तर दें।"),
    ("mr", "पुण्याबद्दल दोन वाक्यांत माहिती द्या."),
    ("bn", "রবীন্দ্রনাথ ঠাকুর কে ছিলেন? সংক্ষেপে বলুন।"),
    ("gu", "ગુજરાતના બે પ્રખ્યાત તહેવારો કયા છે?"),
    ("ta", "திருக்குறள் எழுதியவர் யார்? ஒரு வாக்கியத்தில் பதில் சொல்லுங்கள்."),
    ("te", "హైదరాబాద్ గురించి రెండు వాక్యాల్లో చెప్పండి."),
    ("kn", "ಕನ್ನಡ ರಾಜ್ಯೋತ್ಸವ ಯಾವಾಗ ಆಚರಿಸಲಾಗುತ್ತದೆ?"),
    ("hi-latn", "Mujhe ek simple pasta recipe batao, short mein."),
]


def load(model_dir):
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir, trust_remote_code=True,
                                                 torch_dtype=torch.bfloat16).cuda().eval()
    return tokenizer, model


@torch.no_grad()
def generate(tokenizer, model, prompt, chat, max_new_tokens):
    if chat:
        text = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                             add_generation_prompt=True, enable_thinking=False)
        ids = tokenizer.encode(text, add_special_tokens=False)
    else:
        ids = [tokenizer.bos_token_id] + tokenizer.encode(prompt, add_special_tokens=False)
    tokens = torch.tensor([ids], device="cuda")
    out = model.generate(tokens, attention_mask=torch.ones_like(tokens), max_new_tokens=max_new_tokens,
                         do_sample=False, temperature=None, top_p=None, top_k=None,
                         eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id)
    new = out[0, len(ids):].tolist()
    return tokenizer.decode(new, skip_special_tokens=True), len(new)


def common_prefix(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stock", required=True)
    parser.add_argument("--transplanted", required=True)
    parser.add_argument("--chat", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    prompts = CHAT_PROMPTS if args.chat else BASE_PROMPTS
    results = {}
    for name, model_dir in (("stock", args.stock), ("transplanted", args.transplanted)):
        tokenizer, model = load(model_dir)
        results[name] = [generate(tokenizer, model, p, args.chat, args.max_new_tokens) for _, p in prompts]
        del model
        torch.cuda.empty_cache()
    rows = []
    for (kind, prompt), (a, na), (b, nb) in zip(prompts, results["stock"], results["transplanted"]):
        prefix = common_prefix(a, b)
        rows.append({"kind": kind, "prompt": prompt, "identical": a == b,
                     "common_prefix_chars": prefix, "stock_chars": len(a), "transplanted_chars": len(b),
                     "stock_tokens": na, "transplanted_tokens": nb, "stock": a, "transplanted": b})
    summary = {}
    for group in ("english", "indic"):
        chosen = [r for r in rows if (r["kind"] in ("en", "code", "math")) == (group == "english")]
        summary[group] = {"prompts": len(chosen), "identical": sum(r["identical"] for r in chosen),
                          "mean_common_prefix_share": round(sum(
                              r["common_prefix_chars"] / max(1, min(r["stock_chars"], r["transplanted_chars"]))
                              for r in chosen) / max(1, len(chosen)), 3)}
    Path(args.output).write_text(json.dumps({"chat": args.chat, "summary": summary, "rows": rows},
                                            indent=1, ensure_ascii=False))
    print(json.dumps(summary, indent=1))
    for r in rows:
        mark = "SAME" if r["identical"] else "DIFF"
        print(f"\n[{mark}] {r['kind']}: {r['prompt'][:70]!r}\n  stock:        {r['stock'][:300]!r}\n"
              f"  transplanted: {r['transplanted'][:300]!r}")


if __name__ == "__main__":
    main()
