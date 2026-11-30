"""English-to-Indic translation bake-off: Bodhan indic-translate against Dhir 5B MoE.

`prepare` (CPU) writes one input file: Belebele FLORES paragraphs with their
human references for hi, bn, ta, te, kn, mr, gu, and Cascade-2 STEM questions
and answers (LaTeX, numbers, Markdown) that stand in for SFT translation.

`run` (one GPU) loads one model in vLLM with FP8 weights, translates every item
greedily, and records output tokens per second over the whole batch. Dhir ships
custom code that matches Qwen3-MoE, so vLLM serves it as Qwen3MoeForCausalLM
after a greedy-output check against the reference Transformers implementation.

`score` (CPU) reports chrF++ on references and, on STEM items, the share that
keeps every math span, number and code fence, has at least 60% target-script
letters outside math, and a sane length ratio.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import time

LANGS = {"hi": ("hin_Deva", "Hindi", (0x0900, 0x097F)), "bn": ("ben_Beng", "Bengali", (0x0980, 0x09FF)),
         "ta": ("tam_Taml", "Tamil", (0x0B80, 0x0BFF)), "te": ("tel_Telu", "Telugu", (0x0C00, 0x0C7F)),
         "kn": ("kan_Knda", "Kannada", (0x0C80, 0x0CFF)), "mr": ("mar_Deva", "Marathi", (0x0900, 0x097F)),
         "gu": ("guj_Gujr", "Gujarati", (0x0A80, 0x0AFF))}
MODELS = {"bodhan": "bodhan-ai/indic-translate", "dhir": "zenteiq-ai/Dhir-5B-A1.7B"}
MATH = re.compile(r"\$\$.*?\$\$|\$[^$]+\$|\\\(.*?\\\)|\\\[.*?\\\]|\\boxed\{", re.S)
FENCE = re.compile(r"```")
DIGITS = {ord(c): str(i) for lo in (0x0966, 0x09E6, 0x0AE6, 0x0BE6, 0x0C66, 0x0CE6)
          for i, c in enumerate(chr(lo + k) for k in range(10))}


def prepare(args):
    import pyarrow.parquet as pq
    root = Path(args.belebele)
    english = {}
    for row in pq.read_table(root / "eng_Latn/test/0.parquet").to_pylist():
        english.setdefault(row["link"], row["flores_passage"])
    out = Path(args.output).open("w")
    for lang, (code, _, _) in LANGS.items():
        seen = set()
        for row in pq.read_table(root / f"{code}/test/0.parquet").to_pylist():
            if row["link"] in seen or row["link"] not in english:
                continue
            seen.add(row["link"])
            out.write(json.dumps({"id": f"flores-{lang}-{len(seen)}", "lang": lang, "kind": "reference",
                                  "text": english[row["link"]], "ref": row["flores_passage"]},
                                 ensure_ascii=False) + "\n")
        rows = [json.loads(l) for l in Path(args.cascade, f"{code}.jsonl").read_text().splitlines()[:args.stem]]
        for row in rows:
            for part in ("question", "answer"):
                out.write(json.dumps({"id": f"stem-{lang}-{row['id']}-{part}", "lang": lang, "kind": "stem",
                                      "text": row[part]}, ensure_ascii=False) + "\n")


def prompt(model, item):
    name = LANGS[item["lang"]][1]
    if model == "bodhan":
        return [{"role": "user", "content": f"Translate the following text into {name}:\n\n{item['text']}"}]
    return [{"role": "user", "content":
             f"Translate the following text into {name}. Keep every math expression, LaTeX command, number, "
             f"code block and Markdown mark exactly as it is. Output only the translation.\n\n{item['text']}"}]


def run(args):
    from vllm import LLM, SamplingParams
    items = [json.loads(l) for l in Path(args.input).read_text().splitlines()]
    kwargs = dict(model=MODELS[args.model], quantization="fp8", max_model_len=8192,
                  gpu_memory_utilization=0.90, seed=0)
    if args.model == "dhir":
        kwargs["hf_overrides"] = {"architectures": ["Qwen3MoeForCausalLM"], "model_type": "qwen3_moe"}
    llm = LLM(**kwargs)
    stop = ["<turn|>"] if args.model == "bodhan" else None
    params = SamplingParams(temperature=0, max_tokens=4096, stop=stop)
    order = sorted(range(len(items)), key=lambda i: len(items[i]["text"]))
    start = time.time()
    outs = llm.chat([prompt(args.model, items[i]) for i in order], params, use_tqdm=False)
    seconds = time.time() - start
    tokens = 0
    with Path(args.output).open("w") as sink:
        for i, o in zip(order, outs):
            tokens += len(o.outputs[0].token_ids)
            sink.write(json.dumps(items[i] | {"model": args.model, "hyp": o.outputs[0].text.strip(),
                                              "finish": o.outputs[0].finish_reason}, ensure_ascii=False) + "\n")
    speed = {"model": args.model, "items": len(items), "seconds": round(seconds, 1), "output_tokens": tokens,
             "output_tok_per_s": round(tokens / seconds, 1)}
    Path(args.output).with_suffix(".speed.json").write_text(json.dumps(speed, indent=1))
    print(json.dumps(speed))


def parity(args):
    """Greedy continuations from vLLM (Qwen3-MoE path) and Transformers (Dhir's own code) must agree."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    texts = ["भारत की राजधानी", "The Constitution of India came into effect on",
             "தமிழ்நாட்டின் முக்கிய நகரங்கள்"]
    tok = AutoTokenizer.from_pretrained(MODELS["dhir"])
    model = AutoModelForCausalLM.from_pretrained(MODELS["dhir"], trust_remote_code=True,
                                                 dtype=torch.bfloat16, device_map="cuda")
    ref = [tok.decode(model.generate(**tok(t, return_tensors="pt").to("cuda"), max_new_tokens=24,
                                     do_sample=False)[0], skip_special_tokens=True) for t in texts]
    del model; torch.cuda.empty_cache()
    from vllm import LLM, SamplingParams
    llm = LLM(model=MODELS["dhir"], dtype="bfloat16", max_model_len=2048, gpu_memory_utilization=0.85,
              hf_overrides={"architectures": ["Qwen3MoeForCausalLM"], "model_type": "qwen3_moe"})
    got = [t + o.outputs[0].text for t, o in
           zip(texts, llm.generate(texts, SamplingParams(temperature=0, max_tokens=24)))]
    report = [{"prompt": t, "transformers": r, "vllm": g, "match": r.strip() == g.strip()}
              for t, r, g in zip(texts, ref, got)]
    print(json.dumps(report, ensure_ascii=False, indent=1))
    if not all(r["match"] for r in report):
        raise SystemExit("vLLM Qwen3-MoE path differs from Dhir's reference code")


def stem_ok(src, hyp, lang):
    lo, hi = LANGS[lang][2]
    if Counter(MATH.findall(src)) != Counter(MATH.findall(hyp)) or len(FENCE.findall(src)) != len(FENCE.findall(hyp)):
        return False
    if sorted(re.findall(r"\d+", src)) != sorted(re.findall(r"\d+", hyp.translate(DIGITS))):
        return False
    letters = [c for c in MATH.sub("", hyp) if c.isalpha()]
    if sum(lo <= ord(c) <= hi for c in letters) < 0.6 * max(1, len(letters)):
        return False
    return 0.6 <= len(hyp) / max(1, len(src)) <= 2.5


def score(args):
    from sacrebleu.metrics import CHRF
    chrf = CHRF(word_order=2)
    table = defaultdict(dict)
    for path in args.outputs:
        rows = [json.loads(l) for l in Path(path).read_text().splitlines()]
        model = rows[0]["model"]
        for lang in LANGS:
            refs = [r for r in rows if r["lang"] == lang and r["kind"] == "reference"]
            stem = [r for r in rows if r["lang"] == lang and r["kind"] == "stem"]
            table[lang][model] = {
                "chrf++": round(chrf.corpus_score([r["hyp"] for r in refs], [[r["ref"] for r in refs]]).score, 1),
                "stem_pass": round(100 * sum(stem_ok(r["text"], r["hyp"], lang) for r in stem) / max(1, len(stem)), 1),
                "truncated": sum(r["finish"] == "length" for r in rows if r["lang"] == lang)}
        speed = Path(path).with_suffix(".speed.json")
        if speed.exists():
            table["speed"][model] = json.loads(speed.read_text())["output_tok_per_s"]
    print(json.dumps(table, indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare"); p.add_argument("--belebele", required=True)
    p.add_argument("--cascade", required=True, help="directory of <code>.jsonl Cascade-2 records")
    p.add_argument("--stem", type=int, default=40); p.add_argument("--output", required=True)
    p = sub.add_parser("run"); p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--input", required=True); p.add_argument("--output", required=True)
    sub.add_parser("parity")
    p = sub.add_parser("score"); p.add_argument("outputs", nargs="+")
    args = parser.parse_args()
    {"prepare": prepare, "run": run, "parity": parity, "score": score}[args.cmd](args)


if __name__ == "__main__":
    main()
