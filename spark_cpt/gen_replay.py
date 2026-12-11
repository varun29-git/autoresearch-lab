"""Generate replay data by self-distilling the base model on train/validation splits.

The identity SFT needs a large in-distribution replay set so the KL term can
hold the model close to base on the domains that matter (GSM8K, MMLU-Pro,
MILU, MMLU, ARC).  We deliberately use train/validation splits, never the
benchmark test splits, so the replay does not contaminate the eval.

Usage:
    python -m spark_cpt.gen_replay \
        --model /data/antidoom_v3_20261208/base_model \
        --out /data/spark_rl_2026/replay/replay.jsonl \
        --per-domain 2000 --per-lang 250
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

LETTERS = "ABCDEFGHIJ"
LANG_NAMES = {
    "hi": "Hindi", "bn": "Bengali", "ta": "Tamil", "te": "Telugu",
    "mr": "Marathi", "gu": "Gujarati", "kn": "Kannada", "ml": "Malayalam",
}


def format_mcq(question: str, options: list[str]) -> str:
    lines = [str(question).strip(), ""]
    for idx, opt in enumerate(options):
        lines.append(f"{LETTERS[idx]}. {str(opt).strip()}")
    lines.append("")
    lines.append("Give the letter of the correct choice, and put that letter in \\boxed{}.")
    return "\n".join(lines)


def _shuffle(rows, seed=1701):
    rows = list(rows)
    random.Random(seed).shuffle(rows)
    return rows


def load_gsm8k(n: int) -> list[dict]:
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split="train")
    out = []
    for r in _shuffle(ds)[:n]:
        out.append({
            "domain": "gsm8k", "lang": "en",
            "prompt": str(r["question"]).strip()
            + "\nGive the final answer as a number on the last line.",
        })
    return out


def load_mmlu(n: int) -> list[dict]:
    from datasets import load_dataset
    ds = load_dataset("cais/mmlu", "all", split="auxiliary_train")
    out = []
    for r in _shuffle(ds)[:n]:
        opts = r["choices"]
        if isinstance(opts, str):
            try:
                opts = json.loads(opts.replace("'", '"'))
            except Exception:
                continue
        if not opts:
            continue
        out.append({"domain": "mmlu", "lang": "en",
                    "prompt": format_mcq(r["question"], opts)})
    return out


def load_mmlu_pro(n: int) -> list[dict]:
    from datasets import load_dataset
    ds = load_dataset("TIGER-Lab/MMLU-Pro", split="validation")
    out = []
    for r in _shuffle(ds)[:n]:
        opts = r["options"]
        if isinstance(opts, str):
            try:
                opts = json.loads(opts.replace("'", '"'))
            except Exception:
                continue
        if not opts:
            continue
        out.append({"domain": "mmlu_pro", "lang": "en",
                    "prompt": format_mcq(r["question"], opts)})
    return out


def load_milu(n_per_lang: int) -> list[dict]:
    from datasets import load_dataset
    out = []
    for lang, name in LANG_NAMES.items():
        try:
            ds = load_dataset("ai4bharat/MILU-1.5", name, split="validation")
        except Exception as exc:
            print(json.dumps({"warn": f"milu {lang}: {exc}"}), flush=True)
            continue
        for r in _shuffle(ds)[:n_per_lang]:
            opts = [r[f"option{k}"] for k in (1, 2, 3, 4) if r.get(f"option{k}") is not None]
            if not opts:
                continue
            out.append({"domain": "milu", "lang": lang,
                        "prompt": format_mcq(r["question"], opts)})
    return out


def load_arc(n: int) -> list[dict]:
    from datasets import load_dataset
    ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="train")
    out = []
    for r in _shuffle(ds)[:n]:
        opts = r["choices"]["text"]
        if not opts:
            continue
        out.append({"domain": "arc", "lang": "en",
                    "prompt": format_mcq(r["question"], opts)})
    return out


LOADERS = {
    "gsm8k": lambda n, per_lang: load_gsm8k(n),
    "mmlu": lambda n, per_lang: load_mmlu(n),
    "mmlu_pro": lambda n, per_lang: load_mmlu_pro(n),
    "milu": lambda n, per_lang: load_milu(per_lang),
    "arc": lambda n, per_lang: load_arc(n),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--domains", default="gsm8k,mmlu,mmlu_pro,milu,arc")
    ap.add_argument("--per-domain", type=int, default=2000)
    ap.add_argument("--per-lang", type=int, default=250)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--thinking", action="store_true",
                    help="render with enable_thinking=True and reasoning_effort=high")
    ap.add_argument("--gpu-mem", type=float, default=0.90)
    ap.add_argument("--max-model-len", type=int, default=8192)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    rows: list[dict] = []
    for dom in [d.strip() for d in args.domains.split(",") if d.strip()]:
        if dom not in LOADERS:
            print(json.dumps({"warn": f"unknown domain {dom}"}), flush=True)
            continue
        part = LOADERS[dom](args.per_domain, args.per_lang)
        print(json.dumps({"domain": dom, "rows": len(part)}), flush=True)
        rows.extend(part)

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    prompts = []
    for r in rows:
        msgs = [{"role": "user", "content": r["prompt"]}]
        kw = {"tokenize": False, "add_generation_prompt": True}
        if args.thinking:
            kw["enable_thinking"] = True
            kw["reasoning_effort"] = "high"
        else:
            kw["enable_thinking"] = False
        try:
            rendered = tok.apply_chat_template(msgs, **kw)
        except TypeError:
            kw.pop("enable_thinking", None)
            kw.pop("reasoning_effort", None)
            rendered = tok.apply_chat_template(msgs, **kw)
        prompts.append(rendered)

    llm = LLM(model=args.model, trust_remote_code=True, dtype="bfloat16",
              gpu_memory_utilization=args.gpu_mem,
              max_model_len=args.max_model_len, tensor_parallel_size=1)
    params = SamplingParams(temperature=args.temperature, top_p=args.top_p,
                            max_tokens=args.max_tokens, skip_special_tokens=False)
    outs = llm.generate(prompts, params, use_tqdm=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    kept = 0
    with out_path.open("w", encoding="utf-8") as handle:
        for r, o in zip(rows, outs):
            text = o.outputs[0].text.strip()
            if not text:
                continue
            rec = dict(r)
            rec["response"] = text
            rec["thinking"] = "high" if args.thinking else "off"
            rec["finish_reason"] = o.outputs[0].finish_reason
            rec["finished"] = o.outputs[0].finish_reason == 'stop'
            rec["response_token_ids"] = list(o.outputs[0].token_ids)
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
            kept += 1
    print(json.dumps({"done": True, "out": str(out_path), "rows": kept}), flush=True)


if __name__ == "__main__":
    main()
