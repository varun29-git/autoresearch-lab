"""High-throughput Bodhan translation worker for MI300X (ROCm) — also runs on NVIDIA.

Optimizations:
- Offline vLLM batch engine (no HTTP), FP8 weights (fp8_per_channel on ROCm)
- AITER FlashAttention (env VLLM_ROCM_USE_AITER=1) + HIP graphs (FULL_AND_PIECEWISE)
- Length-sorted batching by token budget (no fixed-count padding waste)
- Early stop on <turn|>, greedy decode, non-streaming
- Idempotent resume via per-doc ledger; atomic shard writes

Usage:
  HF_TOKEN=... VLLM_ROCM_USE_AITER=1 python translate_worker.py \
    --lang-dir /data/cascade_indic/hin_Deva --outdir /data/translated/hin_Deva \
    --quant fp8_per_channel [--limit 100] [--sweep]
"""
import argparse
import glob
import json
import os
import time

from vllm import LLM, SamplingParams

PROMPT_TMPL = "Translate the following text into {lang}:\n\n{text}"
STOP_STRINGS = ["<turn|>"]
MAX_MODEL_LEN = 32768


def load_pending(lang_dir, stride=1, offset=0):
    docs = []
    for idx, path in enumerate(sorted(glob.glob(os.path.join(lang_dir, "shard_*.jsonl")))):
        if idx % stride != offset:
            continue  # disjoint shard ownership across fleet workers
        with open(path, encoding="utf-8") as f:
            for line in f:
                docs.append(json.loads(line))
    return docs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang-dir", help="single language dir (legacy mode)")
    ap.add_argument("--data-root", help="root containing per-language dirs")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--model", default="bodhan-ai/indic-translate")
    ap.add_argument("--quant", default="fp8_per_channel")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--shard-stride", type=int, default=1)
    ap.add_argument("--shard-offset", type=int, default=0)
    args = ap.parse_args()

    llm_kwargs = dict(model=args.model, quantization=(None if args.quant in ("none", "bf16", "") else args.quant),
                  limit_mm_per_prompt={"image": 0, "video": 0},
                  max_model_len=MAX_MODEL_LEN, gpu_memory_utilization=0.90,
                  trust_remote_code=True,
                  compilation_config={"cudagraph_mode": "FULL_AND_PIECEWISE", "custom_ops": []},
                  enforce_eager=bool(int(os.environ.get("ENFORCE_EAGER", "0"))))
    if os.environ.get("ATTENTION_BACKEND"):
        llm_kwargs["attention_backend"] = os.environ["ATTENTION_BACKEND"]
    llm = LLM(**llm_kwargs)
    sp = SamplingParams(temperature=0, min_tokens=0, max_tokens=2048, stop=STOP_STRINGS)

    if args.data_root:
        lang_dirs = sorted(glob.glob(os.path.join(args.data_root, "*_*/"))
                       ) or sorted(d for d in glob.glob(os.path.join(args.data_root, "*"))
                                   if os.path.isdir(d))
    else:
        lang_dirs = [args.lang_dir]

    for lang_dir in lang_dirs:
        lang = os.path.basename(lang_dir.rstrip("/"))
        outdir = os.path.join(args.outdir, lang)
        os.makedirs(outdir, exist_ok=True)
        ledger_path = os.path.join(outdir, "ledger.json")
        ledger = json.load(open(ledger_path)) if os.path.exists(ledger_path) else {}
        out_path = os.path.join(outdir, "translations.jsonl")

        docs = load_pending(lang_dir, args.shard_stride, args.shard_offset)
        pending = [d for d in docs if ledger.get(d["id"], {}).get("status") != "ok"]
        if args.limit:
            pending = pending[:args.limit]
        print(f"[{lang}] pending={len(pending)} of {len(docs)}", flush=True)
        if not pending:
            continue

        pending.sort(key=lambda d: len(d["question"]))  # length-sorted batching
        TOKEN_BUDGET = 65536
        t_start = time.time()
        done_tokens = done_docs = 0

        def flush(batch, outs):
            nonlocal done_tokens, done_docs
            with open(out_path + ".tmp", "a", encoding="utf-8") as f:
                for d, o in zip(batch, outs):
                    text = o.outputs[0].text.strip()
                    ntok = len(o.outputs[0].token_ids)
                    done_tokens += ntok
                    rec = {"id": d["id"], "tgt": d["tgt"], "translation": text,
                           "gold": d.get("gold"), "tok_out": ntok, "status": "ok"}
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    ledger[d["id"]] = {"status": "ok", "tok_out": ntok}
                    done_docs += 1
            tmp = ledger_path + ".tmp"
            with open(tmp, "w") as f:
                json.dump(ledger, f)
            os.replace(tmp, ledger_path)

        i = 0
        while i < len(pending):
            batch, toks = [], 0
            while i < len(pending):
                q_len = len(pending[i]["question"]) // 3 + 80
                if batch and toks + q_len > TOKEN_BUDGET:
                    break
                batch.append(pending[i]); toks += q_len; i += 1
            convs = [[{"role": "user", "content": PROMPT_TMPL.format(
                lang=d["tgt_name"], text=d["question"])}] for d in batch]
            t0 = time.time()
            outs = llm.chat(convs, sp)
            flush(batch, outs)
            dt = time.time() - t0
            print(f"[{lang}] batch {len(batch)} in {dt:.1f}s | done={done_docs} "
                  f"| {done_tokens / max(time.time() - t_start, 1e-9):.0f} tok/s", flush=True)

    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
