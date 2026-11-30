"""Bodhan translation worker using SGLang server (MI300X).

Starts sglang server in-process background, then batches via OpenAI-compatible HTTP.
Same shard/ledger/resume semantics as translate_worker.py.
"""
import argparse
import glob
import json
import os
import subprocess
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

PROMPT_TMPL = "Translate the following text into {lang}:\n\n{text}"


def load_pending(lang_dir, stride=1, offset=0):
    docs = []
    for idx, path in enumerate(sorted(glob.glob(os.path.join(lang_dir, "shard_*.jsonl")))):
        if idx % stride != offset:
            continue
        with open(path, encoding="utf-8") as f:
            for line in f:
                docs.append(json.loads(line))
    return docs


def start_server(model, quant, max_len, port):
    env = dict(os.environ)
    env["SGLANG_USE_AITER"] = "0"
    cmd = ["python3", "-m", "sglang.launch_server",
           "--model-path", model,
           "--quantization", quant,
           "--attention-backend", "triton",
           "--context-length", str(max_len),
           "--max-running-requests", "256",
           "--mem-fraction-static", "0.90",
           "--host", "127.0.0.1", "--port", str(port)]
    proc = subprocess.Popen(cmd, env=env)
    url = f"http://127.0.0.1:{port}/v1/models"
    for _ in range(240):
        try:
            with urllib.request.urlopen(url, timeout=5) as r:
                if b"indic-translate" in r.read() or b"model" in r.read():
                    print("server ready", flush=True)
                    return proc
        except Exception:
            pass
        if proc.poll() is not None:
            raise RuntimeError("sglang server died; see ~/sglang_server.log")
        time.sleep(10)
    raise RuntimeError("sglang server did not become ready in 40 min")


def chat_batch(base_url, model, convs, stop_strings):
    req = urllib.request.Request(
        base_url + "/v1/chat/completions",
        data=json.dumps({"model": model, "messages": convs[0], "temperature": 0,
                         "max_tokens": 2048, "stop": stop_strings}).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        out = json.load(r)
    return out["choices"][0]["message"]["content"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--model", default="bodhan-ai/indic-translate")
    ap.add_argument("--quant", default="fp8")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard-stride", type=int, default=1)
    ap.add_argument("--shard-offset", type=int, default=0)
    ap.add_argument("--port", type=int, default=30000)
    args = ap.parse_args()

    server = start_server(args.model, args.quant, 32768, args.port)
    base = f"http://127.0.0.1:{args.port}"

    lang_dirs = sorted(d for d in glob.glob(os.path.join(args.data_root, "*"))
                       if os.path.isdir(d))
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
        pending.sort(key=lambda d: len(d["question"]))

        t_start = time.time()
        done_tokens = done_docs = 0
        TOKEN_BUDGET = 65536
        i = 0
        while i < len(pending):
            batch, toks = [], 0
            while i < len(pending):
                q_len = len(pending[i]["question"]) // 3 + 80
                if batch and toks + q_len > TOKEN_BUDGET:
                    break
                batch.append(pending[i]); toks += q_len; i += 1
            for d in batch:
                msgs = [{"role": "user", "content": PROMPT_TMPL.format(
                    lang=d["tgt_name"], text=d["question"])}]
                text = chat_batch(base, "indic-translate", msgs, ["<turn|>"])
                rec = {"id": d["id"], "tgt": d["tgt"], "translation": text.strip(),
                       "gold": d.get("gold"), "status": "ok"}
                with open(out_path + ".tmp", "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                ledger[d["id"]] = {"status": "ok"}
                done_docs += 1
                done_tokens += len(text) // 4
            tmp = ledger_path + ".tmp"
            with open(tmp, "w") as f:
                json.dump(ledger, f)
            os.replace(tmp, ledger_path)
            print(f"[{lang}] done={done_docs} | {done_tokens / max(time.time() - t_start, 1e-9):.0f} tok/s",
                  flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
