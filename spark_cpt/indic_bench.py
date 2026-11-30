"""Indic benchmark grid (MILU, ARC-Indic, Belebele, MMLU-Indic, MMLU-Pro-Indic, GSM8K-Indic).

Runs the unmodified scorers in ``Alternate direction/scripts`` so numbers stay comparable
with the stock Spark / Sarvam-1 grid in ``Alternate direction/results/evals``.

``fetch`` (machine with HF access) downloads the parquet conversions of every split the
scorers read. ``run`` (GPU host) serves those files in place of ``datasets.load_dataset``
and points the scorers at local checkpoints.
"""

from __future__ import annotations

import argparse
import importlib.machinery
import importlib.util
import json
import os
import sys
import time
import types
import urllib.request
from pathlib import Path

INDIC10 = ["hi", "bn", "ta", "te", "mr", "gu", "kn", "ml", "pa", "or"]
MILU = ["English", "Hindi", "Bengali", "Tamil", "Telugu", "Marathi", "Gujarati", "Kannada",
        "Malayalam", "Punjabi", "Odia"]
BELEBELE = ["eng_Latn", "hin_Deva", "ben_Beng", "tam_Taml", "tel_Telu", "mar_Deva", "guj_Gujr",
            "kan_Knda", "mal_Mlym", "pan_Guru", "ory_Orya"]
SEVEN = ["hi", "mr", "gu", "bn", "kn", "ta", "te"]


def specs():
    out = []
    for cfg in MILU:
        out += [("ai4bharat/MILU-1.5", cfg, "test"), ("ai4bharat/MILU-1.5", cfg, "validation")]
    for code in INDIC10 + ["en"]:
        out += [("sarvamai/mmlu-indic", code, "test"), ("sarvamai/mmlu-indic", code, "validation"),
                ("sarvamai/arc-challenge-indic", code, "test"),
                ("sarvamai/arc-challenge-indic", code, "validation"),
                ("sarvamai/gsm8k-indic", code, "test")]
    out += [("ai4bharat/indic-mmlu-pro", "default", "test")]
    out += [("facebook/belebele", cfg, "test") for cfg in BELEBELE]
    return out


def get(url, headers, attempts=5):
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as response:
                return response.read()
        except urllib.error.HTTPError:
            raise
        except OSError as error:
            if attempt == attempts - 1:
                raise
            print(f"retry {attempt + 1} {url}: {error}", flush=True)
            time.sleep(2 ** attempt)


def fetch(args):
    token = Path(os.path.expanduser("~/.cache/huggingface/token")).read_text().strip()
    headers = {"Authorization": f"Bearer {token}"}
    root = Path(args.root)
    for repo, config, split in specs():
        target = root / repo / config / split
        if (target / "_done").exists():
            continue
        api = f"https://huggingface.co/api/datasets/{repo}/parquet/{config}/{split}"
        try:
            urls = json.loads(get(api, headers))
        except urllib.error.HTTPError as error:
            print(f"missing {repo} {config} {split}: HTTP {error.code}", flush=True)
            continue
        target.mkdir(parents=True, exist_ok=True)
        for index, url in enumerate(urls):
            (target / f"{index}.parquet").write_bytes(get(url, headers))
        (target / "_done").touch()
        print(f"fetched {repo} {config} {split} ({len(urls)} files)", flush=True)


def local_loader(root):
    import pyarrow.parquet as pq

    def load_dataset(repo, config=None, split=None, **_):
        target = Path(root) / repo / (config or "default") / split
        files = sorted(target.glob("*.parquet"))
        if not files:
            raise FileNotFoundError(f"{repo} {config} {split}")
        rows = []
        for path in files:
            rows += pq.read_table(path).to_pylist()
        return rows

    return load_dataset


def import_scorer(path, root):
    fake = types.ModuleType("datasets")
    fake.__spec__ = importlib.machinery.ModuleSpec("datasets", None)
    fake.load_dataset = local_loader(root)
    sys.modules["datasets"] = fake
    spec = importlib.util.spec_from_file_location(Path(path).stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def gen_batch(module, batch):
    import torch

    def run(model, tok, prompts, chat, max_new=512):
        outs = []
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
        for i in range(0, len(prompts), batch):
            chunk = prompts[i:i + batch]
            if chat:
                ids_list = [tok.apply_chat_template([{"role": "user", "content": p}],
                                                    add_generation_prompt=True, reasoning_effort="low")
                            for p in chunk]
            else:
                ids_list = [tok.encode(p, add_special_tokens=False) for p in chunk]
            maxlen = max(len(x) for x in ids_list)
            input_ids = torch.full((len(ids_list), maxlen), pad_id, dtype=torch.long)
            attn = torch.zeros((len(ids_list), maxlen), dtype=torch.long)
            for j, ids in enumerate(ids_list):
                input_ids[j, maxlen - len(ids):] = torch.tensor(ids)
                attn[j, maxlen - len(ids):] = 1
            input_ids, attn = input_ids.to(module.device), attn.to(module.device)
            with torch.no_grad():
                out = model.generate(input_ids=input_ids, attention_mask=attn, max_new_tokens=max_new,
                                     do_sample=False, pad_token_id=pad_id)
            outs += [tok.decode(out[j][maxlen:], skip_special_tokens=True) for j in range(len(chunk))]
            print(f"  generated {min(i + batch, len(prompts))}/{len(prompts)}", flush=True)
        return outs

    return run


def run(args):
    os.makedirs(args.output, exist_ok=True)
    os.chdir(args.output)
    scripts = Path(args.scripts)
    if args.task == "gsm8k_indic":
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        module = import_scorer(scripts / "eval_indic_gsm8k.py", args.data)
        module.LANGS = SEVEN + ["en"] if args.seven else module.LANGS
        module.gen_batch = gen_batch(module, args.batch)
        tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(args.model, trust_remote_code=True,
                                                     dtype=torch.bfloat16).to(module.device).eval()
        result = module.run(model, tok, True)
        os.makedirs("results/evals", exist_ok=True)
        json.dump(result, open(f"results/evals/gsm8k_indic__{args.name}.json", "w"), indent=1)
        return
    module = import_scorer(scripts / "eval_indic_mcq.py", args.data)
    module.MODELS = {args.name: args.model}
    module.MODEL_TASKS = {args.name: args.task.split(",")}
    sys.argv = [sys.argv[0], args.task, args.name]
    module.main()


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--root", required=True)
    r = sub.add_parser("run")
    r.add_argument("--scripts", required=True, help="directory holding eval_indic_mcq.py / eval_indic_gsm8k.py")
    r.add_argument("--data", required=True, help="root written by fetch")
    r.add_argument("--model", required=True)
    r.add_argument("--name", required=True)
    r.add_argument("--task", required=True, help="comma list of MCQ tasks, or gsm8k_indic")
    r.add_argument("--output", required=True, help="results/evals is written under this directory")
    r.add_argument("--batch", type=int, default=32, help="GSM8K generation batch")
    r.add_argument("--seven", action="store_true", help="GSM8K: only the seven target languages and English")
    args = parser.parse_args()
    fetch(args) if args.command == "fetch" else run(args)


if __name__ == "__main__":
    main()
