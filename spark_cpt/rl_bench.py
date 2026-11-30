"""Fetch the text of every scored benchmark test set for RL decontamination (``rl_curate --bench-text``).

One JSON line per benchmark row: {"texts": [every string in the row with at least MIN_WORDS words]}. The
sets are the ones ``chat_eval`` scores plus the AIME years and the code sets RL could leak into (FLORES
devtest from an ungated FLORES-200 mirror; FLORES+ and facebook/flores are gated). Files come
straight from the Hub (``huggingface_hub`` and ``pyarrow``; no ``datasets``), restricted to the test files
where a repo also holds training data. A set that fails to download is reported in fetched.json and
skipped; ``rl_curate`` copies that report into its manifest.

    rl_bench.py --out DIR
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

MIN_WORDS = 8
INDIC = ("hin_Deva", "ben_Beng", "tam_Taml", "tel_Telu", "kan_Knda", "mar_Deva", "guj_Gujr")
SETS = [
    ("ifeval", "google/IFEval", ["*.jsonl", "*.parquet"]),
    ("ifbench", "allenai/IFBench_test", ["*.jsonl", "*.parquet"]),
    ("gsm8k", "openai/gsm8k", ["main/test-*"]),
    ("math500", "HuggingFaceH4/MATH-500", ["test.jsonl", "*test*.parquet"]),
    ("aime24", "HuggingFaceH4/aime_2024", ["*.jsonl", "*.parquet"]),
    ("aime25", "math-ai/aime25", ["*.jsonl", "*.parquet"]),
    ("aime26", "math-ai/aime26", ["*.jsonl", "*.parquet"]),
    ("gpqa_diamond", "hendrydong/gpqa_diamond_mc", ["*.jsonl", "*.parquet"]),
    ("humaneval", "openai/openai_humaneval", ["*test*"]),
    ("mbpp", "google-research-datasets/mbpp", ["full/test-*"]),
    ("flores", "crystina-z/flores200", ["all/devtest-*"], [f"sentence_{c}" for c in ("eng_Latn",) + INDIC]),
    ("indic_ifeval", "ai4bharat/IndicIFEval", ["*.jsonl", "*.parquet", "*.json"]),
    ("bfcl_simple", "gorilla-llm/Berkeley-Function-Calling-Leaderboard", ["BFCL_v3_simple.json"]),
]


def strings(value):
    if isinstance(value, str):
        if len(value.split()) >= MIN_WORDS:
            yield value
    elif isinstance(value, dict):
        for v in value.values():
            yield from strings(v)
    elif isinstance(value, (list, tuple)):
        for v in value:
            yield from strings(v)


def rows_of(path):
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq
        yield from pq.read_table(path).to_pylist()
        return
    text = path.read_text()
    try:
        data = json.loads(text)
        yield from (data if isinstance(data, list) else [data])
    except json.JSONDecodeError:
        for line in text.splitlines():
            if line.strip():
                yield json.loads(line)


def write(path, files, columns=None):
    n = 0
    with open(path, "w") as sink:
        for file in files:
            for row in rows_of(file):
                texts = list(strings({k: row.get(k) for k in columns} if columns else row))
                if texts:
                    sink.write(json.dumps({"texts": texts}, ensure_ascii=False) + "\n")
                    n += 1
    return n


def fetch(out):
    from huggingface_hub import snapshot_download
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    report = {}
    for name, repo, patterns, *columns in SETS:
        try:
            root = Path(snapshot_download(repo, repo_type="dataset", allow_patterns=patterns))
            files = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix in (".parquet", ".jsonl", ".json"))
            if not files:
                raise FileNotFoundError(f"no files match {patterns}")
            report[name] = {"repo": repo, "files": len(files),
                            "rows": write(out / f"{name}.jsonl", files, columns[0] if columns else None)}
        except Exception as error:
            report[name] = {"repo": repo, "error": f"{type(error).__name__}: {str(error)[:300]}"}
        print(json.dumps({name: report[name]}), flush=True)
    (out / "fetched.json").write_text(json.dumps(report, indent=1))
    return report


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    fetch(p.parse_args(argv).out)


if __name__ == "__main__":
    main()
