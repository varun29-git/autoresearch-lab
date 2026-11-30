"""Nemotron-SFT-SWE-v3 parquet rows to the record format ``sft_render`` reads.

The dataset card names no teacher. This conversion exists because that set replaces
SWE-v2. Trajectories over the render cap are cut after the last assistant turn that
fits, the same rule as the other SWE sources.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from spark_cpt.en_sft import MAX_CHARS, size_of, truncate


def turns_of(messages):
    turns = []
    for message in messages:
        role = message.get("role")
        if role == "system":
            if message.get("content"):
                turns.append({"role": "system", "content": message["content"]})
            continue
        if role in ("tool", "function"):
            content = message.get("content")
            turns.append({"role": "tool", "content": content if isinstance(content, str) else json.dumps(content)})
            continue
        if role not in ("user", "assistant"):
            return None
        content = message.get("content") or ""
        if role == "user" and not str(content).strip():
            return None
        turn = {"role": role, "content": content if isinstance(content, str) else json.dumps(content)}
        if role != "assistant":
            turns.append(turn)
            continue
        reasoning = message.get("reasoning_content")
        if isinstance(reasoning, str) and reasoning.strip():
            turn["think"] = reasoning.strip()
        raw = message.get("tool_calls")
        if isinstance(raw, str):
            try:
                raw = json.loads(raw)
            except json.JSONDecodeError:
                return None
        calls = []
        for call in raw or []:
            function = (call or {}).get("function") or {}
            if function.get("name"):
                calls.append({"type": "function", "function": {"name": function["name"],
                                                               "arguments": function.get("arguments")}})
        if calls:
            turn["tool_calls"] = calls
        turns.append(turn)
    if not any(t["role"] == "assistant" for t in turns) or not any(t["role"] == "user" for t in turns):
        return None
    return turns


def convert_file(task):
    import pyarrow.parquet as pq
    src, dest = Path(task["src"]), Path(task["dest"])
    kept = cut = skipped = 0
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.with_suffix(".tmp").open("w") as out:
        for row in pq.ParquetFile(src).iter_batches(batch_size=64):
            for record in row.to_pylist():
                turns = turns_of(record["messages"])
                if not turns:
                    skipped += 1
                    continue
                if size_of(turns, None) > MAX_CHARS:
                    turns = truncate(turns, None)
                    if not turns or size_of(turns, None) > MAX_CHARS:
                        skipped += 1
                        continue
                    cut += 1
                out.write(json.dumps({"id": f"en_swe3-{record.get('uuid') or kept}", "lang": "en",
                                      "source": "en_swe3", "turns": turns}, ensure_ascii=False) + "\n")
                kept += 1
    dest.with_suffix(".tmp").replace(dest)
    return {"file": src.name, "kept": kept, "cut": cut, "skipped": skipped}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("src")
    parser.add_argument("dest")
    parser.add_argument("--processes", type=int, default=32)
    args = parser.parse_args()
    files = sorted(Path(args.src).glob("*.parquet"))
    tasks = [{"src": str(path), "dest": str(Path(args.dest) / f"en_swe3-{i:05d}.jsonl")}
             for i, path in enumerate(files)]
    with ProcessPoolExecutor(args.processes) as pool:
        for result in pool.map(convert_file, tasks):
            print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
