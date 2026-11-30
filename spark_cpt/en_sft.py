"""English SFT records from Hugging Face, in the record format ``sft_render`` reads.

Every source is an open-weight-teacher set already cleared in DATA_PLAN (teacher named on
the card or per row); ``Nemotron-SFT-SWE-v3`` is not used because its card names no
teacher. Records keep English text, reasoning and tool calls as they are; English-only
constraints (word counts, casing) stay, since the answer is English. Rows whose origin is
an evaluated benchmark, test splits, unresolved SWE trajectories and rows longer than the
32K render cap are skipped; agent and SWE trajectories over the cap are cut after the last
assistant turn that fits instead.

Each source has a quota in estimated rendered tokens (characters / 4 over every turn,
tool definition and reasoning). Files are read from their end, in byte ranges (JSONL)
or whole parquet files (row groups for files over 1GB) over HTTP, so the English rows do not repeat the prompts the
Indic translation fleet took from the start of the same files, and no 38GB file is
downloaded whole. A source stops scheduling ranges once its measured yield covers the
quota. Output: ``<out>/<source>-<unit>.jsonl`` and ``<out>/SUMMARY.json``.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import re

from spark_cpt.i5_shards import EXCLUDED_ORIGINS, MODE_TAG, THINK

RANGE_BYTES = 256 << 20
MAX_CHARS = 4 * 32000
# Agent and SWE trajectories over the cap are cut after an assistant turn; tool output and
# code tokenize denser than prose, so the cut leaves room under 32,768 tokens.
TRUNCATE_CHARS = 100_000
TRUNCATED = ("agentic", "swe")

# name: (repo, file prefixes, quota in millions of estimated rendered tokens, kind, category)
SOURCES = {
    "en_agent2tc": ("nvidia/Nemotron-SFT-Agentic-v2", ["data/tool_calling.jsonl"], 1200, "messages", "agentic"),
    "en_agent2cs": ("nvidia/Nemotron-SFT-Agentic-v2", ["data/interactive_agent.jsonl"], 600, "messages", "agentic"),
    "en_agent2search": ("nvidia/Nemotron-SFT-Agentic-v2", ["data/search.jsonl"], 150, "messages", "agentic"),
    "en_agent4tc": ("nvidia/Nemotron-SFT-Agentic-v4", ["data/tool_calling.jsonl"], 500, "messages", "agentic"),
    "en_agent4ka": ("nvidia/Nemotron-SFT-Agentic-v4", ["data/knowledge_agent.jsonl"], 200, "messages", "agentic"),
    "en_agent1": ("nvidia/Nemotron-Agentic-v1", ["data/tool_calling.jsonl", "data/interactive_agent.jsonl"], 150,
                  "messages", "agentic"),
    "en_toucan": ("Agent-Ark/Toucan-1.5M", ["Kimi-K2/", "OSS/", "Qwen3/"], 400, "toucan", "agentic"),
    "en_smolagents": ("HuggingFaceTB/smoltalk2", ["SFT/smolagents_toolcalling_traces_think"], 20, "messages", "agentic"),
    "en_swe2": ("nvidia/Nemotron-SFT-SWE-v2", ["data/swe.jsonl"], 600, "messages", "swe"),
    "en_swe2agentless": ("nvidia/Nemotron-SFT-SWE-v2", ["data/agentless.jsonl"], 300, "messages", "swe"),
    "en_openswe": ("nvidia/Open-SWE-Traces", ["data/"], 600, "openswe", "swe"),
    "en_cp1py": ("nvidia/Nemotron-Competitive-Programming-v1", ["data/competitive_coding_python"], 700, "messages", "code"),
    "en_cp1cpp": ("nvidia/Nemotron-Competitive-Programming-v1", ["data/competitive_coding_cpp"], 400, "messages", "code"),
    "en_cp2": ("nvidia/Nemotron-SFT-Competitive-Programming-v2",
               ["data/competitive_programming_python_01"], 500, "messages", "code"),
    "en_cp2cpp": ("nvidia/Nemotron-SFT-Competitive-Programming-v2",
                  ["data/competitive_programming_cpp"], 400, "messages", "code"),
    "en_cp2tasks": ("nvidia/Nemotron-SFT-Competitive-Programming-v2", ["data/exercism.jsonl", "data/text_to_sql.jsonl"],
                    200, "messages", "code"),
    "en_math2high": ("nvidia/Nemotron-Math-v2", ["data/high.part_02.jsonl"], 1500, "messages", "math"),
    "en_math2med": ("nvidia/Nemotron-Math-v2", ["data/medium.jsonl"], 1500, "messages", "math"),
    "en_math2low": ("nvidia/Nemotron-Math-v2", ["data/low.jsonl"], 500, "messages", "math"),
    # v3 is the verified successor of Math-v2. DeepSeek-V3.2 and DeepSeek-V3.2-Speciale.
    "en_math3": ("nvidia/Nemotron-SFT-Math-v3", ["data/train.jsonl"], 3500, "messages", "math"),
    "en_sci2rqa": ("nvidia/Nemotron-SFT-Science-v2", ["rqa.jsonl"], 700, "messages", "stem"),
    "en_sci2so": ("nvidia/Nemotron-SFT-Science-v2", ["so.jsonl"], 700, "messages", "stem"),
    "en_sci2mcq": ("nvidia/Nemotron-SFT-Science-v2", ["syn_mcq.jsonl"], 100, "messages", "stem"),
    "en_sci1": ("nvidia/Nemotron-Science-v1", ["data/RQA.jsonl", "data/MCQ.jsonl"], 500, "messages", "stem"),
    "en_osr2": ("nvidia/OpenScienceReasoning-2", ["train/"], 500, "osr2", "stem"),
    "en_ptstem": ("nvidia/Nemotron-Post-Training-Dataset-v1", ["data/stem-"], 1200, "answer_only", "stem_off"),
    "en_ptmath": ("nvidia/Nemotron-Post-Training-Dataset-v1", ["data/math-"], 700, "answer_only", "stem_off"),
    "en_ptcode": ("nvidia/Nemotron-Post-Training-Dataset-v1", ["data/code-"], 600, "answer_only", "stem_off"),
    # IF-Chat-v3 chat.jsonl ships with its WildChat prompts removed, so it is not a source.
    "en_if3": ("nvidia/Nemotron-SFT-Instruction-Following-Chat-v3", ["data/instruction_following.jsonl"], 800,
               "messages", "instruct"),
    "en_if2on": ("nvidia/Nemotron-SFT-Instruction-Following-Chat-v2", ["data/reasoning_on.jsonl"], 700, "messages",
                 "instruct"),
    "en_if2off": ("nvidia/Nemotron-SFT-Instruction-Following-Chat-v2", ["data/reasoning_off.jsonl"], 500, "messages",
                  "instruct"),
    "en_if1": ("nvidia/Nemotron-Instruction-Following-Chat-v1", ["data/chat_if.jsonl", "data/structured_outputs.jsonl"],
               700, "messages", "instruct"),
    "en_safety": ("nvidia/Nemotron-SFT-Safety-v2", ["data/train.jsonl"], 80, "messages", "safety"),
    "en_longtrans": ("nvidia/Nemotron-SFT-Long-Context-Transduction-v1", ["data/train.jsonl"], 300, "messages", "long"),
    "en_longalign": ("HuggingFaceTB/smoltalk2", ["SFT/LongAlign_64k_Qwen3_32B_yarn_131k_think"], 70, "messages", "long"),
}
OPEN_SWE_TEACHERS = re.compile(r"/(qwen|deepseek|minimax)", re.I)
SAFETY_TRANSLATED = re.compile(r"_[a-z]{2}$")


def origin_text(row):
    return " ".join(str(row.get(k, "")) for k in ("source", "dataset", "data_source", "hf_dataset_name"))


def tool_calls_of(message):
    calls = message.get("tool_calls") or []
    call = message.get("function_call")
    if not calls and call:
        calls = [{"type": "function", "function": call}]
    return [{"type": "function", "function": {"name": c["function"]["name"], "arguments": c["function"].get("arguments")}}
            for c in calls if c.get("function", {}).get("name")]


def turns_of(kind, row):
    """English turns in sft_render's record format, or None when the row is unusable."""
    if kind == "osr2":
        match = THINK.search(row.get("output") or "")
        if not match or not row.get("input"):
            return None
        return [{"role": "user", "content": row["input"]},
                {"role": "assistant", "content": THINK.sub("", row["output"], count=1).strip(),
                 "think": match.group(1).strip()}]
    messages = row.get("messages")
    if isinstance(messages, str):
        messages = json.loads(messages)
    if not messages:
        return None
    turns = []
    for m in messages:
        role, content = m.get("role"), m.get("content")
        if role in ("function", "tool"):
            turns.append({"role": "tool", "content": content if isinstance(content, str) else json.dumps(content)})
            continue
        if role == "system":
            if content:
                turns.append({"role": "system", "content": content})
            continue
        if role not in ("user", "assistant") or (content is not None and not isinstance(content, str)):
            return None
        content = content or ""
        if role == "user":
            if not content.strip():
                return None
            if kind == "toucan" and turns and turns[-1]["role"] == "user":
                turns[-1]["content"] += "\n\n" + content
                continue
            turns.append({"role": "user", "content": MODE_TAG.sub("", content)})
            continue
        turn = {"role": "assistant", "content": content}
        if isinstance(m.get("reasoning_content"), str) and m["reasoning_content"].strip():
            turn["think"] = m["reasoning_content"].strip()
        match = THINK.search(content)
        if match:
            if match.group(1).strip():
                turn["think"] = match.group(1).strip()
            turn["content"] = THINK.sub("", content, count=1).strip()
        calls = tool_calls_of(m)
        if calls:
            turn["tool_calls"] = calls
        if kind == "answer_only":
            turn.pop("think", None)
        if turns and turns[-1]["role"] == "assistant" and not turn.get("think") and not calls:
            # A content-only follow-up to a tool-calling turn (Toucan splits them) joins it.
            turns[-1]["content"] = (turns[-1]["content"] + "\n\n" + turn["content"]).strip()
            continue
        if turns and turns[-1]["role"] == "assistant" and calls and not turns[-1].get("tool_calls"):
            turns[-1]["tool_calls"] = calls
            turns[-1]["content"] = (turns[-1]["content"] + "\n\n" + turn["content"]).strip()
            continue
        turns.append(turn)
    if not any(t["role"] == "assistant" for t in turns) or not any(t["role"] == "user" for t in turns):
        return None
    return turns


def accept(name, kind, row):
    if EXCLUDED_ORIGINS.search(origin_text(row)) or str(row.get("split", "")) == "test":
        return False
    if kind == "openswe" and str(row.get("resolved")) not in ("1", "True", "true"):
        return False
    if name == "en_safety" and (row.get("translation_languages") or SAFETY_TRANSLATED.search(str(row.get("uuid", "")))):
        return False
    if kind == "answer_only" and str(row.get("generator", "")).startswith(("Llama", "llama")):
        return False
    return True


def tools_of(row):
    """OpenAI-style ``{"type": "function", "function": {...}}`` tools; the template reads ``tool.function``."""
    tools = row.get("tools") or row.get("available_tools")
    try:
        if isinstance(tools, str):
            tools = json.loads(tools) if tools.strip() else None
        tools = [json.loads(t) if isinstance(t, str) else t for t in tools or []]
    except json.JSONDecodeError:
        return None
    tools = [t if "function" in t else {"type": "function", "function": t}
             for t in tools if isinstance(t, dict) and (t.get("function") or t).get("name")]
    return tools or None


def size_of(turns, tools):
    return sum(len(t.get("content") or "") + len(t.get("think") or "") + len(json.dumps(t.get("tool_calls") or ""))
               for t in turns) + len(json.dumps(tools or ""))


def truncate(turns, tools, limit=TRUNCATE_CHARS):
    """Longest prefix ending in an assistant turn that fits, with at least two assistant turns."""
    budget = limit - len(json.dumps(tools or ""))
    used, end, answers = 0, None, 0
    for i, turn in enumerate(turns):
        used += size_of([turn], None)
        if used > budget:
            break
        if turn["role"] == "assistant":
            end, answers = i + 1, answers + 1
    return turns[:end] if end and answers >= 2 else None


def rows_in(task):
    from huggingface_hub import HfFileSystem
    repo, path, start, end = task["repo"], task["path"], task["start"], task["end"]
    fs = HfFileSystem()
    full = f"datasets/{repo}/{path}"
    if path.endswith(".parquet"):
        import pyarrow.parquet as pq
        with fs.open(full, "rb", block_size=32 << 20) as stream:
            groups = [task["group"]] if "group" in task else None
            for batch in pq.ParquetFile(stream).iter_batches(batch_size=512, row_groups=groups):
                yield from batch.to_pylist()
        return
    with fs.open(full, "rb", block_size=8 << 20) as stream:
        stream.seek(start)
        if start:
            stream.readline()
        while stream.tell() <= end:
            line = stream.readline()
            if not line:
                break
            if line.strip():
                yield json.loads(line)


def convert(task):
    name = task["name"]; _, _, _, kind, category = SOURCES[name]
    out = Path(task["out"]) / f"{name}-{task['unit']:05d}.jsonl"
    records = tokens = seen_rows = cut = 0
    with open(out.with_suffix(".tmp"), "w") as stream:
        for row in rows_in(task):
            seen_rows += 1
            if not accept(name, kind, row):
                continue
            turns = turns_of(kind, row)
            if not turns:
                continue
            tools = tools_of(row)
            size = size_of(turns, tools)
            if size > MAX_CHARS and category in TRUNCATED:
                turns = truncate(turns, tools)
                if not turns:
                    continue
                size, cut = size_of(turns, tools), cut + 1
            if size > MAX_CHARS:
                continue
            key = json.dumps([t.get("content") for t in turns if t["role"] == "user"])
            rid = f"{name}-{hashlib.sha256(key.encode()).hexdigest()[:16]}-{task['unit']}-{seen_rows}"
            stream.write(json.dumps({"id": rid, "lang": "en", "source": name, "turns": turns}
                                    | ({"tools": tools} if tools else {}), ensure_ascii=False) + "\n")
            records += 1; tokens += size / 4
    out.with_suffix(".tmp").rename(out)
    return {"name": name, "unit": task["unit"], "records": records, "tokens": tokens, "rows": seen_rows,
            "truncated": cut}


def tasks_for(name, out):
    """Units of one source, last bytes first."""
    from huggingface_hub import HfApi
    repo, prefixes, _, kind, _ = SOURCES[name]
    files = [(f.path, f.size) for f in HfApi().list_repo_tree(repo, repo_type="dataset", recursive=True)
             if getattr(f, "size", None) and f.path.endswith((".jsonl", ".parquet"))
             and any(f.path.startswith(p) for p in prefixes)]
    if kind == "openswe":
        files = [f for f in files if OPEN_SWE_TEACHERS.search(f[0])]
    units = []
    for path, size in sorted(files, reverse=True):
        if path.endswith(".parquet") and size > 4 * RANGE_BYTES:
            import pyarrow.parquet as pq
            from huggingface_hub import HfFileSystem
            with HfFileSystem().open(f"datasets/{repo}/{path}", "rb") as stream:
                groups = pq.ParquetFile(stream).metadata.num_row_groups
            units += [(path, 0, size, {"group": g}) for g in reversed(range(groups))]
        elif path.endswith(".parquet"):
            units.append((path, 0, size, {}))
        else:
            units += [(path, s, min(size, s + RANGE_BYTES), {}) for s in reversed(range(0, size, RANGE_BYTES))]
    return [{"name": name, "repo": repo, "path": p, "start": s, "end": e, "unit": u, "out": str(out)} | extra
            for u, (p, s, e, extra) in enumerate(units)]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", required=True)
    parser.add_argument("--sources", default=",".join(SOURCES))
    parser.add_argument("--scale", type=float, default=1.0, help="multiply every quota")
    parser.add_argument("--processes", type=int, default=48)
    args = parser.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    summary_path = out / "SUMMARY.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    names = [n for n in args.sources.split(",") if n not in summary]
    with ProcessPoolExecutor(args.processes) as pool:
        queues = {}
        for name in names:
            queues[name] = {"todo": tasks_for(name, out), "quota": SOURCES[name][2] * 1e6 * args.scale,
                            "done": 0.0, "finished": 0, "records": 0, "pending": []}
            print(json.dumps({"source": name, "units": len(queues[name]["todo"])}), flush=True)
        while any(q["todo"] or q["pending"] for q in queues.values()):
            for name, q in queues.items():
                per_unit = q["done"] / q["finished"] if q["finished"] else None
                while q["todo"] and len(q["pending"]) < (8 if per_unit else 2) and \
                        q["done"] + len(q["pending"]) * (per_unit or 0) < q["quota"]:
                    q["pending"].append(pool.submit(convert, q["todo"].pop(0)))
                if q["done"] >= q["quota"] and not q["pending"]:
                    q["todo"] = []
            for name, q in queues.items():
                ready = [f for f in q["pending"] if f.done()]
                for future in ready:
                    q["pending"].remove(future); result = future.result()
                    q["done"] += result["tokens"]; q["finished"] += 1; q["records"] += result["records"]
                    print(json.dumps({k: round(v) if isinstance(v, float) else v for k, v in result.items()}
                                     | {"total_m": round(q["done"] / 1e6, 1)}), flush=True)
                if not q["todo"] and not q["pending"] and name not in summary:
                    summary[name] = {"records": q["records"], "tokens_m": round(q["done"] / 1e6, 1),
                                     "quota_m": round(q["quota"] / 1e6, 1), "category": SOURCES[name][4]}
                    summary_path.write_text(json.dumps(summary, indent=1))
            import time
            time.sleep(1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
