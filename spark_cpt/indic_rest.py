"""Indic records that complete the 12.5B half, in the form ``sft_render`` reads.

Updesh for the seven training languages, Hindi Nemotron-SFT-Multilingual-v2,
Pralekha train, BPCC wiki and daily, human Aya, and indic-align Dolly-T and
OpenAssistant-T. Nepali and Sinhala are not included. Dev, test, IN22, the
indic-align Llama and WikiHow subsets, and romanized ``_Latn`` columns are not
included. Files are downloaded whole. Nothing is read from Hugging Face in
byte ranges.

Updesh is Microsoft Research License, non-commercial. Its English system line
is dropped. Reasoning stays inside the Indic answer, so those rows carry no
think field. Hindi Multilingual-v2 keeps ``reasoning_content`` as think.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import re

SEVEN = {
    "hin_Deva": "hi", "ben_Beng": "bn", "tam_Taml": "ta", "tel_Telu": "te",
    "kan_Knda": "kn", "mar_Deva": "mr", "guj_Gujr": "gu",
}
SHORT = {
    "hin": "hi", "ben": "bn", "tam": "ta", "tel": "te", "kan": "kn", "mar": "mr", "guj": "gu",
    "eng": "en", "eng_Latn": "en",
}
AYA = {"hin": "hi", "ben": "bn", "tam": "ta", "tel": "te", "kan": "kn", "mar": "mr", "guj": "gu"}
PRALEKHA_TRAIN = tuple(f"eng_{code}" for code in ("hin", "ben", "guj", "kan", "mar", "tam", "tel"))
SCRIPTS = {"hi": (0x0900, 0x097F), "mr": (0x0900, 0x097F), "bn": (0x0980, 0x09FF), "gu": (0x0A80, 0x0AFF),
           "ta": (0x0B80, 0x0BFF), "te": (0x0C00, 0x0C7F), "kn": (0x0C80, 0x0CFF)}
THINK = re.compile(r"<think>(.*?)</think>\s*", re.S)
REQUIRED = ("updesh", "hi_ml2", "pralekha", "bpcc", "aya", "indic_dolly", "indic_oasst")
SHARD_BYTES = 256 << 20


def wanted(repo, path):
    """True for one file this job downloads. Matching is on path parts, not substrings."""
    name = Path(path).name
    parts = Path(path).parts
    if repo == "microsoft/Updesh_beta":
        return name.endswith(".parquet") and name.split("-", 1)[0] in SEVEN
    if repo == "nvidia/Nemotron-SFT-Multilingual-v2":
        return name.endswith(".jsonl") and "_hi_" in name
    if repo == "ai4bharat/Pralekha":
        return (name.endswith(".parquet") and len(parts) >= 2 and parts[0] == "train"
                and name.split("-", 1)[0] in PRALEKHA_TRAIN)
    if repo == "ai4bharat/BPCC":
        return len(parts) == 2 and parts[0] in ("wiki", "daily") and Path(name).stem in SEVEN and name.endswith(".tsv")
    if repo == "ai4bharat/indic-align":
        return path.endswith(("indicalign-instruct/dolly/Dolly.parquet", "indicalign-instruct/oasst/oasst.parquet"))
    if repo == "CohereLabs/aya_dataset":
        return name.startswith("train") and name.endswith(".parquet") and "demographic" not in path
    return False


def lang_code(value):
    value = str(value or "")
    return SEVEN.get(value) or SHORT.get(value)


def letter_share(text, lang):
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    if lang == "en":
        return sum(c.isascii() for c in letters) / len(letters)
    lo, hi = SCRIPTS[lang]
    return sum(lo <= ord(c) <= hi for c in letters) / len(letters)


def indic_letters(text, lang):
    lo, hi = SCRIPTS[lang]
    return sum(lo <= ord(c) <= hi for c in text if c.isalpha())


def _text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and isinstance(part.get("text"), str):
                parts.append(part["text"])
            else:
                return None
        return "\n".join(parts)
    return None


def chat_turns(messages, keep_think):
    """User and assistant turns. System lines are dropped. Think is kept only when asked."""
    if isinstance(messages, str):
        messages = json.loads(messages)
    if not isinstance(messages, list):
        return None
    turns = []
    for message in messages:
        if not isinstance(message, dict):
            return None
        role = message.get("role")
        content = _text(message.get("content") or "")
        if content is None:
            return None
        content = content.strip()
        if role == "system":
            continue
        if role == "user":
            if not content:
                return None
            turns.append({"role": "user", "content": content})
            continue
        if role in ("tool", "function"):
            turns.append({"role": "tool", "content": content})
            continue
        if role != "assistant":
            return None
        think = ""
        if keep_think:
            raw = message.get("reasoning_content") or message.get("reasoning") or ""
            if isinstance(raw, str):
                think = raw.strip()
            match = THINK.search(content)
            if match and match.group(1).strip():
                think = think or match.group(1).strip()
                content = THINK.sub("", content, count=1).strip()
        else:
            content = re.sub(r"</?think>", "", content).strip()
        if not content and not think and not message.get("tool_calls"):
            continue
        turn = {"role": "assistant", "content": content}
        if think:
            turn["think"] = think
        if message.get("tool_calls"):
            turn["tool_calls"] = message["tool_calls"]
        turns.append(turn)
    if not any(turn["role"] == "user" for turn in turns) or not any(turn["role"] == "assistant" for turn in turns):
        return None
    return turns


def _joined(turns, role):
    return "\n".join(turn.get("content") or "" for turn in turns if turn["role"] == role)


def updesh_record(subset, lang, messages, key):
    turns = chat_turns(messages, keep_think=False)
    if not turns or lang not in SCRIPTS:
        return None
    answer_lang = "en" if subset == "translation_xxen" else lang
    if letter_share(_joined(turns, "assistant"), answer_lang) < 0.5:
        return None
    return {"id": f"updesh-{key}", "lang": answer_lang, "source": "updesh", "turns": turns}


def ml2_record(row, key):
    turns = chat_turns(row.get("messages"), keep_think=True)
    if not turns:
        return None
    if indic_letters(_joined(turns, "user"), "hi") < 8 and indic_letters(_joined(turns, "assistant"), "hi") < 8:
        return None
    record = {"id": f"hi_ml2-{key}", "lang": "hi", "source": "hi_ml2", "turns": turns}
    return record


def pralekha_records(row, key):
    src_lang = lang_code(row.get("src_lang"))
    tgt_lang = lang_code(row.get("tgt_lang"))
    src, tgt = (row.get("src_txt") or "").strip(), (row.get("tgt_txt") or "").strip()
    if tgt_lang not in SCRIPTS or not src or not tgt or letter_share(tgt, tgt_lang) < 0.5:
        return []
    records = [{"id": f"pralekha-{key}-fwd", "lang": tgt_lang, "source": "pralekha",
                "turns": [{"role": "user", "content": src}, {"role": "assistant", "content": tgt}]}]
    if src_lang in ("en", *SCRIPTS) and letter_share(src, src_lang) >= 0.5:
        records.append({"id": f"pralekha-{key}-rev", "lang": src_lang, "source": "pralekha",
                        "turns": [{"role": "user", "content": tgt}, {"role": "assistant", "content": src}]})
    return records


def bpcc_records(row, key):
    """Wiki and daily bitext. A target with no target-script letters is an untranslated copy."""
    src_lang = lang_code(row.get("src_lang"))
    tgt_lang = lang_code(row.get("tgt_lang"))
    src, tgt = (row.get("src") or "").strip(), (row.get("tgt") or "").strip()
    if tgt_lang not in SCRIPTS or not src or not tgt or src == tgt or indic_letters(tgt, tgt_lang) < 1:
        return []
    records = [{"id": f"bpcc-{key}-fwd", "lang": tgt_lang, "source": "bpcc",
                "turns": [{"role": "user", "content": src}, {"role": "assistant", "content": tgt}]}]
    if src_lang in ("en", *SCRIPTS) and letter_share(src, src_lang) >= 0.5:
        records.append({"id": f"bpcc-{key}-rev", "lang": src_lang, "source": "bpcc",
                        "turns": [{"role": "user", "content": tgt}, {"role": "assistant", "content": src}]})
    return records


def cell_pairs(cell):
    """``[[user, assistant], ...]`` or one flat even list of alternating strings."""
    if not isinstance(cell, list) or not cell:
        return None
    if all(isinstance(item, list) and len(item) == 2 and all(isinstance(part, str) for part in item) for item in cell):
        return cell
    if (len(cell) == 1 and isinstance(cell[0], list) and len(cell[0]) >= 2 and len(cell[0]) % 2 == 0
            and all(isinstance(part, str) for part in cell[0])):
        seq = cell[0]
        return [[seq[i], seq[i + 1]] for i in range(0, len(seq), 2)]
    return None


def align_records(row, source, key):
    records = []
    doc = row.get("doc_id") or key
    for code, lang in SEVEN.items():
        pairs = cell_pairs(row.get(code))
        if not pairs:
            continue
        turns = []
        for user, answer in pairs:
            user, answer = user.strip(), answer.strip()
            if not user or not answer:
                turns = None
                break
            turns.append({"role": "user", "content": user})
            turns.append({"role": "assistant", "content": answer})
        if not turns or letter_share(_joined(turns, "assistant"), lang) < 0.5:
            continue
        records.append({"id": f"{source}-{lang}-{doc}-{key}", "lang": lang, "source": source, "turns": turns})
    return records


def aya_record(row, key):
    lang = AYA.get(str(row.get("language_code") or ""))
    user, answer = (row.get("inputs") or "").strip(), (row.get("targets") or "").strip()
    if not lang or not user or not answer or letter_share(answer, lang) < 0.5:
        return None
    return {"id": f"aya-{key}", "lang": lang, "source": "aya",
            "turns": [{"role": "user", "content": user}, {"role": "assistant", "content": answer}]}


class ShardWriter:
    def __init__(self, dest, source, limit=SHARD_BYTES):
        self.dest, self.source, self.limit = Path(dest), source, limit
        self.dest.mkdir(parents=True, exist_ok=True)
        self.handles, self.index, self.used = {}, {}, {}

    def write(self, record):
        lang = record["lang"]
        handle = self.handles.get(lang)
        if handle is None or self.used[lang] >= self.limit:
            if handle:
                handle.close()
            n = self.index.get(lang, 0)
            handle = (self.dest / f"{self.source}-{lang}-{n:05d}.jsonl").open("w")
            self.handles[lang], self.index[lang], self.used[lang] = handle, n + 1, 0
        line = json.dumps(record, ensure_ascii=False) + "\n"
        handle.write(line)
        self.used[lang] += len(line.encode())

    def close(self):
        for handle in self.handles.values():
            handle.close()


def _write_all(writer, records):
    kept = 0
    for record in records:
        writer.write(record)
        kept += 1
    return kept


def convert_updesh(src, dest):
    import pyarrow.parquet as pq
    writer, kept = ShardWriter(dest, "updesh"), 0
    try:
        for path in sorted(src.rglob("*.parquet")):
            lang = SEVEN.get(path.name.split("-", 1)[0])
            if not lang:
                continue
            for batch in pq.ParquetFile(path).iter_batches(batch_size=256):
                for row in batch.to_pylist():
                    record = updesh_record(path.parent.name, lang, row.get("messages"), f"{path.stem}-{row.get('id')}-{kept}")
                    kept += _write_all(writer, [record] if record else [])
    finally:
        writer.close()
    return kept


def convert_ml2(src, dest):
    writer, kept = ShardWriter(dest, "hi_ml2"), 0
    try:
        for path in sorted(src.rglob("*.jsonl")):
            if "_hi_" not in path.name:
                continue
            with path.open() as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    record = ml2_record(json.loads(line), f"{path.stem}-{kept}")
                    kept += _write_all(writer, [record] if record else [])
    finally:
        writer.close()
    return kept


def convert_pralekha(src, dest):
    import pyarrow.parquet as pq
    writer, kept = ShardWriter(dest, "pralekha"), 0
    try:
        for path in sorted(src.rglob("*.parquet")):
            if not wanted("ai4bharat/Pralekha", "/".join(path.parts[-2:])):
                continue
            for batch in pq.ParquetFile(path).iter_batches(batch_size=64):
                for row in batch.to_pylist():
                    kept += _write_all(writer, pralekha_records(row, f"{path.stem}-{kept}"))
    finally:
        writer.close()
    return kept


def convert_bpcc(src, dest):
    writer, kept = ShardWriter(dest, "bpcc"), 0
    try:
        for path in sorted(src.rglob("*.tsv")):
            if not wanted("ai4bharat/BPCC", "/".join(path.parts[-2:])):
                continue
            with path.open(newline="") as handle:
                reader = csv.DictReader(handle, delimiter="\t")
                if not reader.fieldnames or not {"src_lang", "tgt_lang", "src", "tgt"} <= set(reader.fieldnames):
                    raise ValueError(f"unexpected BPCC header in {path.name}: {reader.fieldnames}")
                for row in reader:
                    kept += _write_all(writer, bpcc_records(row, f"{path.stem}-{kept}"))
    finally:
        writer.close()
    return kept


def convert_align(paths, dest, source):
    import pyarrow.parquet as pq
    writer, kept = ShardWriter(dest, source), 0
    try:
        for path in paths:
            logged = False
            for batch in pq.ParquetFile(path).iter_batches(batch_size=64):
                for row in batch.to_pylist():
                    if not logged:
                        cell = next((row.get(code) for code in SEVEN if row.get(code)), None)
                        shape = [len(cell)] if isinstance(cell, list) else type(cell).__name__
                        if isinstance(cell, list) and cell and isinstance(cell[0], list):
                            shape.append(len(cell[0]))
                        print(json.dumps({"shape": source, "outer": shape}), flush=True)
                        logged = True
                    kept += _write_all(writer, align_records(row, source, f"{path.stem}-{kept}"))
    finally:
        writer.close()
    return kept


def convert_aya(src, dest):
    import pyarrow.parquet as pq
    writer, kept = ShardWriter(dest, "aya"), 0
    try:
        for path in sorted(src.rglob("*.parquet")):
            if not wanted("CohereLabs/aya_dataset", path.name):
                continue
            for batch in pq.ParquetFile(path).iter_batches(batch_size=256):
                for i, row in enumerate(batch.to_pylist()):
                    record = aya_record(row, f"{path.stem}-{kept + i}")
                    kept += _write_all(writer, [record] if record else [])
    finally:
        writer.close()
    return kept


def download(dest):
    from huggingface_hub import HfApi, hf_hub_download
    api, dest = HfApi(), Path(dest)
    repos = ("microsoft/Updesh_beta", "nvidia/Nemotron-SFT-Multilingual-v2", "ai4bharat/Pralekha",
             "ai4bharat/BPCC", "CohereLabs/aya_dataset", "ai4bharat/indic-align")
    jobs = []
    for repo in repos:
        for path in api.list_repo_files(repo, repo_type="dataset"):
            if wanted(repo, path):
                jobs.append((repo, path))
    by_repo = Counter(repo for repo, _ in jobs)
    need = {"microsoft/Updesh_beta": 7, "nvidia/Nemotron-SFT-Multilingual-v2": 3, "ai4bharat/Pralekha": 7,
            "ai4bharat/BPCC": 7, "CohereLabs/aya_dataset": 1, "ai4bharat/indic-align": 2}
    print(json.dumps({"files": len(jobs), "by_repo": dict(by_repo)}), flush=True)
    short = [repo for repo, minimum in need.items() if by_repo[repo] < minimum]
    if short:
        raise SystemExit(f"file list is missing {short}: {dict(by_repo)}")
    for repo, path in jobs:
        slug = repo.split("/")[-1]
        target = dest / slug / path
        if target.exists() and target.stat().st_size:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        hf_hub_download(repo, path, repo_type="dataset", local_dir=dest / slug)
        print(json.dumps({"got": f"{slug}/{path}"}), flush=True)
    return len(jobs)


def convert(src, dest):
    src, dest = Path(src), Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    counts = {
        "updesh": convert_updesh(src / "Updesh_beta", dest),
        "hi_ml2": convert_ml2(src / "Nemotron-SFT-Multilingual-v2", dest),
        "pralekha": convert_pralekha(src / "Pralekha", dest),
        "bpcc": convert_bpcc(src / "BPCC", dest),
        "aya": convert_aya(src / "aya_dataset", dest),
    }
    align = src / "indic-align"
    dolly = list(align.rglob("Dolly.parquet"))
    oasst = list(align.rglob("oasst.parquet"))
    counts["indic_dolly"] = convert_align(dolly, dest, "indic_dolly") if dolly else 0
    counts["indic_oasst"] = convert_align(oasst, dest, "indic_oasst") if oasst else 0
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("src")
    parser.add_argument("dest")
    parser.add_argument("--report")
    args = parser.parse_args()
    download(args.src)
    counts = convert(args.src, args.dest)
    report = {"rows": counts, "license": "microsoft/Updesh_beta: Microsoft Research License, non-commercial"}
    print(json.dumps(report), flush=True)
    if args.report:
        Path(args.report).write_text(json.dumps(report, indent=1))
    missing = [name for name in REQUIRED if not counts.get(name)]
    if missing:
        raise SystemExit(f"no rows: {', '.join(missing)}")


if __name__ == "__main__":
    main()
