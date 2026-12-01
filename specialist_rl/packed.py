"""Optional raw science-teacher extraction from packed SFT shards."""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path


class _TokenIds(list):
    def __getitem__(self, item):
        value = super().__getitem__(item)
        return _TokenIds(value) if isinstance(item, slice) else value

    def tolist(self):
        return list(self)


def answer_from_ids(tokenizer, ids, spans, pool):
    """Return the raw final trained assistant answer, or ``None`` if unavailable."""
    if not spans:
        return None
    from spark_cpt.rl_select import trained_turn

    if not hasattr(ids, "tolist"):
        ids = _TokenIds(ids)
    turn = trained_turn(tokenizer, ids, spans, pool)
    if turn is None:
        return None
    _, hi = turn
    text = tokenizer.decode(ids[:hi].tolist(), skip_special_tokens=False)
    from spark_cpt.rl_extract import messages_of

    parsed = messages_of(text)
    return parsed[1] if parsed is not None else None


def extract_science_teacher_answers(sft_root, tokenizer_path, wanted_ids):
    """Map exact requested science IDs to their raw trained assistant answers.

    Missing IDs and rows without a parseable trained answer are omitted. Duplicate
    source IDs and metadata that no longer aligns with the selector are errors.
    """
    wanted = set(wanted_ids)
    if not wanted:
        return {}

    from spark_cpt.rl_select import documents

    by_shard = defaultdict(list)
    seen = set()
    for pool, cap, meta_path, row, index, doc in documents(sft_root):
        if pool != "science":
            continue
        item_id = doc["id"]
        if item_id not in wanted:
            continue
        if item_id in seen:
            raise ValueError(f"duplicate science item ID: {item_id}")
        seen.add(item_id)
        by_shard[meta_path].append({"cap": cap, "row": row, "index": index, "id": item_id})

    if not by_shard:
        return {}

    import numpy as np
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(tokenizer_path)
    answers = {}
    for meta_path in sorted(by_shard):
        entries = sorted(by_shard[meta_path], key=lambda entry: (entry["row"], entry["index"]))
        stem = meta_path[:-len(".segments.jsonl")]
        payload = np.memmap(stem + ".uint16", dtype="<u2", mode="r").reshape(-1, entries[0]["cap"])
        offsets = np.fromfile(stem + ".offsets.uint64", dtype="<u8")
        raw = Path(meta_path).read_bytes()
        for entry in entries:
            row, index, item_id = entry["row"], entry["index"], entry["id"]
            descriptor = json.loads(raw[int(offsets[row]):int(offsets[row + 1])])
            segment = descriptor["segments"][index]
            if segment["document"]["id"] != item_id:
                raise ValueError(
                    f"misaligned science item ID {item_id} at {meta_path} row {row} segment {index}"
                )
            ids = np.asarray(payload[row])[segment["start"]:segment["end"]]
            answer = answer_from_ids(tokenizer, ids, segment["loss_spans"], "science")
            if answer is not None:
                answers[item_id] = answer
        del payload, raw
    return answers


__all__ = ["answer_from_ids", "extract_science_teacher_answers"]
