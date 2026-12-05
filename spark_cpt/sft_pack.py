"""Pack rendered SFT rows into Spark shards, one shard set per length stage.

The length limit grows by stage (for example 4096, 8192, 16384, 32768). A stage holds
rows up to its cap, packed into training rows of exactly that length, so each stage is
one trainer run; the next stage starts with ``--continue-from`` the previous stage's
last checkpoint, which keeps the optimizer, the token count and so the learning-rate
schedule. Every rendered row lands in exactly one stage: rows are placed longest first
into the eligible stage with the most budget left, so long rows spread over every stage
that can hold them and short rows fill the rest.

``--mix`` gives every source a weight (2.0 trains each row twice, 0.5 keeps a stable
half) and a category; the plan reports token shares per category and mode. An entry is
keyed by ``source``, or more narrowly by ``source/think`` (high and low rows) or
``source/direct`` (off rows); rows of a non-English source whose ``lang`` is ``en`` (the
translation direction into English) are keyed ``source>en/think|direct``. The narrowest
key present wins.

Inside a stage, one language's rows of every source and mode are best-fit-decreasing
packed together. Each rendered row is one segment (its own BOS ... EOD, positions from
zero, no attention to neighbours) carrying its ``loss_spans`` and its source and mode;
rows are never split or truncated. Bins are shuffled before they are cut into shards,
so a shard is not a run of the longest rows. Leaf is ``lang/sft``, so the trainer's
mixture interleaves languages in every update.

Outputs: ``<out>/plan.json`` and per stage ``<out>/stage-<cap>/shards/part-NNNNNN.
{uint16,segments.jsonl,offsets.uint64}``, ``receipts/NNNNNN.json`` (the pretraining
receipt schema) and ``READY``. Rows are read by file offset, never held in memory.
"""
from __future__ import annotations

import argparse
from bisect import bisect_left
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np

try:
    import orjson
    loads, dumps = orjson.loads, orjson.dumps
except ImportError:
    loads, dumps = json.loads, lambda value: json.dumps(value, separators=(",", ":")).encode()

from spark_cpt.data import CONTRACT, file_sha

TOKENS_PER_MICROBATCH = 65536


def parse_stages(text):
    stages = []
    for item in text.split(","):
        cap, fraction = item.split(":")
        stages.append((int(cap), float(fraction)))
    caps = [cap for cap, _ in stages]
    if caps != sorted(set(caps)) or caps[0] < 2:
        raise ValueError("stage caps must be distinct and increasing")
    if any(f <= 0 for _, f in stages) or abs(sum(f for _, f in stages) - 1) > 1e-6:
        raise ValueError("stage fractions must be positive and sum to 1")
    return stages


def seed64(value):
    return int.from_bytes(hashlib.sha256(value.encode()).digest()[:8], "little")


def copies(row_id, weight):
    """Times a row is trained: the whole part of ``weight``, plus one more for a stable hash share."""
    whole = int(weight)
    return whole + (seed64(f"{row_id}/copy") / 2**64 < weight - whole)


def mix_entry(mix, source, lang, mode):
    """The mix value for a row: ``source[>en]/think|direct`` when present, else ``source``."""
    side = ">en" if lang == "en" and not source.startswith("en_") else ""
    kind = "direct" if mode == "off" else "think"
    for key in (f"{source}{side}/{kind}", f"{source}{side}", f"{source}/{kind}", source):
        if key in mix:
            return mix[key]
    raise ValueError(f"source {source} ({lang}, {mode}) has no entry in the mix")


def _scan_file(job):
    number, path, weights = job
    files, offsets, lengths, losses, groups, keys = [], [], [], [], [], []
    group_index = {}
    with open(path, "rb") as stream:
        offset = 0
        for line in stream:
            if line.strip():
                row = loads(line)
                ids, spans = row["ids"], row["loss_spans"]
                if ids[0] != CONTRACT["bos"] or ids[-1] != CONTRACT["eod"]:
                    raise ValueError(f"row {row['id']} is not BOS ... EOD")
                group = (row["lang"], row["source"], row["mode"])
                weight = float(mix_entry(weights, row["source"], row["lang"], row["mode"])) if weights else 1.0
                for copy in range(copies(row["id"], weight)):
                    files.append(number); offsets.append(offset); lengths.append(len(ids))
                    losses.append(sum(hi - lo for lo, hi in spans))
                    groups.append(group_index.setdefault(group, len(group_index)))
                    keys.append(seed64(f"{row['id']}#{copy}"))
            offset += len(line)
    return ({"file": np.array(files, dtype=np.int32), "offset": np.array(offsets, dtype=np.int64),
             "length": np.array(lengths, dtype=np.int64), "loss": np.array(losses, dtype=np.int64),
             "group": np.array(groups, dtype=np.int32), "key": np.array(keys, dtype=np.uint64)},
            sorted(group_index, key=group_index.get))


def scan(paths, weights=None, workers=1):
    """Per trained copy of a row: file, byte offset, length, loss tokens, group and a stable order key.

    ``weights`` maps a mix key (see ``mix_entry``) to a weight (2.0 trains every row twice, 0.5 keeps half)."""
    jobs = [(number, path, weights) for number, path in enumerate(paths)]
    with ProcessPoolExecutor(workers) if workers > 1 else _Inline() as pool:
        parts = list(pool.map(_scan_file, jobs))
    index, merged = {}, {k: [] for k in ("file", "offset", "length", "loss", "group", "key")}
    for arrays, local in parts:
        remap = np.array([index.setdefault(g, len(index)) for g in local], dtype=np.int32)
        for k in merged:
            merged[k].append(remap[arrays[k]] if k == "group" and len(local) else arrays[k])
    names = sorted(index, key=index.get)
    dtypes = {"file": np.int32, "offset": np.int64, "length": np.int64, "loss": np.int64, "group": np.int32,
              "key": np.uint64}
    return {k: np.concatenate(v).astype(dtypes[k]) if v else np.array([], dtype=dtypes[k])
            for k, v in merged.items()}, names


def assign_stages(lengths, keys, stages):
    """Stage per row: longest first, into the eligible stage with the most budget left."""
    caps = [cap for cap, _ in stages]
    if lengths.max(initial=0) > caps[-1]:
        raise ValueError(f"a row of {int(lengths.max())} tokens exceeds the last stage cap {caps[-1]}")
    total = int(lengths.sum())
    left = [fraction * total for _, fraction in stages]
    stage = np.empty(len(lengths), dtype=np.int8)
    for i in np.lexsort((keys, -lengths)):
        length = int(lengths[i])
        first = bisect_left(caps, length)
        best = max(range(first, len(stages)), key=lambda s: (left[s], -s))
        stage[i] = best; left[best] -= length
    return stage


class _Capacities:
    """Bins by remaining capacity; finds the tightest bin that still fits (Fenwick tree)."""

    def __init__(self, cap):
        self.size = cap + 1; self.tree = [0] * (self.size + 1); self.bins = [[] for _ in range(self.size)]
        self.step = 1 << self.size.bit_length()

    def _add(self, remaining, delta):
        i = remaining + 1
        while i <= self.size:
            self.tree[i] += delta; i += i & -i

    def _prefix(self, remaining):
        i, total = remaining + 1, 0
        while i > 0:
            total += self.tree[i]; i -= i & -i
        return total

    def push(self, remaining, bin_number):
        self.bins[remaining].append(bin_number); self._add(remaining, 1)

    def pop_fitting(self, length):
        below = self._prefix(length - 1)
        if self._prefix(self.size - 1) == below:
            return None
        position, total, step = 0, 0, self.step
        while step:
            nxt = position + step
            if nxt <= self.size and total + self.tree[nxt] <= below:
                position, total = nxt, total + self.tree[nxt]
            step >>= 1
        remaining = position
        self._add(remaining, -1)
        return remaining, self.bins[remaining].pop()


def best_fit_decreasing(lengths, cap):
    """Bins (lists of indices into ``lengths``) of total length <= cap."""
    bins, capacities = [], _Capacities(cap)
    for i in np.argsort(-np.asarray(lengths), kind="stable"):
        length = int(lengths[i])
        if not 0 < length <= cap:
            raise ValueError("row does not fit the stage cap")
        found = capacities.pop_fitting(length)
        if found is None:
            bins.append([int(i)]); remaining = cap - length; number = len(bins) - 1
        else:
            remaining, number = found
            bins[number].append(int(i)); remaining -= length
        capacities.push(remaining, number)
    return bins


def write_shard(job):
    """Write one shard (payload, descriptors, offsets) and return its receipt."""
    length, bins, paths = job["length"], job["bins"], job["paths"]
    shards = Path(job["shards"]); stem = f"part-{job['number']:06d}"
    payload = np.full((len(bins), length), CONTRACT["pad"], dtype="<u2")
    lines, totals = [], {"content_tokens": 0, "valid_targets": 0, "used_slots": 0}
    handles = {}
    try:
        for b, members in enumerate(bins):
            cursor, segments, valid = 0, [], 0
            for file, offset in members:
                handle = handles.get(file) or handles.setdefault(file, open(paths[file], "rb"))
                handle.seek(offset); row = loads(handle.readline())
                ids = row["ids"]; n = len(ids)
                if max(ids) >= 1 << 16:
                    raise ValueError("token id does not fit uint16")
                payload[b, cursor:cursor + n] = ids
                spans = [[int(lo), int(hi)] for lo, hi in row["loss_spans"]]
                document = {"id": row["id"], "lang": row["lang"], "source": row["source"],
                            "mode": row["mode"]}
                # Optional provenance survives re-packing; old SFT rows retain their schema.
                for key in ("family", "original_id", "replay", "exposure", "loss_kind", "provenance", "bucket"):
                    if key in row:
                        document[key] = row[key]
                segments.append({"start": cursor, "end": cursor + n, "content_tokens": n - 2,
                                 "document_offset": 0, "document_end": True, "eod_input": True,
                                 "last_label": None, "loss_spans": spans, "synthetic_tokens": 0,
                                 "document": document})
                valid += sum(hi - lo for lo, hi in spans); cursor += n
            descriptor = {"segments": segments, "used_slots": cursor,
                          "content_tokens": sum(s["content_tokens"] for s in segments),
                          "valid_targets": valid, "synthetic_tokens": 0}
            lines.append(dumps(descriptor) + b"\n")
            totals["content_tokens"] += descriptor["content_tokens"]; totals["valid_targets"] += valid
            totals["used_slots"] += cursor
    finally:
        for handle in handles.values():
            handle.close()
    files = {"payload": shards / f"{stem}.uint16", "index": shards / f"{stem}.segments.jsonl",
             "index_offsets": shards / f"{stem}.offsets.uint64"}
    payload.tofile(files["payload"])
    files["index"].write_bytes(b"".join(lines))
    np.cumsum([0] + [len(line) for line in lines], dtype="<u8").tofile(files["index_offsets"])
    specs = {name: {"uri": f"{job['uri']}/{path.name}", "sha256": file_sha(path), "bytes": path.stat().st_size}
             for name, path in files.items()}
    return {"schema": "terminus_document_packing_v1", "sequence_length": length, "sequences": len(bins),
            **totals, "padding_slots": len(bins) * length - totals["used_slots"], "synthetic_tokens": 0,
            "payload": specs["payload"], "index": specs["index"], "cross_document_mask_required": True,
            "native_training_accepted": False, "token_contract": CONTRACT,
            "index_offsets": specs["index_offsets"], "index_offsets_bind_to_sha256": specs["index"]["sha256"],
            "leaf": job["leaf"], "stratum": job["stratum"], "tokenizer_sha256": job["tokenizer_sha256"],
            "exclusions_sha256": job["exclusions_sha256"], "plan_sha256": job["plan_sha256"],
            "source_order_seed": job["seed"], "sft_stage": job["stage"]}


def category_shares(rows, groups, mix):
    """Row and loss tokens per category and per category/mode, with each category's token share."""
    totals = {}
    for g, (lang, source, mode) in enumerate(groups):
        mine = rows["group"] == g
        tokens, loss = int(rows["length"][mine].sum()), int(rows["loss"][mine].sum())
        category = mix_entry(mix, source, lang, mode)["category"]
        for key in (category, f"{category}/{mode}"):
            item = totals.setdefault(key, {"tokens": 0, "loss_tokens": 0})
            item["tokens"] += tokens; item["loss_tokens"] += loss
    everything = int(rows["length"].sum())
    return {key: value | {"share": round(value["tokens"] / everything, 4)} for key, value in sorted(totals.items())}


def pack(paths, out, *, stages, tokenizer_sha256, exclusions_sha256, seed, shard_slots, global_slots, workers=1,
         mix=None):
    """``mix`` maps each source to {"category": ..., "weight": ...}; without it every row trains once."""
    paths = [str(Path(p).resolve()) for p in paths]
    out = Path(out).resolve()
    rows, groups = scan(paths, {s: float(v["weight"]) for s, v in mix.items()} if mix else None, workers)
    if not len(rows["length"]):
        raise ValueError("no rendered rows")
    stage_of = assign_stages(rows["length"], rows["key"], stages)
    row_lang = np.array([lang for lang, _, _ in groups])[rows["group"]]
    work, summary = [], []
    for s, (cap, fraction) in enumerate(stages):
        name = f"stage-{cap}"
        mine = stage_of == s
        stage_bins, by_group = [], {}
        for g in sorted(set(rows["group"][mine].tolist()), key=lambda g: groups[g]):
            members = mine & (rows["group"] == g)
            by_group["/".join(groups[g])] = {"rows": int(members.sum()), "tokens": int(rows["length"][members].sum()),
                                             "loss_tokens": int(rows["loss"][members].sum())}
        # One language's sources and modes share bins: long rows of one source leave gaps only
        # other sources fill. The source mix is already fixed by the weights above.
        for lang in sorted(set(row_lang[mine].tolist())):
            members = np.flatnonzero(mine & (row_lang == lang))
            bins = [[int(members[i]) for i in b] for b in best_fit_decreasing(rows["length"][members], cap)]
            order = np.random.default_rng(seed64(f"{seed}/{name}/{lang}")).permutation(len(bins))
            stage_bins.append((lang, [bins[i] for i in order]))
        sequences = sum(len(b) for _, b in stage_bins)
        tokens = int(rows["length"][mine].sum())
        per_update = global_slots // cap
        summary.append({"stage": name, "cap": cap, "fraction": fraction,
                        "budget_tokens": round(fraction * int(rows["length"].sum())),
                        "rows": int(mine.sum()), "tokens": tokens,
                        "loss_tokens": int(rows["loss"][mine].sum()), "sequences": sequences,
                        "fill": round(tokens / max(1, sequences * cap), 4),
                        "longest_row": int(rows["length"][mine].max(initial=0)),
                        "microbatch": max(1, TOKENS_PER_MICROBATCH // cap), "sequences_per_update": per_update,
                        "updates": sequences // per_update if per_update else 0, "groups": by_group})
        work.append((s, name, cap, stage_bins))
    plan = {"schema": "spark_sft_pack_v1", "seed": seed, "stages": summary, "global_slots": global_slots,
            "tokenizer_sha256": tokenizer_sha256, "exclusions_sha256": exclusions_sha256,
            "inputs": [{"path": p, "sha256": file_sha(p)} for p in paths], "mix": mix,
            "categories": category_shares(rows, groups, mix) if mix else None,
            "schedule_total_tokens": sum(stage["loss_tokens"] for stage in summary)}
    plan_sha256 = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    jobs = []
    for s, name, cap, stage_bins in work:
        shards = out / name / "shards"; receipts = out / name / "receipts"
        shards.mkdir(parents=True, exist_ok=True); receipts.mkdir(parents=True, exist_ok=True)
        per_shard = max(1, shard_slots // cap); number = 0
        for lang, bins in stage_bins:
            for start in range(0, len(bins), per_shard):
                number += 1
                pointers = [[(int(rows["file"][i]), int(rows["offset"][i])) for i in b]
                            for b in bins[start:start + per_shard]]
                jobs.append({"length": cap, "bins": pointers, "paths": paths, "shards": str(shards),
                             "number": number, "uri": f"file://{shards}", "leaf": f"{lang}/sft",
                             "stratum": f"{lang}/sft/{name}", "tokenizer_sha256": tokenizer_sha256,
                             "exclusions_sha256": exclusions_sha256, "plan_sha256": plan_sha256,
                             "seed": f"{seed}/{name}", "stage": name, "receipt": str(receipts / f"{number:06d}.json")})
    with ProcessPoolExecutor(workers) if workers > 1 else _Inline() as pool:
        for job, receipt in zip(jobs, pool.map(write_shard, jobs)):
            Path(job["receipt"]).write_text(json.dumps(receipt, indent=1))
    for _, name, _, _ in work:
        (out / name / "READY").write_text(plan_sha256 + "\n")
    (out / "plan.json").write_text(json.dumps(plan | {"plan_sha256": plan_sha256}, indent=1))
    return plan | {"plan_sha256": plan_sha256}


class _Inline:
    def __enter__(self): return self
    def __exit__(self, *_): return False
    def map(self, function, items): return map(function, items)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("inputs", nargs="+", help="rendered rows from sft_render --out (JSONL)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--stages", default="4096:0.1,8192:0.2,16384:0.3,32768:0.4",
                        help="cap:fraction of row tokens, caps increasing")
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--exclusions", help="eval exclusion list the rows were filtered against")
    parser.add_argument("--seed", default="spark-sft-v1")
    parser.add_argument("--shard-slots", type=int, default=1 << 24)
    parser.add_argument("--global-slots", type=int, default=2097152, help="trainer --global-slots (for the plan)")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--mix", help='JSON {source: {"category": ..., "weight": ...}} covering every source')
    args = parser.parse_args(argv)
    exclusions = file_sha(args.exclusions) if args.exclusions else hashlib.sha256(b"").hexdigest()
    mix = json.loads(Path(args.mix).read_text()) if args.mix else None
    if mix and any(set(v) != {"category", "weight"} or float(v["weight"]) < 0 for v in mix.values()):
        raise ValueError("every mix entry needs a category and a non-negative weight")
    plan = pack(args.inputs, args.out, stages=parse_stages(args.stages), tokenizer_sha256=file_sha(args.tokenizer),
                exclusions_sha256=exclusions, seed=args.seed, shard_slots=args.shard_slots,
                global_slots=args.global_slots, workers=args.workers, mix=mix)
    print(json.dumps({k: v for k, v in plan.items() if k != "inputs"} | {
        "stages": [{k: v for k, v in s.items() if k != "groups"} for s in plan["stages"]]}, indent=1))


if __name__ == "__main__":
    main()
