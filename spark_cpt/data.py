"""Packed Spark shards in the main run's hierarchical mixture order.

Sequence order comes from ``production.packed_mixture.PackedMixture`` (language,
then source, then stratum, proportional and shuffled inside fixed blocks), so no
optimizer update is ever single-language. Rows are decoded under the Spark token
contract: BOS 0 opens every segment, EOD 1 closes a complete document, pad 2
fills the tail, positions restart per segment, and segments never attend to each
other. A continuation window of a long document starts with an inserted BOS; by
default that BOS does not score the window's first token, so BOS only ever
predicts true document starts. An SFT segment carries ``loss_spans`` (token positions
inside the segment, from ``sft_render``); only those tokens are scored.

Rows are as long as the receipts say (pretraining 4096, SFT up to 32768); one run's
shards share a single length.
"""
from __future__ import annotations

from collections import Counter, OrderedDict
import hashlib
import json
from pathlib import Path

import numpy as np

CONTRACT = {"eod": 1, "pad": 2, "bos": 0}
LENGTH = 4096


def file_sha(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 22), b""): digest.update(block)
    return digest.hexdigest()


def local_path(root, spec):
    """``root/<packing dir>/<file>`` when present (packs whose part names collide), else ``root/<file>``."""
    parts = spec["uri"].rsplit("/", 3)
    nested = Path(root) / parts[-3] / parts[-1]
    return nested if nested.exists() else Path(root) / parts[-1]


def decode(row, descriptor, *, mask_continuation=True):
    """Targets (-100 = unscored), per-segment positions and segment ids (-1 = padding)."""
    length = len(row)
    targets = np.full(length, -100, dtype=np.int64)
    positions = np.zeros(length, dtype=np.int64); segment_ids = np.full(length, -1, dtype=np.int64)
    cursor = 0
    for number, item in enumerate(descriptor["segments"]):
        start, end = item["start"], item["end"]
        if start != cursor or end > length or row[start] != CONTRACT["bos"]:
            raise ValueError("segment does not start at the cursor with BOS")
        if end - start - 1 - int(item["eod_input"]) != item["content_tokens"] or item["content_tokens"] <= 0:
            raise ValueError("segment content count differs from its span")
        if item["eod_input"] and row[end - 1] != CONTRACT["eod"]:
            raise ValueError("document end without EOD input")
        targets[start:end - 1] = row[start + 1:end]
        if item["last_label"] is not None:
            targets[end - 1] = item["last_label"]
        if mask_continuation and item["document_offset"] > 0:
            targets[start] = -100
        if "loss_spans" in item:
            if item["document_offset"] > 0:
                raise ValueError("a segment with loss spans must be a whole conversation")
            keep = np.zeros(end - start, dtype=bool)
            for lo, hi in item["loss_spans"]:
                if not 0 < lo < hi <= end - start:
                    raise ValueError("loss span outside its segment")
                keep[lo - 1:hi - 1] = True
            segment = targets[start:end]
            segment[~keep] = -100
        positions[start:end] = np.arange(end - start); segment_ids[start:end] = number
        cursor = end
    if cursor != descriptor["used_slots"] or np.any(row[cursor:] != CONTRACT["pad"]):
        raise ValueError("padding tail differs from the descriptor")
    return targets, positions, segment_ids


class SparkPackedData:
    def __init__(self, receipts, root, *, seed, block_sequences, microbatch, rank=0, world_size=1,
                 tokenizer_sha256, mask_continuation=True, max_open=512, teacher_sources=(),artifact_roots=None):
        from production.packed_mixture import PackedMixture
        self.root = Path(root); self.microbatch, self.rank, self.world = microbatch, rank, world_size
        self.mask_continuation = mask_continuation; self.teacher_sources = frozenset(teacher_sources)
        self.artifact_roots=dict(artifact_roots or {})
        paths = sorted(Path(receipts).glob("*.json"))
        if not paths: raise ValueError("no shard receipts")
        self.shards = [json.loads(path.read_text()) for path in paths]
        for shard in self.shards:
            if (shard.get("token_contract") != CONTRACT or shard["tokenizer_sha256"] != tokenizer_sha256
                    or shard["index_offsets_bind_to_sha256"] != shard["index"]["sha256"]):
                raise ValueError("shard does not follow the Spark token contract: " + shard["payload"]["uri"])
        if len({shard["exclusions_sha256"] for shard in self.shards}) != 1:
            raise ValueError("shards come from more than one exclusion list")
        lengths = {shard["sequence_length"] for shard in self.shards}
        if len(lengths) != 1 or min(lengths) < 2:
            raise ValueError(f"shards must share one sequence length, found {sorted(lengths)}")
        self.length = lengths.pop()
        self.subsets = {}
        for shard in self.shards:
            subset = shard.get("row_subset")
            if not subset: continue
            path = Path(receipts) / subset["file"]
            if file_sha(path) != subset["sha256"]: raise ValueError("row subset hash differs: " + str(path))
            rows = np.load(path)
            if (rows.ndim != 1 or len(rows) != shard["sequences"] or rows.min() < 0
                    or rows.max() >= subset["payload_sequences"] or len(np.unique(rows)) != len(rows)):
                raise ValueError("row subset does not fit its shard: " + str(path))
            self.subsets[shard["payload"]["uri"]] = rows
        self.identity = hashlib.sha256(json.dumps(
            [[s["payload"]["sha256"], s["index"]["sha256"], s["sequences"]]
             + ([s["row_subset"]["sha256"]] if s.get("row_subset") else []) for s in self.shards] +
            [seed, block_sequences, mask_continuation], sort_keys=True).encode()).hexdigest()
        self.mixture = PackedMixture(self.shards, seed=seed, block_sequences=block_sequences)
        self.total_sequences = self.mixture.total_sequences
        self.open = OrderedDict(); self.max_open = max_open

    def local(self, spec):
        for prefix in sorted(self.artifact_roots,key=len,reverse=True):
            if spec['uri'].startswith(prefix.rstrip('/')+'/'):
                return local_path(self.artifact_roots[prefix],spec)
        return local_path(self.root, spec)

    def verify_files(self, cache=None):
        """Hash every artifact once; ``cache`` remembers verified (size, mtime) bindings."""
        known = json.loads(Path(cache).read_text()) if cache and Path(cache).exists() else {}
        for shard in self.shards:
            for name in ("payload", "index", "index_offsets"):
                spec = shard[name]; path = self.local(spec); stat = path.stat()
                binding = [spec["sha256"], stat.st_size, stat.st_mtime_ns]
                if stat.st_size != spec["bytes"]: raise ValueError("packed file size differs: " + str(path))
                if known.get(str(path)) != binding:
                    if file_sha(path) != spec["sha256"]: raise ValueError("packed file hash differs: " + str(path))
                    known[str(path)] = binding
        if cache: Path(cache).write_text(json.dumps(known))

    def _load(self, shard):
        key = shard["payload"]["uri"]
        if key in self.open:
            self.open.move_to_end(key); return self.open[key]
        payload = np.memmap(self.local(shard["payload"]), dtype="<u2", mode="r").reshape(-1, self.length)
        offsets = np.memmap(self.local(shard["index_offsets"]), dtype="<u8", mode="r")
        metadata = np.memmap(self.local(shard["index"]), dtype=np.uint8, mode="r")
        rows = shard["row_subset"]["payload_sequences"] if shard.get("row_subset") else shard["sequences"]
        if len(payload) != rows or len(offsets) != len(payload) + 1 or offsets[-1] != len(metadata):
            raise ValueError("packed shard geometry differs")
        self.open[key] = (payload, metadata, offsets)
        while len(self.open) > self.max_open: self.open.popitem(last=False)
        return self.open[key]

    def row(self, index):
        shard, number = self.mixture.locate(index)
        subset = self.subsets.get(shard["payload"]["uri"])
        if subset is not None: number = int(subset[number])
        payload, metadata, offsets = self._load(shard)
        descriptor = json.loads(metadata[int(offsets[number]):int(offsets[number + 1])].tobytes())
        inputs = np.asarray(payload[number]).astype(np.int64)
        targets, positions, segment_ids = decode(inputs, descriptor, mask_continuation=self.mask_continuation)
        teach = np.zeros(len(inputs), dtype=bool)
        source_targets = Counter()
        for item in descriptor["segments"]:
            source=item.get('document',{}).get('source','unknown')
            source_targets[source]+=int(np.count_nonzero(targets[item['start']:item['end']]!=-100))
            if item.get("document", {}).get("source") in self.teacher_sources:
                teach[item["start"]:item["end"]] = True
        teach &= targets != -100
        return {"inputs": inputs, "targets": targets, "positions": positions, "segment_ids": segment_ids,
                "teach": teach, "language": shard["leaf"].split("/")[0], "leaf": shard["leaf"],
                "content_tokens": descriptor["content_tokens"],"source_targets":dict(source_targets)}

    def indices(self, micro_step):
        start = micro_step * self.microbatch * self.world
        return [start + i * self.world + self.rank for i in range(self.microbatch)]

    def micro_steps(self):
        """Complete global micro-steps available (a trailing partial step is not used)."""
        return self.total_sequences // (self.microbatch * self.world)

    def update(self, first_micro_step, micro_steps):
        """Decoded micro-batches for one optimizer update on this rank, plus its accounting."""
        batches = []; counts = Counter(); languages = Counter()
        for micro in range(first_micro_step, first_micro_step + micro_steps):
            rows = [self.row(index) for index in self.indices(micro)]
            for row in rows:
                counts["targets"] += int(np.count_nonzero(row["targets"] != -100))
                counts["content_tokens"] += row["content_tokens"]; counts["slots"] += self.length
                counts["teach"] += int(np.count_nonzero(row["teach"]))
                for source,targets in row['source_targets'].items():counts['source/'+source]+=targets
                languages[row["language"]] += 1
            batches.append({name: np.stack([row[name] for row in rows])
                            for name in ("inputs", "targets", "positions", "segment_ids", "teach")})
        return batches, counts, languages
