"""Exact assistant-only masks for full conversations and sampled decisions."""
from __future__ import annotations

from .schemas import Decision


def pack(records, length, *, require_logp=False):
    """Pack exact assistant spans without mixing normalization strata.

    This mirrors Spark's stable best-fit layout and next-token convention while
    retaining the actual member records for per-cell accounting. Every target
    outside an assistant span remains -100.
    """
    if type(length) is not int or length < 1:
        raise ValueError("pack length must be a positive integer")
    import math
    import numpy as np
    from .policy import normalization_cell
    from .schemas import _spans
    cleaned = []
    for record in records:
        if not isinstance(record, dict) or "capability_cell" not in record:
            raise ValueError("each packed record requires a capability_cell")
        cell = normalization_cell(record["capability_cell"])
        ids = record.get("ids")
        if not isinstance(ids, (list, tuple)) or not 2 <= len(ids) <= length + 1:
            raise ValueError("record exceeds pack length or is empty")
        if any(type(token) is not int or token < 0 for token in ids):
            raise ValueError("packed records require nonnegative integer token IDs")
        spans = _spans(record.get("loss_spans"), len(ids))
        if not spans or any(lo < 1 for lo, _ in spans):
            raise ValueError("assistant spans must target at least one next token")
        advantage = record.get("advantage", 0.0)
        if isinstance(advantage, bool) or not isinstance(advantage, (int, float)) or not math.isfinite(advantage):
            raise ValueError("finite scalar record advantage required")
        logp = record.get("logp")
        forced = record.get("forced")
        target_count = sum(hi - lo for lo, hi in spans)
        if forced is not None:
            if len(forced) != target_count or any(type(value) is not bool for value in forced):
                raise ValueError("forced-token mask must align with supervised targets")
        if require_logp and logp is None:
            raise ValueError("RL records require exact sampler log probabilities")
        if logp is not None:
            if len(logp) != target_count or any(isinstance(value, bool)
                    or not isinstance(value, (int, float)) or not math.isfinite(value)
                    for value in logp):
                raise ValueError("unaligned or nonfinite sampler log probabilities")
        cleaned.append(dict(record, ids=list(ids), loss_spans=spans,
                            capability_cell=list(cell), advantage=float(advantage)))
    output = []
    for cell in sorted({tuple(row["capability_cell"]) for row in cleaned}):
        group = [row for row in cleaned if tuple(row["capability_cell"]) == cell]
        bins, room = [], []
        for record in sorted(group, key=lambda row: -len(row["ids"])):
            size = len(record["ids"]) - 1
            for index, free in enumerate(room):
                if free >= size:
                    bins[index].append(record)
                    room[index] -= size
                    break
            else:
                bins.append([record])
                room.append(length - size)
        for members in bins:
            row = dict(inputs=np.full(length, 2, np.int64),
                       targets=np.full(length, -100, np.int64),
                       positions=np.zeros(length, np.int64),
                       segments=np.full(length, -1, np.int64),
                       mask=np.zeros(length, bool),
                       advantage=np.zeros(length, np.float32),
                       sampler_logp=np.zeros(length, np.float32),
                       forced=np.zeros(length, bool),
                       capability_cell=list(cell), members=members)
            at = 0
            for segment, record in enumerate(members):
                ids = np.asarray(record["ids"], np.int64)
                size = len(ids) - 1
                row["inputs"][at:at + size] = ids[:-1]
                row["positions"][at:at + size] = np.arange(size)
                row["segments"][at:at + size] = segment
                log_at = 0
                for lo, hi in record["loss_spans"]:
                    count = hi - lo
                    start, end = at + lo - 1, at + hi - 1
                    row["targets"][start:end] = ids[lo:hi]
                    row["mask"][start:end] = True
                    row["advantage"][start:end] = record["advantage"]
                    if "logp" in record:
                        row["sampler_logp"][start:end] = record["logp"][log_at:log_at + count]
                    if "forced" in record:
                        row["forced"][start:end] = record["forced"][log_at:log_at + count]
                    log_at += count
                at += size
            if np.any(row["targets"][~row["mask"]] != -100):
                raise RuntimeError("unmasked target leaked into packed row")
            output.append(row)
    return output


def pack_decisions(decisions, length, advantages=None):
    if advantages is not None and len(advantages) != len(decisions):
        raise ValueError("advantages and decisions differ in length")
    rows = []
    for index, decision in enumerate(decisions):
        if not isinstance(decision, Decision):
            raise ValueError("Decision instance required")
        advantage = 0.0 if advantages is None else float(advantages[index])
        rows.append(decision.training_record(advantage))
    return pack(rows, length)


def masked_targets(row):
    """Return supervised positions and assert all others are ignored."""
    mask = row["mask"]
    targets = row["targets"]
    if any(target != -100 and not keep for target, keep in zip(targets, mask)):
        raise ValueError("unmasked target leaked into training")
    return [i for i, keep in enumerate(mask) if keep]


def targets_from_ids(ids, spans):
    """Construct a next-token target array from exact assistant loss spans."""
    if not isinstance(ids, (list, tuple)) or not ids:
        raise ValueError("nonempty token sequence required")
    targets = [-100] * (len(ids) - 1)
    previous = 0
    for lo, hi in spans:
        if not 1 <= lo < hi <= len(ids) or lo < previous:
            raise ValueError("invalid or overlapping assistant spans")
        targets[lo - 1:hi - 1] = ids[lo:hi]
        previous = hi
    return targets
