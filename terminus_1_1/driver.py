"""Bounded Terminus 1.1 campaign driver with resumable phase state.

CPU planning/admission and tests run locally. Native update functions are injected
so authorization and MI300X qualification remain outside this driver. The driver
never starts a VM, teacher, paid API or training process by itself.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import time

from .campaign import write_atomic, file_sha256, phase_schedule, validate_phase_schedule
from .policy import TARGET_SHARES, least_covered_cell, normalization_cell

SCHEMA = "terminus_1_1_driver_state_v1"


def validate_record(record):
    if not isinstance(record, dict):
        raise ValueError("training record must be a mapping")
    for key in ("ids", "loss_spans", "capability_cell"):
        if key not in record:
            raise ValueError("training record lacks " + key)
    cell = normalization_cell(record["capability_cell"])
    if not record["ids"] or len(record["ids"]) < 2:
        raise ValueError("record needs exact token IDs")
    if any(not isinstance(span, (list, tuple)) or len(span) != 2 or span[0] < 1
           or span[1] > len(record["ids"]) or span[0] >= span[1]
           for span in record["loss_spans"]):
        raise ValueError("invalid assistant loss span")
    if "logp" in record and len(record["logp"]) != sum(hi - lo for lo, hi in record["loss_spans"]):
        raise ValueError("record logprob/target count mismatch")
    return cell


@dataclass
class DriverState:
    schema: str
    campaign_id: str
    started_at: float
    phase: str
    phase_update: int
    consumed_ids: list[str]
    target_counts: dict[str, int]
    phase_updates: dict[str, int] | None = None
    rollout_cursor: int = 0
    best_checkpoint: str | None = None
    history: list[dict] | None = None

    @classmethod
    def fresh(cls, campaign_id, started_at):
        return cls(schema=SCHEMA, campaign_id=campaign_id,
                   started_at=float(started_at), phase="admission",
                   phase_update=0, phase_updates={}, rollout_cursor=0,
                   consumed_ids=[], target_counts={}, history=[])

    @classmethod
    def load(cls, path):
        value = json.loads(Path(path).read_text())
        if value.get("schema") != SCHEMA:
            raise ValueError("driver state schema mismatch")
        state = cls(**value)
        if not isinstance(state.consumed_ids, list) or not isinstance(state.target_counts, dict):
            raise ValueError("invalid driver ledgers")
        if state.history is None:
            state.history = []
        if state.phase_updates is None:
            state.phase_updates = {}
        return state

    def phase_count(self, phase):
        return self.phase_updates.get(phase, 0)

    def save(self, path, *, rank=0):
        """Only rank zero may publish the shared driver state."""
        if rank != 0:
            return False
        write_atomic(path, self.__dict__)
        return True


def resume_state(path, campaign_id, started_at):
    if Path(path).exists():
        state = DriverState.load(path)
        if state.campaign_id != campaign_id:
            raise ValueError("resume campaign identity differs")
        return state
    return DriverState.fresh(campaign_id, started_at)


def id_for_record(record):
    if not isinstance(record.get("id"), str) or not record["id"]:
        raise ValueError("every admitted record needs a stable id")
    return record["id"]


def schedule_for_stage(stage):
    if stage == "rft":
        return "rft_bootstrap"
    if stage == "rl":
        return "selected_joint_learning"
    if stage in ("64K", "128K", "256K"):
        return "selected_joint_learning"
    if stage == "evaluation":
        return "final_evaluation"
    return "admission"


def advance_time(state, now):
    if now < state.started_at:
        raise ValueError("campaign clock moved backwards")
    schedule = phase_schedule(state.started_at)
    validate_phase_schedule(schedule, now=now)
    deadline = schedule[-1]["end"]
    for item in schedule[:-1]:
        if item["start"] <= now < item["end"]:
            return item["name"], deadline
    raise ValueError("campaign has passed its final evaluation boundary")


def select_batch(records, state, *, count, allowed_domains=None):
    """Choose new records by least-covered target domain, preserving stable order."""
    if type(count) is not int or count < 1:
        raise ValueError("positive batch size required")
    seen = set(state.consumed_ids)
    available = []
    for record in records:
        cell = validate_record(record)
        identity = id_for_record(record)
        if identity in seen or (allowed_domains and cell[0] not in allowed_domains):
            continue
        available.append((cell, identity, record))
    selected = []
    covered = {domain: state.target_counts.get(domain, 0) for domain in TARGET_SHARES}
    while available and len(selected) < count:
        domain = least_covered_cell(covered)
        candidates = [item for item in available if item[0][0] == domain]
        if not candidates:
            # Do not starve a stage whose declared pool is intentionally specialist.
            candidates = available
        cell, identity, record = candidates[0]
        selected.append(record)
        available.remove((cell, identity, record))
        target_count = sum(hi - lo for lo, hi in record["loss_spans"])
        covered[cell[0]] = covered.get(cell[0], 0) + target_count
    if len(selected) != count:
        raise ValueError("not enough new records for the requested batch")
    return selected


def mark_update(state, records, *, checkpoint, metrics, now, path, phase="rft", rank=0):
    if rank != 0:
        return state
    if not checkpoint or not Path(checkpoint).is_file():
        raise ValueError("successful update requires a durable checkpoint")
    if not metrics or not metrics.get("tokens", 0):
        raise ValueError("successful update requires measured supervised tokens")
    state.consumed_ids.extend(id_for_record(record) for record in records)
    for record in records:
        cell = normalization_cell(record["capability_cell"])
        target_count = sum(hi - lo for lo, hi in record["loss_spans"])
        state.target_counts[cell[0]] = state.target_counts.get(cell[0], 0) + target_count
    state.best_checkpoint = str(checkpoint)
    state.phase_update += 1
    state.phase = phase
    state.phase_updates[phase] = state.phase_updates.get(phase, 0) + 1
    state.history.append(dict(checkpoint=str(checkpoint), sha256=file_sha256(checkpoint),
                              metrics=metrics, timestamp=float(now), phase=phase))
    state.save(path, rank=rank)
    return state


def run_rft(records, *, state_path, update_fn, batch_size, max_updates, now_fn=time.time,
            allowed_domains=None, rank=0):
    """Run bounded, resumable fresh RFT updates without replay epochs by default."""
    state = DriverState.load(state_path)
    current = state.phase_count("rft")
    if type(max_updates) is not int or max_updates < current:
        raise ValueError("RFT max_updates cannot be below the resumed update index")
    if max_updates == current:
        return state
    fresh_records = [row for row in records if row.get("replay") is not True]
    replay_records = [row for row in records if row.get("replay") is True]
    for _ in range(max_updates - current):
        now = now_fn()
        stage, _ = advance_time(state, now)
        if stage not in ("rft_bootstrap", "open_trajectory_curation"):
            raise ValueError("RFT phase deadline has passed: " + stage)
        # Alternate fresh and replay streams. Each update has one estimand and
        # records are never dropped merely because the other stream is larger.
        replay_turn = state.phase_count("rft") % 2 == 1
        pool = replay_records if replay_turn and replay_records else fresh_records
        if not pool:
            pool = replay_records or fresh_records
        batch = select_batch(pool, state, count=batch_size,
                             allowed_domains=allowed_domains)
        result = update_fn(batch, update_index=state.phase_count("rft"),
                           phase="rft", state=state)
        if not isinstance(result, dict):
            raise ValueError("update_fn must return checkpoint and metrics")
        mark_update(state, batch, checkpoint=result["checkpoint"],
                    metrics=result["metrics"], now=now, path=state_path, phase="rft", rank=rank)
    return state


def run_rollout_phase(groups, *, state_path, rollout_fn, update_fn, now_fn=time.time,
                       max_updates=1, rank=0):
    """Generate fresh groups, then train only their valid mixed-outcome records."""
    state = DriverState.load(state_path)
    current = state.phase_count("rl")
    if type(max_updates) is not int or max_updates < current:
        raise ValueError("RL max_updates cannot be below the resumed update index")
    if max_updates == current:
        return state
    for _ in range(max_updates - current):
        now = now_fn()
        stage, _ = advance_time(state, now)
        if stage != "selected_joint_learning":
            raise ValueError("RL phase has not started or has ended: " + stage)
        produced = rollout_fn(groups, update_index=state.rollout_cursor, state=state)
        if not isinstance(produced, dict) or not produced.get("records"):
            state.history.append(dict(event="zero_signal_rollout", timestamp=now,
                                      update_index=state.rollout_cursor,
                                      diagnostics=produced))
            state.rollout_cursor += 1
            state.save(state_path, rank=rank)
            continue
        records = produced["records"]
        for record in records:
            validate_record(record)
        result = update_fn(records, update_index=state.phase_count("rl"),
                           phase="rl", state=state, diagnostics=produced)
        mark_update(state, records, checkpoint=result["checkpoint"],
                    metrics=result["metrics"], now=now, path=state_path, phase="rl", rank=rank)
    return state
