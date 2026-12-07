"""Native Spark integration lifetime, device, and exact-state persistence helpers."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace

from .campaign import file_sha256, write_atomic


def hidden_box(model):
    """Register one final-hidden hook per model, reusing its cleared box."""
    from spark_cpt.train import final_hidden
    box = getattr(model, "_terminus_1_1_hidden_box", None)
    if box is None:
        box = final_hidden(model)
        setattr(model, "_terminus_1_1_hidden_box", box)
    return box


def require_mi300x(device):
    """Fail before model allocation on CUDA/H100 or an unproven ROCm device."""
    import torch
    if device.type != "cuda" or not torch.version.hip:
        raise RuntimeError("Terminus 1.1 native execution requires ROCm/MI300X")
    index = device.index if device.index is not None else torch.cuda.current_device()
    name = torch.cuda.get_device_name(index).casefold()
    if "mi300" not in name or "h100" in name:
        raise RuntimeError("native execution is restricted to MI300X; H100 and other GPUs are prohibited")


def exact_checkpoint(path, model, optimizer, *, state, rank_states, world_size,
                     config_sha256, parent_sha256, kind):
    """Atomically save unmodified model/optimizer moments and all rank RNG states."""
    import torch
    from spark_cpt.train import save
    if kind not in ("rft", "rl") or world_size != 2 or len(rank_states) != 2:
        raise ValueError("exact two-rank Terminus 1.1 checkpoint contract required")
    if [item["rank"] for item in rank_states] != [0, 1]:
        raise ValueError("rank RNG state missing or reordered")
    path = Path(path)
    if path.exists() or path.is_symlink():
        raise ValueError("checkpoint must be a new regular file")
    payload = dict(schema="terminus_1_1_exact_checkpoint_v1", kind=kind,
        model=model.state_dict(), optimizer=optimizer.state_dict(),
        state=copy.deepcopy(state), rank_states=copy.deepcopy(rank_states),
        world_size=world_size, config_sha256=config_sha256,
        parent_sha256=parent_sha256, optimizer_precision="unmodified")
    save(path, payload)
    return dict(path=str(path), sha256=file_sha256(path), bytes=path.stat().st_size,
                optimizer_precision="unmodified")


def persist_update(*, output, step, model, optimizer, dist, device, config_sha256,
                   parent_sha256, kind, metrics, reserve_bytes=0):
    """Coordinated rank-zero durable save and event publication.

    Every rank participates in RNG gathering and the publication verdict. The
    checkpoint is a forward/update boundary; exact resume must be implemented
    and natively qualified before it is claimed by a longer campaign.
    """
    import torch
    from spark_cpt.opd_checkpoint import rank_rng
    from specialist_rl.checkpoint_io import storage_bytes
    from .campaign import disk_admission
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    rank_states = dist.gather_objects(dict(rank=dist.rank, rng=rank_rng(device)))
    payload_size = int(storage_bytes(dict(model=model.state_dict(),
        optimizer=optimizer.state_dict(), state={"step": step})) * 1.02) + 64 * 2 ** 20
    disk_admission(output, reserve_bytes=reserve_bytes, estimated_bytes=payload_size)
    verdict = [None]
    if dist.rank == 0:
        try:
            path = output / f"{kind}-{step:08d}.pt"
            checkpoint = exact_checkpoint(path, model, optimizer,
                state=dict(step=step, metrics=metrics), rank_states=rank_states,
                world_size=dist.world, config_sha256=config_sha256,
                parent_sha256=parent_sha256, kind=kind)
            event = dict(schema="terminus_1_1_event_v1", event="checkpoint",
                config_sha256=config_sha256, step=step, kind=kind, **checkpoint)
            events = output / "events.jsonl"
            with events.open("a", encoding="utf-8") as target:
                target.write(json.dumps(event, allow_nan=False) + "\n")
                target.flush()
                import os
                os.fsync(target.fileno())
            verdict[0] = dict(ok=True, checkpoint=checkpoint)
        except Exception as error:
            verdict[0] = dict(ok=False, error=type(error).__name__ + ": " + str(error))
    if dist.on:
        dist.dist.broadcast_object_list(verdict, src=0)
    if not verdict[0]["ok"]:
        raise RuntimeError("coordinated checkpoint failure: " + verdict[0]["error"])
    return verdict[0]["checkpoint"]


def restore_exact_checkpoint(path, model, optimizer, *, config_sha256, world_size, device, rank=None):
    """Restore exact state for an explicitly qualified continuation."""
    import torch
    from spark_cpt.opd_checkpoint import restore_rng
    payload = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    if (payload.get("schema") != "terminus_1_1_exact_checkpoint_v1"
            or payload.get("config_sha256") != config_sha256
            or payload.get("world_size") != world_size):
        raise ValueError("exact checkpoint identity differs")
    model.load_state_dict(payload["model"], strict=True)
    optimizer.load_state_dict(payload["optimizer"])
    states = payload["rank_states"]
    if rank is None:
        rank = device.index if device.index is not None else (
            torch.cuda.current_device() if device.type == "cuda" else 0)
    if type(rank) is not int or not 0 <= rank < len(states):
        raise ValueError("invalid checkpoint rank")
    restore_rng(states[rank]["rng"], device)
    return payload["state"]
