"""Serialize specialist checkpoint writes and preserve a configured free-space floor.

All writers on a shared volume must use the same lock. The reserve is an
operator-supplied byte count (for example the kubelet eviction floor), not a
percentage guessed from the filesystem's reported size.
"""
from __future__ import annotations

from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import shutil
import time


class CheckpointSpaceError(OSError):
    pass


def storage_bytes(payload):
    """Count tensor storage once, including views, without copying GPU tensors."""
    seen = set()

    def visit(value):
        if isinstance(value, dict):
            return sum(visit(v) for v in value.values())
        if isinstance(value, (list, tuple)):
            return sum(visit(v) for v in value)
        if hasattr(value, "untyped_storage"):
            storage = value.untyped_storage()
            key = (str(value.device), storage.data_ptr())
            if key not in seen:
                seen.add(key)
                return storage.nbytes()
        return 0

    return visit(payload)


@contextmanager
def checkpoint_lock(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def protected_save(save, path, payload, *, lock_path=None, reserve_bytes=None, buffer_bytes=None):
    """Admit an atomic save only when its temporary file fits above the reserve.

    Pruning is inside the shared lock and occurs only after the new checkpoint
    has committed. An unsafe save leaves the previous resume point intact and
    raises rather than filling the volume or deleting model artifacts.
    """
    path = Path(path)
    lock_path = Path(lock_path or os.environ.get("CI1_CHECKPOINT_LOCK", path.parent.parent / ".checkpoint.lock"))
    reserve = int(os.environ.get("CI1_CHECKPOINT_RESERVE_BYTES", "0")) if reserve_bytes is None else reserve_bytes
    buffer = int(os.environ.get("CI1_CHECKPOINT_BUFFER_BYTES", str(8 * 2**30))) if buffer_bytes is None else buffer_bytes
    if reserve < 0 or buffer < 0:
        raise ValueError("checkpoint reserve and buffer must be nonnegative")
    path.parent.mkdir(parents=True, exist_ok=True)
    with checkpoint_lock(lock_path):
        # PyTorch ZIP metadata/pickled Python state need space beyond raw storages.
        estimated = int(storage_bytes(payload) * 1.02) + 64 * 2**20
        free = shutil.disk_usage(path.parent).free
        receipt = {"time": time.time(), "pid": os.getpid(), "file": str(path),
                   "free_bytes": free, "estimated_bytes": estimated,
                   "reserve_bytes": reserve, "buffer_bytes": buffer}
        admitted = free >= reserve + buffer + estimated
        receipt["event"] = "save_admitted" if admitted else "save_blocked"
        with lock_path.with_suffix(".events.jsonl").open("a") as handle:
            handle.write(json.dumps(receipt) + "\n")
        if not admitted:
            raise CheckpointSpaceError(
                f"checkpoint blocked: {free} free bytes; need {estimated} for the temporary file "
                f"plus {reserve} reserve and {buffer} safety buffer; previous checkpoint retained")
        result = save(path, payload)
        if path.name.startswith("ckpt-") and path.suffix == ".pt":
            for old in sorted(path.parent.glob("ckpt-*.pt")):
                if old != path and old.name < path.name:
                    old.unlink()
        return result
