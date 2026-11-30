"""Source revision and exact-file provenance for dirty or clean worktrees."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


def source_provenance(relative_paths):
    root = REPOSITORY_ROOT
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=root, text=True).strip())
    files = {}
    for relative in relative_paths:
        path = root / relative
        files[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    canonical = json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
    return {
        "source_commit": commit,
        "source_tree_dirty": dirty,
        "source_files": files,
        "source_implementation_sha256": hashlib.sha256(canonical).hexdigest(),
        "source_provenance_note": (
            "The commit alone does not reproduce a dirty/untracked implementation; "
            "use source_files and source_implementation_sha256."
        ),
    }
