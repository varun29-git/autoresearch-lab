#!/usr/bin/env python3
"""Audit the pinned Hugging Face checkpoints without downloading tensor payloads."""

import argparse
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import requests

ALTERNATE_DIRECTION = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(ALTERNATE_DIRECTION) not in sys.path:
    sys.path.insert(0, str(ALTERNATE_DIRECTION))

from compact.architecture import ArchitectureAuditError, architecture_inventory, validate_config
from compact.candidates import CANDIDATES, Candidate
from compact.checkpoints import SafetensorsError, fetch_json, fetch_repo_tree, open_safetensors, resolve_url
from compact.provenance import source_provenance


def _repo_files(candidate: Candidate, entries: list) -> list:
    files = []
    for entry in sorted(entries, key=lambda item: item.get("path", "")):
        if entry.get("type") != "file":
            continue
        path = entry.get("path")
        size = entry.get("size")
        oid = entry.get("oid")
        if not isinstance(path, str) or not isinstance(size, int) or not isinstance(oid, str):
            raise SafetensorsError(f"incomplete tree metadata for {candidate.repo_id}: {entry!r}")
        lfs = entry.get("lfs") or {}
        files.append(
            {
                "path": path,
                "size": size,
                "git_blob_oid": oid,
                "lfs_sha256": lfs.get("oid"),
                "lfs_size": lfs.get("size"),
                "resolve_url": resolve_url(candidate.repo_id, candidate.revision, path),
            }
        )
    return files


def audit_online_candidate(candidate: Candidate, session: requests.Session) -> dict:
    entries = fetch_repo_tree(candidate.repo_id, candidate.revision, session=session)
    repo_files = _repo_files(candidate, entries)
    by_path = {entry["path"]: entry for entry in repo_files}
    config_url = candidate.resolve_url("config.json")
    config = fetch_json(config_url, session=session)
    if not isinstance(config, dict):
        raise SafetensorsError(f"{candidate.candidate_id}: config.json must contain a JSON object")
    validate_config(candidate, config)

    shards = {}
    checkpoint_files = []
    for filename in candidate.checkpoint_filenames:
        metadata = by_path.get(filename)
        if metadata is None:
            raise SafetensorsError(f"{candidate.candidate_id}: official checkpoint {filename} is absent from the pinned tree")
        if not metadata["lfs_sha256"] or not re.fullmatch(r"[0-9a-f]{64}", metadata["lfs_sha256"]):
            raise SafetensorsError(f"{candidate.candidate_id}: {filename} lacks a valid LFS SHA-256 OID")
        if metadata["lfs_size"] != metadata["size"]:
            raise SafetensorsError(f"{candidate.candidate_id}: {filename} LFS/tree size mismatch")
        checkpoint = open_safetensors(
            metadata["resolve_url"],
            expected_size=metadata["size"],
            session=session,
        )
        if checkpoint.file_size != metadata["size"]:
            raise SafetensorsError(f"{candidate.candidate_id}: {filename} HTTP/tree size mismatch")
        shards[filename] = checkpoint
        checkpoint_files.append(
            {
                **metadata,
                "header_size": checkpoint.header_size,
                "payload_offset": checkpoint.data_start,
                "tensor_count": len(checkpoint.tensors),
                "bytes_read": checkpoint.source.bytes_read,
                "range_requests": [list(bounds) for bounds in checkpoint.source.requested_ranges],
                "format_metadata": checkpoint.metadata,
            }
        )

    inventory = architecture_inventory(candidate, shards)
    checkpoint_bytes_read = sum(item["bytes_read"] for item in checkpoint_files)
    expected_header_bytes = sum(8 + item["header_size"] for item in checkpoint_files)
    if checkpoint_bytes_read != expected_header_bytes:
        raise SafetensorsError(f"{candidate.candidate_id}: audit unexpectedly read tensor payload bytes")
    inventory.update(
        {
            "config": config,
            "config_url": config_url,
            "repo_files": repo_files,
            "checkpoint_files": checkpoint_files,
            "checkpoint_bytes_read": checkpoint_bytes_read,
            "tensor_payload_bytes_read": 0,
        }
    )
    return inventory


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--online", action="store_true", help="Read public HF tree metadata and safetensors headers")
    parser.add_argument("--output", type=Path, required=True, help="JSON report destination")
    args = parser.parse_args()
    if not args.online:
        parser.error("the actual-checkpoint audit requires --online")

    try:
        with requests.Session() as session:
            candidates = [audit_online_candidate(candidate, session) for candidate in CANDIDATES]
        report = {
            "schema_version": 1,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            **source_provenance([
                "Alternate direction/compact/candidates.py",
                "Alternate direction/compact/checkpoints.py",
                "Alternate direction/compact/architecture.py",
                "Alternate direction/compact/provenance.py",
                "Alternate direction/scripts/audit_candidates.py",
            ]),
            "audit_mode": "pinned_huggingface_tree_and_safetensors_headers_only",
            "candidate_order": [candidate.candidate_id for candidate in CANDIDATES],
            "candidates": candidates,
            "limitations": [
                "Only repository metadata, config.json, the 8-byte header length, and each JSON safetensors header were fetched; tensor payload bytes were not fetched.",
                "LFS SHA-256 values are official tree metadata, not hashes recomputed from checkpoint payloads.",
                "Header validation establishes storage layout and architecture, not numerical checkpoint integrity or model quality.",
                "Sensitivity labels are heuristics and are explicitly unmeasured; pruning and ternary eligibility are not quality claims.",
                "For tied A/B, output_head_parameters is logical while output_head_unique_parameters and its storage are zero; C has an independent output head.",
            ],
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    except (ArchitectureAuditError, SafetensorsError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"audit failed: {exc}\n")

    for candidate in candidates:
        counts = candidate["counts"]
        print(
            f"{candidate['candidate']}: {counts['physical_tensor_count']} tensors, "
            f"{counts['unique_total_parameters']} unique parameters, "
            f"{candidate['tensor_payload_bytes_read']} payload bytes read"
        )
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
