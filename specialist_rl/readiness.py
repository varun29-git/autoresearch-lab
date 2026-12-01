"""Prepared, hash-bound training-launch manifests without duplicating candidate rows."""
from __future__ import annotations

import json
import os
from pathlib import Path

from specialist_rl.common import file_hash, read_jsonl
from specialist_rl.rebuild import decode_prompt
from specialist_rl.validate import audit_rows

SCHEMA = "specialist_rl_training_launch_v1"
ONLINE_POLICY = "online_zero_variance"
OFFLINE_POLICY = "offline_passrate_filtered"


def write_json_atomic(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    os.replace(temporary, path)


def _audit_artifact(root, split, expected, tokenizer):
    path = root / f"{split}.jsonl"
    if not path.is_file():
        raise ValueError(f"missing {split} artifact: {path}")
    actual_hash = file_hash(path)
    if expected.get("sha256") != actual_hash:
        raise ValueError(f"{split} artifact hash does not match its candidate manifest")

    rows = []
    for row in read_jsonl([path]):
        row["split"] = split
        if tokenizer is not None and row["pool"] in ("math", "science"):
            row["text"] = decode_prompt(tokenizer, row)
        rows.append(row)
    if expected.get("rows") != len(rows):
        raise ValueError(f"{split} row count does not match its candidate manifest")
    report = audit_rows(rows)
    return {
        "path": f"{split}.jsonl",
        "rows": len(rows),
        "sha256": actual_hash,
    }, report, rows


def prepare_launch(input_dir, output, tokenizer=None, tokenizer_path=None):
    if tokenizer_path is None:
        raise ValueError("preparation requires the exact tokenizer used to encode the prompts")
    root = Path(input_dir)
    candidate_path = root / "manifest.json"
    candidate = json.loads(candidate_path.read_text())
    if candidate.get("schema") != "specialist_rl_candidate_v1":
        raise ValueError("input is not a specialist candidate")
    if not candidate.get("structural_ready"):
        raise ValueError("candidate manifest is not structurally ready")

    artifacts, audits, selected = {}, {}, {}
    for split in ("train", "heldout"):
        expected = candidate.get("artifacts", {}).get(split)
        if not isinstance(expected, dict):
            raise ValueError(f"candidate manifest lacks {split} artifact evidence")
        artifacts[split], audits[split], selected[split] = _audit_artifact(root, split, expected, tokenizer)

    overlap = {row["id"] for row in selected["train"]} & {row["id"] for row in selected["heldout"]}
    if overlap:
        raise ValueError(f"train/held-out ID overlap: {len(overlap)} rows")
    structural_ready = all(report["structural_ready"] and report["rows"] > 0 for report in audits.values())
    if not structural_ready:
        raise ValueError(f"prepared launch has structural errors: { {split: report['errors'] for split, report in audits.items()} }")
    supplied_policy = candidate.get("selection_policy")
    if supplied_policy is None:
        policy = ONLINE_POLICY
    elif supplied_policy in (ONLINE_POLICY, OFFLINE_POLICY):
        policy = supplied_policy
    else:
        raise ValueError(f"unknown candidate selection policy: {supplied_policy}")
    manifest = {
        "schema": SCHEMA,
        "selection_policy": policy,
        "structural_ready": True,
        "training_data_ready": True,
        "release_ready": False,
        "data_root": str(root.resolve()),
        "tokenizer": {
            "path": str(Path(tokenizer_path).resolve()),
            "sha256": file_hash(tokenizer_path),
        },
        "candidate": {
            "path": str(root.resolve()),
            "manifest_sha256": file_hash(candidate_path),
        },
        "artifacts": artifacts,
        "audits": audits,
        "remaining_gates": [
            "intended-GPU strict checkpoint-load/train/resume smoke test",
            "post-training absolute accuracy/EOS/loop release gates",
        ],
    }
    write_json_atomic(output, manifest)
    return manifest


def load_launch(path):
    manifest = json.loads(Path(path).read_text())
    if manifest.get("schema") != SCHEMA:
        raise ValueError("invalid specialist training-launch manifest schema")
    if manifest.get("selection_policy") not in (ONLINE_POLICY, OFFLINE_POLICY):
        raise ValueError("unknown difficulty-selection policy")
    if not manifest.get("structural_ready") or not manifest.get("training_data_ready"):
        raise ValueError("training data is not launch-ready")
    if not isinstance(manifest.get("release_ready"), bool):
        raise ValueError("release readiness must be explicit")
    tokenizer = manifest.get("tokenizer", {})
    if not isinstance(tokenizer, dict) or len(tokenizer.get("sha256", "")) != 64:
        raise ValueError("launch manifest lacks tokenizer hash evidence")
    return manifest


def artifact_paths(manifest, data_root=None):
    if data_root is None and "data_root" not in manifest:
        return {split: info["path"] for split, info in manifest["artifacts"].items()}
    root = Path(data_root) if data_root is not None else Path(manifest["data_root"])
    return {split: str(root / Path(info["path"]).name) for split, info in manifest["artifacts"].items()}


def verify_artifacts(manifest, train, heldout, verify_hashes=True):
    supplied = {"train": train, "heldout": heldout}
    if Path(train).parent.resolve() != Path(heldout).parent.resolve():
        raise ValueError("train and held-out artifacts must share one data root")
    for split, value in supplied.items():
        expected = manifest.get("artifacts", {}).get(split)
        if not isinstance(expected, dict):
            raise ValueError(f"launch manifest lacks {split} artifact")
        path = Path(value)
        if "," in value or path.name != f"{split}.jsonl":
            raise ValueError(f"{split} path does not match the prepared launch manifest")
        if not path.is_file():
            raise ValueError(f"missing {split} artifact: {path}")
        if verify_hashes and file_hash(path) != expected["sha256"]:
            raise ValueError(f"{split} artifact hash differs from the prepared launch manifest")
        with path.open() as handle:
            rows = sum(bool(line.strip()) for line in handle)
        if rows != expected["rows"]:
            raise ValueError(f"{split} row count differs from the prepared launch manifest")
    return True
