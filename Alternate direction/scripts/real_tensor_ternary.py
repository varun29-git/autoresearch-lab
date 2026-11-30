#!/usr/bin/env python3
"""Measure direct/calibrated ternary errors on real pinned tensor payloads."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

import numpy as np

ALTERNATE_DIRECTION = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(ALTERNATE_DIRECTION) not in sys.path:
    sys.path.insert(0, str(ALTERNATE_DIRECTION))

from compact.candidates import CANDIDATES
from compact.checkpoints import fetch_repo_tree, open_safetensors
from compact.provenance import source_provenance
from compact.ternary import calibrate_activation_aware, quantize_ternary, relative_frobenius_error

SELECTIONS = {
    "A": ["model.layers.0.self_attn.q_proj.weight",
          "model.layers.27.self_attn.q_proj.weight",
          "model.layers.0.mlp.down_proj.weight"],
    "B": ["model.layers.0.self_attn.q_k_v_proj.weight",
          "model.layers.27.self_attn.q_k_v_proj.weight",
          "model.layers.0.mlp.down_proj.weight"],
    "C": ["model.layers.0.self_attn.q_proj.weight",
          "model.layers.41.self_attn.q_proj.weight",
          "model.layers.0.mlp.down_proj.weight"],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=ALTERNATE_DIRECTION / "results" / "real_tensor_ternary.json")
    parser.add_argument("--block-size", type=int, default=128)
    args = parser.parse_args()
    started = time.monotonic()
    records = []
    rng = np.random.default_rng(20261118)
    for candidate in CANDIDATES:
        entries = fetch_repo_tree(candidate.repo_id, candidate.revision)
        files = {entry["path"]: entry for entry in entries if entry.get("type") == "file"}
        shards = {}
        for name in SELECTIONS[candidate.candidate_id]:
            for filename in candidate.checkpoint_filenames:
                if filename not in shards:
                    metadata = files[filename]
                    shards[filename] = open_safetensors(
                        candidate.resolve_url(filename), expected_size=metadata["size"])
                checkpoint = shards[filename]
                if name not in checkpoint.tensors:
                    continue
                tensor_started = time.monotonic()
                weight = checkpoint.read_tensor(name).astype(np.float32)
                direct = quantize_ternary(weight, mode="block", block_size=args.block_size)
                restored = direct.dequantize()
                direct_error = relative_frobenius_error(weight, restored)
                x = rng.standard_normal((32, weight.shape[1]), dtype=np.float32)
                calibration = calibrate_activation_aware(
                    weight, x, mode="block", block_size=args.block_size, objective="logit")
                calibrated = quantize_ternary(
                    weight, mode="block", block_size=args.block_size,
                    scale_multiplier=calibration.selected_multiplier)
                calibrated_error = relative_frobenius_error(weight, calibrated.dequantize())
                packed = direct.pack()
                np.testing.assert_array_equal(packed.unpack(), direct.codes)
                records.append({
                    "candidate": candidate.candidate_id,
                    "repo_id": candidate.repo_id,
                    "checkpoint_revision": candidate.revision,
                    "tensor": name,
                    "shard": filename,
                    "shape": list(weight.shape),
                    "source_dtype": "BF16",
                    "value_statistics": {
                        "mean": float(weight.mean(dtype=np.float64)),
                        "std": float(weight.std(dtype=np.float64)),
                        "mean_abs": float(np.abs(weight).mean(dtype=np.float64)),
                        "max_abs": float(np.abs(weight).max()),
                        "fraction_abs_gt_3std": float((np.abs(weight) > 3 * weight.std()).mean()),
                    },
                    "block_size": args.block_size,
                    "direct": {
                        "method": "absmean threshold and scale",
                        "weight_relative_frobenius_error": direct_error,
                        "zero_fraction": float((direct.codes == 0).mean()),
                        "packed_code_bytes": int(packed.data.size),
                        "scale_bytes": int(packed.scales.nbytes),
                    },
                    "activation_aware_calibration": {
                        "selected_multiplier": calibration.selected_multiplier,
                        "weight_relative_frobenius_error": calibrated_error,
                        "selected_metrics": calibration.selected,
                        "representative_activations": "32 deterministic standard-normal rows; not model calibration data",
                    },
                    "wall_seconds": time.monotonic() - tensor_started,
                    "scope": "real weight tensor with synthetic activation microbenchmark; not full-model quality",
                })
                print(candidate.candidate_id, name, f"direct={direct_error:.5f}",
                      f"calibrated={calibrated_error:.5f}", flush=True)
                break
            else:
                raise FileNotFoundError(f"selected tensor {name} is absent from every shard for {candidate.candidate_id}")
    expected_tensor_count = sum(len(names) for names in SELECTIONS.values())
    if len(records) != expected_tensor_count:
        raise RuntimeError(f"incomplete tensor evidence: expected {expected_tensor_count}, got {len(records)}")
    report = {
        "experiment_id": "T0-T1-real-tensor-slices-v2",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        **source_provenance([
            "Alternate direction/compact/candidates.py",
            "Alternate direction/compact/checkpoints.py",
            "Alternate direction/compact/ternary.py",
            "Alternate direction/compact/provenance.py",
            "Alternate direction/scripts/real_tensor_ternary.py",
        ]),
        "hardware": "local CPU only; no GPU or cloud resource",
        "tensor_payloads": "actual pinned BF16 checkpoint values read by HTTP range",
        "wall_seconds": time.monotonic() - started,
        "records": records,
        "limitations": [
            "Nine tensors are not a full-model sensitivity or quality evaluation.",
            "Calibration uses synthetic standard-normal activations, not multilingual model activations.",
            "No QAT, teacher recovery, logit divergence, inference speed, or device memory was measured.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
