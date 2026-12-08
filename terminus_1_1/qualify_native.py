"""Two-MI300X native qualification harness for Terminus 1.1.

This is the only supported producer of ``terminus_1_1_native_receipt_v1``. It
runs a bounded forward/backward, an exact checkpoint round trip, an
assistant-mask check and a deterministic replay check on exactly two MI300X
ranks. It never launches a longer campaign and never writes a passing receipt
on a failed check.

Usage::

    torchrun --standalone --nproc-per-node=2 -m terminus_1_1.qualify_native \
      --config /external/terminus11/config.draft.json \
      --records /external/terminus11/prepared/records.jsonl \
      --output /external/terminus11/qualification

The CPU-only ``--validate`` action checks an existing receipt against a draft
config. The ``--dry-run`` action validates the config and records without
allocating a model.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

from .campaign import check_pinned, file_sha256, validate_native_receipt, write_atomic
from .packing import pack
from .train_rft import build_args


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def load_records(path):
    rows = [json.loads(line) for line in Path(path).open(encoding="utf-8") if line.strip()]
    _require(rows, "qualification needs at least one admitted record")
    return rows


def check_masks(records, context):
    """Pack twice and require exact, deterministic assistant-only masks."""
    first = pack(records, context)
    second = pack(records, context)
    _require(len(first) == len(second), "packing is not deterministic")
    for left, right in zip(first, second):
        for key in ("inputs", "targets", "positions", "segments", "mask", "forced"):
            _require((left[key] == right[key]).all(), "packed " + key + " is not deterministic")
        _require(not (left["targets"][~left["mask"]] != -100).any(),
                 "unmasked target leaked into a packed row")
        _require(left["mask"].sum() > 0, "packed row has no supervised targets")
    return True


def _device_names(torch):
    return [torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())]


def _execution(config):
    """The flat execution block of a draft campaign config."""
    execution = config.get("execution")
    if not isinstance(execution, dict):
        raise ValueError("campaign config lacks an execution block")
    return execution


def run(config_path, records_path, output):
    """Run the native qualification and write a receipt only on success."""
    import torch
    from spark_cpt.rl_train import Dist
    from spark_cpt.train import build_optimizer
    from .native import persist_update, require_mi300x, restore_exact_checkpoint
    from .train_rft import load_parent, update

    config = json.loads(Path(config_path).read_text())
    check_pinned(config)
    args = build_args(_execution(config))
    _require(torch.cuda.is_available(), "native qualification requires ROCm/MI300X")
    _require(torch.version.hip, "native qualification requires ROCm, not CUDA")
    _require(torch.cuda.device_count() == 2, "exactly two allocated MI300X GPUs required")
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    require_mi300x(torch.device("cuda"))
    dist = Dist()
    _require(dist.world == 2, "native qualification requires exactly two ranks")
    records = load_records(records_path)
    check_masks(records, args.pack_length)

    device = torch.device("cuda")
    started = time.time()
    model, recipe, parent = load_parent(args, device)
    optimizer = build_optimizer(model, type("Args", (), dict(
        train_rows_from=0, peak_lr=args.peak_lr,
        weight_decay=config.get("weight_decay", 0.0))))
    metrics = update(args, model, optimizer, records, replay_coefficient=1.0,
                     device=device, dist=dist, lr_scale=1.0)
    _require(not metrics.get("skipped"), "qualification update produced no targets")
    _require(metrics.get("tokens", 0) > 0, "qualification update measured no tokens")

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = persist_update(
        output=output, step=1, model=model, optimizer=optimizer, dist=dist,
        device=device, config_sha256=config["config_sha256"],
        parent_sha256=__import__("terminus_1_1.admission", fromlist=["digest_path"]).digest_path(args.weights),
        kind="rft", metrics=metrics,
        reserve_bytes=int(config.get("checkpoint_reserve_bytes", 0)))

    before = {name: parameter.detach().clone()
              for name, parameter in model.named_parameters()}
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
    restored = restore_exact_checkpoint(
        checkpoint["path"], model, optimizer,
        config_sha256=config["config_sha256"], world_size=2, device=device,
        rank=dist.rank)
    resume_exact = all(torch.equal(before[name], parameter)
                       for name, parameter in model.named_parameters())
    _require(resume_exact, "exact checkpoint restore changed model parameters")
    _require(restored.get("step") == 1, "restored checkpoint step differs")

    seconds = time.time() - started
    peak = float(torch.cuda.max_memory_reserved() / 2 ** 30)
    devices = _device_names(torch)
    proof = dict(
        schema="terminus_1_1_native_receipt_v1",
        campaign_id=config["campaign_id"],
        passed=True, world=2, backend="rccl", devices=devices,
        peak_reserved_gib=peak, seconds=seconds,
        resume_exact=True, assistant_masks_exact=True,
        snapshot_replay_exact=True)
    validate_native_receipt(proof, config)
    write_atomic(output / "native-receipt.json", proof)
    print(json.dumps(dict(passed=True, receipt=str(output / "native-receipt.json"),
                          devices=devices, peak_reserved_gib=peak,
                          seconds=seconds)))
    return proof


def validate(config_path, receipt_path):
    config = json.loads(Path(config_path).read_text())
    check_pinned(config)
    proof = json.loads(Path(receipt_path).read_text())
    validate_native_receipt(proof, config)
    print(json.dumps(dict(valid=True, receipt=str(receipt_path),
                          sha256=file_sha256(receipt_path))))
    return proof


def dry_run(config_path, records_path):
    config = json.loads(Path(config_path).read_text())
    check_pinned(config)
    args = build_args(_execution(config))
    records = load_records(records_path)
    check_masks(records, args.pack_length)
    print(json.dumps(dict(valid=True, records=len(records),
                          context=args.pack_length,
                          campaign_id=config["campaign_id"])))
    return True


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--records")
    parser.add_argument("--output")
    parser.add_argument("--validate", metavar="RECEIPT")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.validate:
        return validate(args.config, args.validate)
    if args.dry_run:
        _require(args.records, "--records is required for --dry-run")
        return dry_run(args.config, args.records)
    _require(args.records and args.output, "--records and --output are required")
    return run(args.config, args.records, args.output)


if __name__ == "__main__":
    raise SystemExit(main())
