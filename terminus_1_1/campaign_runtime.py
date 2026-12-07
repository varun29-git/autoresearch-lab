"""Native multi-update campaign runtime using Spark and the resumable driver."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from .campaign import execution_config, verify_authorized_execution
from .driver import DriverState, run_rft, run_rollout_phase
from .native import persist_update, require_mi300x, restore_exact_checkpoint
from .train_rft import build_args, load_parent, update as rft_update


def external_records(path):
    if not Path(path).is_file():
        raise ValueError("external admitted record file missing")
    return [json.loads(line) for line in Path(path).open(encoding="utf-8") if line.strip()]


def load_records_shards(paths):
    rows = []
    for path in paths:
        rows.extend(external_records(path))
    if not rows:
        raise ValueError("campaign record set is empty")
    return rows


def native_rft(config, records, *, rollout_fn=None):
    """Run bounded RFT and optional fresh-rollout RL on two MI300X ranks."""
    import torch
    from spark_cpt.rl_train import Dist
    from spark_cpt.train import build_optimizer
    from .train_rl import build_optimizer_for_rl, policy_update
    verify_authorized_execution(config)
    if not torch.cuda.is_available():
        raise RuntimeError("native campaign requires ROCm/MI300X")
    torch.cuda.set_device(int(__import__("os").environ.get("LOCAL_RANK", 0)))
    require_mi300x(torch.device("cuda"))
    dist = Dist()
    if dist.world != 2:
        raise ValueError("native campaign requires exactly two ranks")
    args = build_args(config)
    model, recipe, parent = load_parent(args, torch.device("cuda"))
    optimizer = build_optimizer(model, SimpleNamespace(train_rows_from=0,
        peak_lr=args.peak_lr, weight_decay=config.get("weight_decay", 0.0)))
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    state_path = output / "driver-state.json"
    if not state_path.exists():
        state = DriverState.fresh(config["campaign_id"], config.get("started_at", __import__("time").time()))
        state.save(state_path, rank=dist.rank)
    state = DriverState.load(state_path)
    dist.barrier()
    if dist.rank == 0 and state.best_checkpoint:
        expected = __import__("terminus_1_1.admission", fromlist=["digest_path"]).digest_path(state.best_checkpoint)
        recorded = state.history[-1]["sha256"] if state.history else expected
        if recorded != expected:
            raise ValueError("latest driver checkpoint digest changed")
    dist.barrier()
    resume_path = config.get("resume_checkpoint") or state.best_checkpoint
    resume_kind = None
    if resume_path:
        payload = __import__("torch").load(resume_path, map_location="cpu", mmap=True, weights_only=False)
        resume_kind = payload.get("kind")
        if resume_kind not in ("rft", "rl"):
            raise ValueError("checkpoint kind is not admitted for continuation")
        expected_step = state.phase_count(resume_kind)
        if payload.get("state", {}).get("step") != expected_step:
            raise ValueError("checkpoint step differs from the driver phase ledger")
        if resume_kind == "rft":
            restore_exact_checkpoint(resume_path, model, optimizer,
                config_sha256=config["config_sha256"], world_size=2,
                device=torch.device("cuda"), rank=dist.rank)
        elif state.phase_count("rl") == 0 and int(config.get("max_rft_updates", 0)) > state.phase_count("rft"):
            raise ValueError("cannot resume an RL checkpoint into a fresh RFT phase; use an explicit reviewed forward fork")
    parent_sha256 = __import__("terminus_1_1.admission", fromlist=["digest_path"]).digest_path(args.weights)

    def update_fn(batch, *, update_index, phase, state, diagnostics=None):
        replay = [row for row in batch if row.get("replay") is True]
        fresh = [row for row in batch if row.get("replay") is not True]
        if replay and fresh:
            raise ValueError("fresh and replay records must use separate normalized updates")
        warmup = config.get("warmup_updates", 10)
        lr_scale = min(1.0, (update_index + 1) / max(1, warmup))
        coefficient = config.get("replay_coefficient", .15) if replay else 1.0
        metrics = rft_update(args, model, optimizer, batch,
            replay_coefficient=coefficient, device=torch.device("cuda"), dist=dist,
            lr_scale=lr_scale)
        if metrics.get("skipped"):
            raise RuntimeError("zero-target RFT batch cannot be checkpointed")
        checkpoint = persist_update(output=args.output,
            step=update_index + 1, model=model, optimizer=optimizer, dist=dist,
            device=torch.device("cuda"), config_sha256=config["config_sha256"],
            parent_sha256=parent_sha256, kind="rft", metrics=metrics,
            reserve_bytes=int(config.get("checkpoint_reserve_bytes", 0)))
        return dict(checkpoint=checkpoint["path"], metrics=metrics)

    state = run_rft(records, state_path=state_path, update_fn=update_fn,
        batch_size=int(config.get("batch_records", 1)),
        max_updates=int(config.get("max_rft_updates", 1)),
        allowed_domains=config.get("allowed_domains"), rank=dist.rank)
    dist.barrier()

    if rollout_fn is not None and int(config.get("max_rl_updates", 0)):
        from .driver import advance_time
        stage, _ = advance_time(state, __import__("time").time())
        if stage != "selected_joint_learning":
            raise ValueError("RL phase has not started or has ended: " + stage)
        reference, _ = __import__("spark_cpt.train", fromlist=["build_model"]).build_model(
            args, args.pack_length + 8, path=args.init)
        reference.load_state_dict(parent["model"], strict=True)
        reference.eval().requires_grad_(False)
        rl_optimizer = build_optimizer_for_rl(model, config)
        if resume_path and resume_kind == "rl":
            # Continue RL with its own exact optimizer moments. RFT→RL instead
            # uses the RFT model as a forward-only initialization and a new RL optimizer.
            restore_exact_checkpoint(resume_path, model, rl_optimizer,
                config_sha256=config["config_sha256"], world_size=2,
                device=torch.device("cuda"), rank=dist.rank)

        def rl_update_fn(rows, *, update_index, phase, state, diagnostics):
            metrics = policy_update(args, model, reference, rl_optimizer, rows,
                config=config, device=torch.device("cuda"), dist=dist)
            if metrics.get("skipped"):
                raise RuntimeError("zero-target RL batch cannot be checkpointed")
            checkpoint = persist_update(output=args.output,
                step=state.phase_count("rl") + 1, model=model, optimizer=rl_optimizer,
                dist=dist, device=torch.device("cuda"),
                config_sha256=config["config_sha256"], parent_sha256=parent_sha256,
                kind="rl", metrics=metrics,
                reserve_bytes=int(config.get("checkpoint_reserve_bytes", 0)))
            return dict(checkpoint=checkpoint["path"], metrics=metrics)

        state = run_rollout_phase(config.get("rollout_groups", []),
            state_path=state_path, rollout_fn=rollout_fn, update_fn=rl_update_fn,
            max_updates=int(config["max_rl_updates"]), rank=dist.rank)
    dist.barrier()
    return state


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--records", nargs="+", required=True)
    args = parser.parse_args(argv)
    config = execution_config(json.loads(Path(args.config).read_text()))
    state = native_rft(config, load_records_shards(args.records))
    print(json.dumps(dict(phase=state.phase, updates=state.phase_update,
                          best_checkpoint=state.best_checkpoint), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
