"""Near-on-policy policy updates with exact masks and cell-weighted objectives."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
import math
import numpy as np

from .objectives import (grpo_token_loss, objective_weights,
                         stratified_token_normalizers, validated_targets)
from .packing import pack
from .train_rft import build_args, load_parent


def global_cell_counts(records, dist):
    local = stratified_token_normalizers(records, [record["capability_cell"] for record in records])
    if dist is None or not dist.on:
        return local
    global_counts = defaultdict(float)
    for part in dist.gather_objects(local):
        for cell, count in part.items():
            global_counts[cell] += count
    return dict(global_counts)


def old_logprobs(rows, model, reference, device):
    """Recompute pre-update and parent logprobs over identical assistant spans."""
    import torch
    from spark_cpt.rl_loss import token_logprobs
    from terminus.document_attention import DocumentLayout
    from .native import hidden_box
    boxes = (hidden_box(model), hidden_box(reference))
    with torch.no_grad():
        for row in rows:
            for name, network, box in (("old_logp", model, boxes[0]),
                                       ("ref_logp", reference, boxes[1])):
                inputs = torch.from_numpy(row["inputs"][None]).to(device)
                layout = DocumentLayout.from_cpu(row["positions"][None], row["segments"][None]).to(device)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    network(inputs, None, return_logits=False, document_layout=layout)
                if len(box) != 1:
                    raise RuntimeError("final hidden-state hook did not fire exactly once")
                hidden = box[0]
                box.clear()
                mask = torch.from_numpy(row["mask"][None]).to(device)
                target = torch.from_numpy(row["targets"][None]).to(device)
                validated_targets(target, mask, network.tok_embeddings.weight.shape[0])
                values = token_logprobs(hidden, network.tok_embeddings.weight, target, mask, chunk=512)
                full = torch.zeros(mask.shape, device=device)
                full[mask] = values
                row[name] = full[0].cpu().numpy()
                if name == "old_logp":
                    # Inserted closure tokens were never sampled: correction 1.
                    row["sampler_logp"] = np.where(row["forced"], row["old_logp"],
                                                   row["sampler_logp"]).astype(np.float32)
        model.clear_fp8_weight_cache()


def policy_update(args, model, reference, optimizer, records, *, config, device, dist=None):
    """One update over this rank's records with global per-cell normalization.

    Ranks may hold different strata. Their token counts and gradients are
    globally reduced before clipping and stepping; a zero-target global batch
    cannot advance AdamW through stale moments.
    """
    import torch
    from terminus.document_attention import DocumentLayout
    from .native import hidden_box
    import numpy as np
    counts = global_cell_counts(records, dist)
    weights = objective_weights(counts, config.get("shares"))
    rows = pack(records, args.pack_length, require_logp=True)
    tokens = sum(int(row["mask"].sum()) for row in rows)
    if dist is not None:
        tokens = dist.sum([float(tokens)], device)[0]
    if not tokens:
        return dict(tokens=0.0, skipped=True)
    old_logprobs(rows, model, reference, device)
    for group in optimizer.param_groups:
        group["lr"] = group["base_lr"] * config.get("lr_scale", 1.0)
    model.zero_grad(set_to_none=False)
    trained = [parameter for group in optimizer.param_groups for parameter in group["params"]]
    for parameter in trained:
        if parameter.grad is None:
            parameter.grad = torch.zeros_like(parameter)
    box = hidden_box(model)
    clip = config.get("grad_clip", 1.0)
    stats = defaultdict(float)
    observed = set()
    for row in rows:
        inputs = torch.from_numpy(row["inputs"][None]).to(device)
        layout = DocumentLayout.from_cpu(row["positions"][None], row["segments"][None]).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            model(inputs, None, return_logits=False, document_layout=layout)
        if len(box) != 1:
            raise RuntimeError("final hidden-state hook did not fire exactly once")
        hidden = box[0]
        box.clear()
        mask = torch.from_numpy(row["mask"][None]).to(device)
        target = torch.from_numpy(row["targets"][None]).to(device)
        old = torch.from_numpy(row["old_logp"][None]).to(device)
        behavior = torch.from_numpy(row["sampler_logp"][None]).to(device)
        advantage = torch.from_numpy(row["advantage"][None]).to(device)
        ref = torch.from_numpy(row["ref_logp"][None]).to(device)
        cell = tuple(row["capability_cell"])
        observed.add(cell)
        loss, metrics = grpo_token_loss(hidden, model.tok_embeddings.weight, target, mask,
            old, advantage, clip_low=config.get("clip_low", .2),
            clip_high=config.get("clip_high", .28), normalizer=counts[cell],
            ref_logp=ref, kl_coef=config.get("kl_coefficient", .005), chunk=512,
            behavior_logp=behavior, tis_cap=config.get("tis_cap", 2.0))
        (weights[cell] * loss).backward()
        count = int(metrics["tokens"])
        correction = metrics["correction"]
        stats["tokens"] += count
        stats["clip"] += float(metrics["clip_fraction"]) * count
        stats["ratio"] += float(metrics["mean_ratio"]) * count
        stats["kl"] += float(metrics["kl"]) * count
        stats["correction"] += float(correction.sum())
        stats["correction_square"] += float(correction.square().sum())
        del hidden, loss
    if observed - set(counts):
        raise RuntimeError("packed capability cell differs from normalized record")
    if dist is not None:
        dist.grads(trained)
    norm = torch.nn.utils.clip_grad_norm_(trained, clip, foreach=True)
    if not torch.isfinite(norm):
        raise RuntimeError("nonfinite policy gradient")
    model.clear_fp8_weight_cache()
    optimizer.step()
    model.clear_fp8_weight_cache()
    keys = ("tokens", "clip", "ratio", "kl", "correction", "correction_square")
    if dist is not None:
        totals = dist.sum([stats[key] for key in keys], device)
        stats.update(zip(keys, totals))
    total = max(stats["tokens"], 1.0)
    return dict(tokens=stats["tokens"], clip_fraction=stats["clip"] / total,
                mean_ratio=stats["ratio"] / total, kl=stats["kl"] / total,
                correction_mean=stats["correction"] / total,
                correction_ess_fraction=stats["correction"] ** 2 /
                    max(stats["tokens"] * stats["correction_square"], 1e-30),
                grad_norm=float(norm), cells={"/".join(cell): counts[cell] for cell in sorted(counts)})


def build_optimizer_for_rl(model, config):
    from spark_cpt.train import build_optimizer
    return build_optimizer(model, SimpleNamespace(train_rows_from=0,
        peak_lr=config["learning_rate"], weight_decay=config.get("weight_decay", 0.0)))


def main(argv=None):
    import argparse
    import json
    from .campaign import execution_config, verify_authorized_execution
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--records", required=True)
    args = parser.parse_args(argv)
    config = execution_config(json.loads(Path(args.config).read_text()))
    verify_authorized_execution(config)
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("RL native execution requires ROCm")
    from spark_cpt.rl_train import Dist
    from .native import require_mi300x
    torch.cuda.set_device(int(__import__("os").environ.get("LOCAL_RANK", 0)))
    require_mi300x(torch.device("cuda"))
    dist = Dist()
    if dist.world != 2:
        raise ValueError("two MI300X ranks required")
    device = torch.device("cuda")
    args_ns = build_args(config)
    model, recipe, parent = load_parent(args_ns, device)
    from spark_cpt.train import build_model
    reference, _ = build_model(args_ns, args_ns.pack_length + 8, path=args_ns.init)
    reference.load_state_dict(parent["model"], strict=True)
    reference.eval().requires_grad_(False)
    optimizer = build_optimizer_for_rl(model, config)
    records = [json.loads(line) for line in Path(args.records).open() if line.strip()]
    result = policy_update(args_ns, model, reference, optimizer, records,
                           config=config, device=device, dist=dist)
    if result.get("skipped"):
        raise RuntimeError("zero-target RL batch produced no checkpoint")
    from .admission import digest_path
    from .native import persist_update
    step = int(config.get("step", 0)) + 1
    checkpoint = persist_update(output=args_ns.output, step=step,
        model=model, optimizer=optimizer, dist=dist, device=device,
        config_sha256=config["config_sha256"], parent_sha256=digest_path(args_ns.weights),
        kind="rl", metrics=result,
        reserve_bytes=int(config.get("checkpoint_reserve_bytes", 0)))
    print(json.dumps(dict(result, checkpoint=checkpoint)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
