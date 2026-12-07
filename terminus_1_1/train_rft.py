"""Bounded RFT/replay on the existing Spark model and optimizer contract."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import math

from .admission import digest_path
from .packing import pack


def build_args(config):
    if config.get("external_teacher") or config.get("allow_h100"):
        raise ValueError("external teacher and H100 are prohibited")
    required = ("init", "weights", "tokenizer", "output", "context")
    for key in required:
        if key not in config:
            raise ValueError("missing RFT config: " + key)
    context = config["context"]
    if type(context) is not int or context != 32768:
        raise ValueError("Terminus 1.1 uses the parent 32K contract")
    learning_rate = config.get("peak_lr", config.get("learning_rate"))
    if isinstance(learning_rate, bool) or not isinstance(learning_rate, (int, float)) or not 0 < learning_rate <= 1e-3:
        raise ValueError("finite positive post-training learning rate required")
    return SimpleNamespace(init=config["init"], weights=config["weights"],
        tokenizer=config["tokenizer"], output=config["output"],
        pack_length=context, microbatch=int(config.get("microbatch", 1)),
        portable=bool(config.get("portable", False)),
        precision=config.get("precision", "bf16"),
        activation_checkpointing=bool(config.get("activation_checkpointing", False)),
        grad_clip=float(config.get("grad_clip", 1.0)), peak_lr=float(learning_rate))


def load_parent(args, device):
    import torch
    from spark_cpt.train import build_model
    model, recipe = build_model(args, args.pack_length + 8)
    payload = torch.load(args.weights, map_location="cpu", mmap=True, weights_only=False)
    model.load_state_dict(payload["model"], strict=True)
    return model, recipe, payload


def update(args, model, optimizer, records, *, replay_coefficient=1.0, device,
           dist=None, lr_scale=1.0):
    """One global-token-mean CE update, or an explicitly replay-scaled update.

    RFT bootstrap passes coefficient 1. Replay alone may pass .15; mixed fresh
    and replay batches use separate updates so their estimands remain distinct.
    """
    import torch
    from spark_cpt.rl_loss import token_logprobs
    from terminus.document_attention import DocumentLayout
    from .native import hidden_box
    from .objectives import validated_targets
    if not math.isfinite(replay_coefficient) or not 0 < replay_coefficient <= 1:
        raise ValueError("replay coefficient must be in (0,1]")
    if not math.isfinite(lr_scale) or not 0 < lr_scale <= 1:
        raise ValueError("learning-rate scale must be in (0,1]")
    rows = pack(records, args.pack_length)
    target_count = sum(int(row["mask"].sum()) for row in rows)
    if dist is not None:
        target_count = dist.sum([float(target_count)], device)[0]
    if not target_count:
        return dict(tokens=0.0, skipped=True)
    for group in optimizer.param_groups:
        group["lr"] = group["base_lr"] * lr_scale
    model.zero_grad(set_to_none=False)
    trained = [parameter for group in optimizer.param_groups for parameter in group["params"]]
    for parameter in trained:
        if parameter.grad is None:
            parameter.grad = torch.zeros_like(parameter)
    box = hidden_box(model)
    ce_sum = 0.0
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
        validated_targets(target, mask, model.tok_embeddings.weight.shape[0])
        logp = token_logprobs(hidden, model.tok_embeddings.weight, target, mask, chunk=512)
        loss = -replay_coefficient * logp.sum() / target_count
        if not bool(torch.isfinite(loss)):
            raise RuntimeError("nonfinite RFT loss")
        ce_sum += float(-logp.detach().sum())
        loss.backward()
        del hidden, logp, loss
    if dist is not None:
        dist.grads(trained)
    norm = torch.nn.utils.clip_grad_norm_(trained, args.grad_clip, foreach=True)
    if not torch.isfinite(norm):
        raise RuntimeError("nonfinite RFT gradient")
    model.clear_fp8_weight_cache()
    optimizer.step()
    model.clear_fp8_weight_cache()
    total = dist.sum([ce_sum], device)[0] if dist is not None else ce_sum
    return dict(tokens=target_count, ce=total / target_count,
                grad_norm=float(norm), replay_coefficient=replay_coefficient)


def save_rft_checkpoint(path, model, optimizer, *, parent_sha256, recipe, state):
    from spark_cpt.train import save
    payload = dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                   parent_sha256=parent_sha256, recipe=recipe, state=state,
                   schema="terminus_1_1_rft_checkpoint_v1")
    save(Path(path), payload)
    return digest_path(path)


def main(argv=None):
    import argparse
    import json
    from .campaign import execution_config, verify_authorized_execution
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--train", required=True, help="external JSONL of accepted RFT records")
    args = parser.parse_args(argv)
    config = execution_config(json.loads(Path(args.config).read_text()))
    verify_authorized_execution(config)
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("RFT native execution requires ROCm")
    from spark_cpt.rl_train import Dist
    from .native import require_mi300x
    torch.cuda.set_device(int(__import__("os").environ.get("LOCAL_RANK", 0)))
    require_mi300x(torch.device("cuda"))
    dist = Dist()
    if dist.world != 2:
        raise ValueError("two MI300X ranks required")
    args_ns = build_args(config)
    device = torch.device("cuda")
    model, recipe, parent = load_parent(args_ns, device)
    from spark_cpt.train import build_optimizer
    optimizer = build_optimizer(model, SimpleNamespace(train_rows_from=0,
        peak_lr=args_ns.peak_lr, weight_decay=config.get("weight_decay", 0.0)))
    rows = [json.loads(line) for line in Path(args.train).open() if line.strip()]
    if any(row.get("replay") for row in rows) and not all(row.get("replay") for row in rows):
        raise ValueError("fresh RFT and replay require separate normalized updates")
    replay = bool(rows and all(row.get("replay") for row in rows))
    result = update(args_ns, model, optimizer, rows,
                    replay_coefficient=config.get("replay_coefficient", .15) if replay else 1.0,
                    device=device, dist=dist, lr_scale=config.get("lr_scale", 1.0))
    if result.get("skipped"):
        raise RuntimeError("zero-target RFT batch produced no checkpoint")
    from .native import persist_update
    step = int(config.get("step", 0)) + 1
    checkpoint = persist_update(output=args_ns.output, step=step,
        model=model, optimizer=optimizer, dist=dist, device=device,
        config_sha256=config["config_sha256"], parent_sha256=digest_path(args_ns.weights),
        kind="rft", metrics=result,
        reserve_bytes=int(config.get("checkpoint_reserve_bytes", 0)))
    print(json.dumps(dict(result, checkpoint=checkpoint)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
