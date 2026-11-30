"""Which tokens carry Spark's FP8-forward gradient blow-up?

Residual-stream gradients at selected layer inputs, all-FP32 truth versus the all-FP8 hybrid model of
fp8_split_probe, compared token by token: error concentration and the top offending tokens.
"""
from __future__ import annotations

import argparse
import json

import torch

from spark_cpt import fp8_split_probe as split
from spark_cpt.fast_spark_check import PLAIN, text_batch

LAYERS = (0, 1, 2, 3, 4, 6, 8, 16, 27)


def capture(model, tokens, targets, layout, autocast):
    grads, hooks = {}, []
    for index in LAYERS:
        def pre(module, args, index=index):
            hidden = args[0]
            if hidden.requires_grad:
                hidden.register_hook(lambda g: grads.__setitem__(index, g.detach().float().reshape(-1, g.shape[-1]).clone()))
        hooks.append(model.layers[index].register_forward_pre_hook(pre))
    model.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
        result = model(tokens, targets, return_logits=False, document_layout=layout)
    (result["loss_sum"] / result["loss_tokens"]).backward()
    for hook in hooks:
        hook.remove()
    return grads


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--text", required=True)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--seed", type=int, default=3)
    args = parser.parse_args()
    import production.amd.attention
    import terminus.kernels
    import terminus.spark as spark

    tokens, targets, layout = text_batch(args.text, f"{args.checkpoint}/tokenizer.json", args.batch, 4096, args.seed)
    positions = layout.positions.reshape(-1).cpu() if hasattr(layout, "positions") else None
    flat_tokens = tokens.reshape(-1).cpu()
    flat_targets = targets.reshape(-1).cpu()

    spark.attention = terminus.kernels.attention
    exact = spark.load_spark_x26(args.checkpoint, device="cuda", dtype=torch.float32, attention_backend="sdpa_reference",
                                 linear_backend="torch", max_seq_len=4096, vocab_size=65536, residual_dtype="fp32",
                                 loss_backend="checkpoint", **PLAIN).train()
    truth = capture(exact, tokens, targets, layout, autocast=False)
    del exact
    torch.cuda.empty_cache()

    spark.attention = production.amd.attention.attention
    model = spark.load_spark_x26(args.checkpoint, device="cuda", dtype=torch.float32, attention_backend="rocm_aiter",
                                 linear_backend="torch", max_seq_len=4096, vocab_size=65536, **PLAIN).train()
    for label, switches in (("bf16", {}), ("all8", dict(fwd=True, dgrad=True, wgrad=True))):
        split.MODE.update({"fwd": False, "dgrad": False, "wgrad": False, **switches})
        split.install(model, 0)
        got = capture(model, tokens, targets, layout, autocast=True)
        for index in LAYERS:
            want, have = truth[index], got[index]
            error = (have - want).norm(dim=-1)
            share = error.square() / error.square().sum()
            top = share.topk(8)
            token_rel = error / want.norm(dim=-1).clamp_min(1e-30)
            print(json.dumps({"variant": label, "layer_input": index,
                              "rel": round(((have - want).norm() / want.norm()).item(), 4),
                              "norm_ratio": round((have.norm() / want.norm()).item(), 4),
                              "top8_error_share": round(top.values.sum().item(), 4),
                              "top64_error_share": round(share.topk(64).values.sum().item(), 4),
                              "tokens_rel_gt_1": int((token_rel > 1).sum().item()),
                              "median_token_rel": round(token_rel.median().item(), 4),
                              "top": [{"flat": i, "row": i // 4096, "col": i % 4096,
                                       "pos": None if positions is None else int(positions[i]),
                                       "tok": int(flat_tokens[i]), "target": int(flat_targets[i]),
                                       "share": round(s, 4), "truth_norm": float(f"{want[i].norm().item():.3g}"),
                                       "got_norm": float(f"{have[i].norm().item():.3g}")}
                                      for s, i in zip(top.values.tolist(), top.indices.tolist())]}), flush=True)
        del got


if __name__ == "__main__":
    main()
