"""Where does Spark's FP8 gradient blow-up come from: the FP8 forward, the FP8 dgrad or the FP8 wgrad?

Hybrid linears for the four projections (qkv, o, gate_up, down) on the plain BF16 model:
- fwd8: FP8 block-scaled forward, exact (BF16-input, FP32-accumulate) backward at the FP8 point;
- dgrad8 / wgrad8: BF16 forward, one backward role in FP8 (the other exact);
- bwd8: BF16 forward, both backward roles in FP8;
- all8: everything FP8 (matches production DenseFP8);
with optional per-layer limits so FP8 runs only in layers >= ``first_fp8_layer``.
Per-layer gradient error versus an all-FP32 run on real text.
"""
from __future__ import annotations

import argparse
import json

import torch
import torch.nn.functional as F

from production.amd import backend
from spark_cpt.fast_spark_check import PLAIN, run_model, text_batch
from spark_cpt.fp8_fusion_check import fp32_truth
from spark_cpt.fp8_truth_groups import by_layer

MODE = {"fwd": False, "dgrad": False, "wgrad": False}


class _Hybrid(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w):
        flat = x.reshape(-1, x.shape[-1])
        wb = w.to(torch.bfloat16)
        if MODE["fwd"]:
            rows, _ = backend.quantize_directions(flat)
            y = backend.gemm(rows, backend.quantize_weight(w)[0], backend="rocm_fp8_te", role="forward",
                             weight_shape=w.shape)
        else:
            y = flat @ wb.T
        ctx.save_for_backward(flat, w)
        ctx.shape = x.shape
        return y.view(*x.shape[:-1], w.shape[0])

    @staticmethod
    def backward(ctx, grad):
        flat, w = ctx.saved_tensors
        g = grad.reshape(-1, w.shape[0]).to(torch.bfloat16)
        if MODE["dgrad"]:
            rows, _ = backend.quantize_directions(g, eps=0.0)
            dx = backend.gemm(rows, backend.quantize_weight(w, transposed=True)[1], backend="rocm_fp8_te",
                              role="dgrad", weight_shape=w.shape)
        else:
            dx = (g.float() @ w.to(torch.bfloat16).float()).to(torch.bfloat16)
        if MODE["wgrad"]:
            gt = backend.quantize_directions(g, rowwise=False, transposed=True, eps=0.0)[1]
            xt = backend.quantize_directions(flat, rowwise=False, transposed=True)[1]
            dw = backend.gemm(gt, xt, backend="rocm_fp8_te", rhs_group_size=1, out_dtype=torch.float32,
                              role="wgrad", weight_shape=w.shape)
        else:
            dw = g.float().T @ flat.float()
        return dx.view(ctx.shape), dw


_PLAIN_FORWARD = None


def install(model, first_fp8_layer, bf16=()):
    global _PLAIN_FORWARD
    from terminus.model import BitLinear

    if _PLAIN_FORWARD is None:
        _PLAIN_FORWARD = BitLinear.forward
    plain = _PLAIN_FORWARD

    def forward(self, values, activation_rows=None):
        if getattr(self, "_hybrid", False):
            return _Hybrid.apply(values.to(torch.bfloat16), self.weight)
        return plain(self, values, activation_rows)

    BitLinear.forward = forward
    for index, layer in enumerate(model.layers):
        for name, module in layer.named_modules():
            if isinstance(module, BitLinear):
                kept = any(index == i and name.endswith(suffix) for i, suffix in bf16)
                module._hybrid = index >= first_fp8_layer and not kept


def outliers(model, tokens, layout, layers=range(6)):
    from terminus.model import BitLinear

    stats = {}
    hooks = []
    for index in layers:
        for name, module in model.layers[index].named_modules():
            if isinstance(module, BitLinear):
                def hook(module, inputs, output, key=f"{index}.{name}"):
                    x = inputs[0].detach().float().reshape(-1, inputs[0].shape[-1])
                    blocks = x.abs().view(x.shape[0], -1, 128)
                    amax = blocks.amax(-1, keepdim=True)
                    crushed = ((blocks < amax * 2.0 ** -9) & (blocks > 0)).float().mean().item()
                    row_amax = x.abs().amax(-1)
                    top = row_amax.topk(3)
                    stats[key] = {"in_amax": round(x.abs().max().item(), 1),
                                  "in_rms": round(x.square().mean().sqrt().item(), 3),
                                  "top_rows": top.indices.tolist(), "top_row_amax": [round(v, 1) for v in top.values.tolist()],
                                  "block_amax_over_rms_p99.99": round((amax.flatten() / x.square().mean().sqrt()).quantile(0.9999).item(), 1),
                                  "frac_below_fp8_range": round(crushed, 5),
                                  "out_amax": round(output.detach().abs().max().item(), 1)}
                hooks.append(module.register_forward_hook(hook))
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        MODE.update({"fwd": False, "dgrad": False, "wgrad": False})
        install(model, 99)
        model(tokens, return_logits=False, document_layout=layout)
    for hook in hooks:
        hook.remove()
    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--text", required=True)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--seed", type=int, default=3)
    args = parser.parse_args()
    import production.amd.attention
    import terminus.spark as spark

    tokens, targets, layout = text_batch(args.text, f"{args.checkpoint}/tokenizer.json", args.batch, 4096, args.seed)
    truth_loss, truth = fp32_truth(args.checkpoint, tokens, targets, layout)
    spark.attention = production.amd.attention.attention
    model = spark.load_spark_x26(args.checkpoint, device="cuda", dtype=torch.float32, attention_backend="rocm_aiter",
                                 linear_backend="torch", max_seq_len=4096, vocab_size=65536, **PLAIN).train()
    for key, value in outliers(model, tokens, layout).items():
        print(json.dumps({"outlier": key, **value}), flush=True)
    full = dict(fwd=True, dgrad=True, wgrad=True)
    projections = ("qkv_proj", "o_proj", "gate_up_proj", "down_proj")
    variants = [(f"all8_bf16_layer{i}", full, 0, tuple((i, p) for p in projections)) for i in range(4)]
    variants += [(f"all8_bf16_{p}_layers0-3", full, 0, tuple((i, p) for i in range(4))) for p in projections]
    for label, switches, first, bf16 in variants:
        MODE.update({"fwd": False, "dgrad": False, "wgrad": False, **switches})
        install(model, first, bf16)
        loss, grads = run_model(model, tokens, targets, layout)
        flat = torch.cat([grads[n].flatten() for n in truth])
        want = torch.cat([truth[n].flatten() for n in truth])
        layers = by_layer(grads, truth)
        print(json.dumps({label: {"loss": round(loss, 5), "truth_loss": round(truth_loss, 5),
                                  "global_rel": round(((flat - want).norm() / want.norm()).item(), 4),
                                  "global_cos": round(F.cosine_similarity(flat, want, dim=0).item(), 4),
                                  "layers_0_7": {k: layers[k] for k in ("tok_embeddings.weight", *map(str, range(8)))},
                                  "layers_8_27_max_rel": max(layers[str(i)][0] for i in range(8, 28))}}), flush=True)
        del grads, flat, want


if __name__ == "__main__":
    main()
