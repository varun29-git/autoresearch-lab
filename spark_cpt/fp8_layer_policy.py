"""Which per-layer FP8 policy keeps Spark's gradients faithful across batches?

Policies assign each layer (fwd, dgrad, wgrad) precisions for its four projections; every policy is scored
against an all-FP32 truth on several real-text batches: global cosine / relative error, worst parameter-group
norm ratio, and embedding error.
"""
from __future__ import annotations

import argparse
import json

import torch
import torch.nn.functional as F

from production.amd import backend
from spark_cpt.fast_spark_check import PLAIN, run_model, text_batch
from spark_cpt.fp8_fusion_check import fp32_truth
from spark_cpt.fp8_truth_groups import by_group


def _rowwise(x, eps):
    """Per-row FNUZ codes and FP32 scales (amax / 240) over the whole row."""
    scale = (x.float().abs().amax(dim=1, keepdim=True).clamp_min(eps) / 240.0).clamp_min(1.1754943508222875e-38)
    return (x.float() / scale).clamp(-240.0, 240.0).to(torch.float8_e4m3fnuz), scale


def _row_gemm(a, b, eps):
    """a @ b.T with one scale per row of a and per row of b (rowwise hipBLASLt FP8)."""
    aq, scale_a = _rowwise(a, eps)
    bq, scale_b = _rowwise(b, 0.0)
    return torch._scaled_mm(aq, bq.T, scale_a=scale_a, scale_b=scale_b.T, out_dtype=torch.bfloat16)


class _Hybrid(torch.autograd.Function):
    """Modes per role: False / "bf16", True / "block" (128-block TE, production recipe), "row" (rowwise)."""

    @staticmethod
    def forward(ctx, x, w, fwd, dgrad, wgrad):
        flat = x.reshape(-1, x.shape[-1])
        if fwd == "row":
            y = _row_gemm(flat, w, 1e-5)
        elif fwd:
            rows, _ = backend.quantize_directions(flat)
            y = backend.gemm(rows, backend.quantize_weight(w)[0], backend="rocm_fp8_te", role="forward",
                             weight_shape=w.shape)
        else:
            y = flat @ w.to(torch.bfloat16).T
        ctx.save_for_backward(flat, w)
        ctx.shape, ctx.dgrad, ctx.wgrad = x.shape, dgrad, wgrad
        return y.view(*x.shape[:-1], w.shape[0])

    @staticmethod
    def backward(ctx, grad):
        flat, w = ctx.saved_tensors
        g = grad.reshape(-1, w.shape[0]).to(torch.bfloat16)
        if ctx.dgrad == "row":
            dx = _row_gemm(g, w.T.contiguous(), 0.0)
        elif ctx.dgrad:
            rows, _ = backend.quantize_directions(g, eps=0.0)
            dx = backend.gemm(rows, backend.quantize_weight(w, transposed=True)[1], backend="rocm_fp8_te",
                              role="dgrad", weight_shape=w.shape)
        else:
            dx = (g.float() @ w.to(torch.bfloat16).float()).to(torch.bfloat16)
        if ctx.wgrad:
            gt = backend.quantize_directions(g, rowwise=False, transposed=True, eps=0.0)[1]
            xt = backend.quantize_directions(flat, rowwise=False, transposed=True)[1]
            dw = backend.gemm(gt, xt, backend="rocm_fp8_te", rhs_group_size=1, out_dtype=torch.float32,
                              role="wgrad", weight_shape=w.shape)
        else:
            dw = torch.mm(g.T, flat.to(torch.bfloat16), out_dtype=torch.float32)
        return dx.view(ctx.shape), dw, None, None, None


def apply_policy(model, policy):
    from terminus.model import BitLinear

    if not hasattr(BitLinear, "_policy_plain"):
        BitLinear._policy_plain = BitLinear.forward

        def forward(self, values, activation_rows=None):
            modes = getattr(self, "_modes", None)
            if modes is None:
                return BitLinear._policy_plain(self, values, activation_rows)
            return _Hybrid.apply(values.to(torch.bfloat16), self.weight, *modes)

        BitLinear.forward = forward
    for index, layer in enumerate(model.layers):
        for module in layer.modules():
            if isinstance(module, BitLinear):
                module._modes = policy(index)


FP8, BF16, BWD8 = (True, True, True), (False, False, False), (False, True, True)
ROW, ROW_BWD = ("row", "row", False), (False, "row", False)
POLICIES = {
    "rowwise_bf16_wgrad": lambda i: ROW,
    "rowwise_bf16_wgrad_bf16_fwd_layers0-3": lambda i: ROW_BWD if i < 4 else ROW,
    "block_bf16_fwd_layers0-3": lambda i: BWD8 if i < 4 else FP8,
    "bf16": lambda i: BF16,
    "all_fp8": lambda i: FP8,
    "bf16_fwd_everywhere": lambda i: BWD8,
    "bf16_fwd_layers0-1": lambda i: BWD8 if i < 2 else FP8,
    "bf16_fwd_layers0-3": lambda i: BWD8 if i < 4 else FP8,
    "bf16_fwd_layers0-5": lambda i: BWD8 if i < 6 else FP8,
    "bf16_fwd_layers0-7": lambda i: BWD8 if i < 8 else FP8,
    "bf16_layers0-3": lambda i: BF16 if i < 4 else FP8,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--text", required=True)
    parser.add_argument("--seeds", default="3,11,19,27,35,43")
    parser.add_argument("--bos", type=int, default=None)
    parser.add_argument("--policies", default=",".join(POLICIES))
    args = parser.parse_args()
    policies = {name: POLICIES[name] for name in args.policies.split(",")}
    import production.amd.attention
    import terminus.spark as spark

    totals = {name: [] for name in policies}
    for seed in map(int, args.seeds.split(",")):
        tokens, targets, layout = text_batch(args.text, f"{args.checkpoint}/tokenizer.json", 2, 4096, seed, bos=args.bos)
        truth_loss, truth = fp32_truth(args.checkpoint, tokens, targets, layout)
        spark.attention = production.amd.attention.attention
        model = spark.load_spark_x26(args.checkpoint, device="cuda", dtype=torch.float32, attention_backend="rocm_aiter",
                                     linear_backend="torch", max_seq_len=4096, vocab_size=65536, **PLAIN).train()
        want = torch.cat([truth[n].flatten() for n in truth])
        for name, policy in policies.items():
            apply_policy(model, policy)
            loss, grads = run_model(model, tokens, targets, layout)
            got = torch.cat([grads[n].flatten() for n in truth])
            groups = by_group(grads, truth)
            row = {"seed": seed, "policy": name, "truth_grad_norm": round(want.norm().item(), 3),
                   "loss_minus_truth": round(loss - truth_loss, 5),
                   "cos": round(F.cosine_similarity(got, want, dim=0).item(), 4),
                   "rel": round(((got - want).norm() / want.norm()).item(), 4),
                   "worst_group_norm_ratio": round(max(v["norm_ratio"] for v in groups.values()), 3),
                   "embedding_rel": round(groups["tok_embeddings.weight"]["rel"], 4)}
            totals[name].append(row)
            print(json.dumps(row), flush=True)
            del grads, got
        del model, truth, want
        torch.cuda.empty_cache()
    for name, rows in totals.items():
        print(json.dumps({"summary": name, "min_cos": min(r["cos"] for r in rows),
                          "mean_cos": round(sum(r["cos"] for r in rows) / len(rows), 4),
                          "max_rel": max(r["rel"] for r in rows),
                          "max_worst_group_norm_ratio": max(r["worst_group_norm_ratio"] for r in rows),
                          "mean_loss_minus_truth": round(sum(r["loss_minus_truth"] for r in rows) / len(rows), 5)}), flush=True)


if __name__ == "__main__":
    main()
