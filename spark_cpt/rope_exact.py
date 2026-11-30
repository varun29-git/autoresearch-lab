"""Fused Spark RoPE vs the reference against FP64 arithmetic on the same FP32 cos/sin tables.

Both implementations read identical tables, so any difference is arithmetic rounding. For each
output, count elements that differ from the correctly rounded FP64 result and the error size.
"""
from __future__ import annotations

import json

import torch

from spark_cpt import fast_spark
from terminus.spark import _apply_spark_rotary


def tables(positions, rot, theta):
    frequencies = theta ** (-torch.arange(0, rot, 2, device=positions.device, dtype=torch.float32) / rot)
    angles = positions.float()[:, None] * frequencies[None, :]
    return angles.cos(), angles.sin()


def rotate64(x, cos, sin, rot, sign=1.0):
    x = x.double()
    half = rot // 2
    first, second, rest = x[..., :half], x[..., half:rot], x[..., rot:]
    c, s = cos.double()[:, None], sin.double()[:, None]
    return torch.cat((first * c - sign * second * s, second * c + sign * first * s, rest), dim=-1)


def score(got, exact):
    target = exact.to(got.dtype)
    wrong = got != target
    error = (got.double() - exact).abs()
    best = (target.double() - exact).abs()
    return {"elements": got.numel(), "not_correctly_rounded": int(wrong.sum()),
            "mean_abs_error": error.mean().item(), "floor_mean_abs_error": best.mean().item(),
            "max_abs_error": error.max().item()}


def main():
    torch.manual_seed(0)
    device = torch.device("cuda")
    lengths = torch.randint(1, 1500, (64,)).tolist()
    positions = torch.cat([torch.arange(n) for n in lengths])[:16384].to(device)
    rows, heads, kv_heads, head_dim = positions.numel(), 8, 2, 256
    report = {}
    for name, rot, theta in (("local", 256, 1e4), ("global", 64, 5e6)):
        cos, sin = tables(positions, rot, theta)
        qkv = (torch.randn(rows, (heads + 2 * kv_heads) * head_dim, device=device) * 2).bfloat16()
        q_in = qkv[:, :heads * head_dim].view(rows, heads, head_dim)
        exact_q = rotate64(q_in, cos, sin, rot)
        q_fused, _, _ = fast_spark.qkv_rope(qkv, cos, sin, heads, kv_heads, head_dim, rot)
        q_ref = _apply_spark_rotary(q_in, cos[:, None], sin[:, None])

        grad = (torch.randn(rows, heads, head_dim, device=device)).bfloat16()
        exact_dq = rotate64(grad, cos, sin, rot, sign=-1.0)
        source = qkv.clone().requires_grad_()
        q, k, v = fast_spark.qkv_rope(source, cos, sin, heads, kv_heads, head_dim, rot)
        q.backward(grad)
        dq_fused = source.grad[:, :heads * head_dim].view(rows, heads, head_dim)
        ref_in = q_in.clone().requires_grad_()
        _apply_spark_rotary(ref_in, cos[:, None], sin[:, None]).backward(grad)
        report[name] = {"forward": {"fused": score(q_fused, exact_q), "reference": score(q_ref, exact_q),
                                    "fused_vs_reference_differ": int((q_fused != q_ref).sum())},
                        "backward": {"fused": score(dq_fused, exact_dq), "reference": score(ref_in.grad, exact_dq),
                                     "fused_vs_reference_differ": int((dq_fused != ref_in.grad).sum())}}
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
