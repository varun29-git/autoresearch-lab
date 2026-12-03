"""Chunked gradient-in-forward exact reverse KL for fixed student states.

Uses the gradient-in-forward design documented by LinkedIn Liger-Kernel's
fused linear distillation implementation (Apache-2.0). This implementation
retains this campaign's BF16 projection rounding, support, token diagnostics,
and global normalizer; it does not introduce top-k or sampled-token KL.
"""
from __future__ import annotations

import torch


def loss_and_logit_gradient(student, teacher):
    """Overwrite student FP32 logits with d KL(Pstudent || Pteacher)/d logits."""
    if student.is_cuda:
        from spark_cpt.opd_fused_head_kernel import reverse_kl_inplace
        return reverse_kl_inplace(student, teacher)
    logp = student.log_softmax(-1)
    logq = teacher.log_softmax(-1)
    probability = logp.exp()
    difference = logp - logq
    values = (probability * difference).sum(-1)
    student.copy_(probability * (difference - values[:, None]))
    return values


class _FusedHead(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hs, sw, ht, tw, chunk, denominator):
        values = torch.empty(len(hs), device=hs.device, dtype=torch.float32)
        dh = torch.empty_like(hs)
        dw = torch.zeros_like(sw) if ctx.needs_input_grad[1] else None
        # A single bounded set of logits; teacher projection runs ONCE, and
        # neither projection nor softmax is checkpoint-recomputed in backward.
        for lo in range(0, len(hs), chunk):
            hi = min(lo + chunk, len(hs))
            student = torch.nn.functional.linear(hs[lo:hi], sw).float()
            teacher = torch.nn.functional.linear(ht[lo:hi], tw).float()
            values[lo:hi] = loss_and_logit_gradient(student, teacher)
            # Normalize before the BF16 cast, as the original autograd path
            # does. Scaling after GEMMs changes low-precision rounding.
            gradient = student.div_(denominator).to(hs.dtype)
            dh[lo:hi] = gradient @ sw
            if dw is not None:
                # Match the reference head's low-precision GEMM and accumulation
                # dtype. Do not silently change optimizer or master precision.
                dw.add_(gradient.T @ hs[lo:hi])
        ctx.save_for_backward(dh, dw)
        ctx.mark_non_differentiable(values)
        return values.sum() / denominator, values

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, upstream, _):
        dh, dw = ctx.saved_tensors
        return dh * upstream, None if dw is None else dw * upstream, None, None, None, None


def fused_reverse_kl(hs, sw, ht, tw, *, chunk, denominator):
    return _FusedHead.apply(hs, sw, ht.detach(), tw.detach(), chunk, denominator)
