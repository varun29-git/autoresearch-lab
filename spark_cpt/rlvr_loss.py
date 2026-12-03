"""DAPO token loss with explicit BF16-rollout/FP8-training correction."""
from __future__ import annotations
import math
import torch


def loss_from_logprobs(logp, old, behavior, advantage, reference, *, normalizer,
                       clip_low=.2, clip_high=.28, tis_cap=2., kl_coefficient=.01):
    if normalizer<=0 or tis_cap<=0:
        raise ValueError('positive global normalization and correction bound required')
    values=(logp,old,behavior,advantage,reference)
    if any(v.shape!=logp.shape or not bool(torch.isfinite(v).all()) for v in values):
        raise ValueError('unaligned or nonfinite policy inputs')
    log_ratio=logp-old
    if bool((log_ratio.abs()>20).any()):
        raise RuntimeError('policy update left the numerical trust region')
    ratio=log_ratio.exp()
    correction=(old-behavior).clamp(max=20).exp().clamp(max=tis_cap).detach()
    surrogate=-torch.minimum(ratio*advantage,ratio.clamp(1-clip_low,1+clip_high)*advantage)
    delta=reference-logp
    if bool((delta>20).any()):
        raise RuntimeError('reference KL exceeded the numerical trust region')
    k3=delta.exp()-delta-1
    loss=(correction*(surrogate+kl_coefficient*k3)).sum()/normalizer
    with torch.no_grad():
        clipped=((ratio>1+clip_high)&(advantage>0))|((ratio<1-clip_low)&(advantage<0))
        stats=dict(tokens=logp.numel(),ratio_sum=float(ratio.sum()),clip_sum=float(clipped.sum()),
            correction_sum=float(correction.sum()),correction_square_sum=float(correction.square().sum()),
            correction_clipped_sum=float(((old-behavior)>math.log(tis_cap)).sum()),
            kl_sum=float((correction*k3).sum()),logprob_gap_abs_sum=float((old-behavior).abs().sum()))
    return loss,stats
