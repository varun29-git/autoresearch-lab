"""GRPO and on-policy distillation losses for the Spark trainer (RL_PLAN sections 3 and 8).

Every loss works on final normalized hidden states (``train.final_hidden``) and the tied output matrix
``model.tok_embeddings.weight``: logits exist one chunk of positions at a time and are recomputed in backward,
so [tokens, 65536] never materializes. Positions pair as in ``train.distill_sums``: ``hidden[b, t]`` predicts
``targets[b, t]``. Only ``mask`` positions count; the caller leaves user turns, tool results, the system prompt
and padding out of ``mask``.

``grpo_token_loss`` is the DAPO token-mean clipped surrogate with clip-higher (0.2 / 0.28) and an optional k3
KL to a reference policy. ``opd_reverse_kl`` is reverse KL(student || teacher) over the union of both top-k
token sets, both renormalized on that union (MiniCPM5 form); ``rows`` restricts it to the teacher's own
vocabulary rows, as ``--teacher-rows`` does.
"""
from __future__ import annotations

import torch
from torch.utils.checkpoint import checkpoint


def grpo_advantages(rewards, group, eps=1e-6):
    """Reward minus its group mean, over the group standard deviation plus ``eps``; the ``group`` rollouts of one
    prompt are consecutive. Returns the advantages and a keep mask that is False for every rollout of a
    zero-variance group (all rewards equal, so no learning signal); dropped groups = ``(~keep).sum() // group``."""
    r = torch.as_tensor(rewards, dtype=torch.float32)
    if group < 2 or r.numel() % group: raise ValueError("rewards must be whole groups of at least two rollouts")
    r = r.view(-1, group)
    advantages = (r - r.mean(1, keepdim=True)) / (r.std(1, keepdim=True) + eps)
    keep = (r.amax(1) > r.amin(1))[:, None].expand_as(r)
    return advantages.flatten(), keep.flatten()


def _logp_chunk(hidden, weight, targets):
    logits = torch.nn.functional.linear(hidden, weight).float()
    return logits.gather(1, targets[:, None])[:, 0] - logits.logsumexp(-1)


def token_logprobs(hidden, weight, targets, mask, chunk=1024):
    """Differentiable log p(target) at the ``mask`` positions, in row-major order."""
    mask = mask.bool()
    h, y = hidden[mask], targets[mask]
    if not len(y):
        return h.sum(-1).float()
    # RL computes the head outside model autocast. Share one cast across the
    # checkpointed chunks while keeping gradients connected to the FP32 weight.
    weight = weight.to(h.dtype)
    parts = [checkpoint(_logp_chunk, h[lo:lo + chunk], weight, y[lo:lo + chunk], use_reentrant=False)
             for lo in range(0, len(y), chunk)]
    return torch.cat(parts)


def grpo_token_loss(hidden, weight, targets, mask, old_logp, advantages_per_token, clip_low=0.2, clip_high=0.28,
                    chunk=1024, ref_logp=None, kl_coef=0.0, normalizer=None):
    """DAPO token-mean clipped surrogate -min(r A, clip(r, 1 - clip_low, 1 + clip_high) A), r = exp(logp - old_logp),
    summed over the ``mask`` positions and divided by ``normalizer`` (default their count; pass the valid-token count
    of the whole update across micro-batches and ranks to keep the token mean exact under accumulation). With
    ``ref_logp`` and ``kl_coef`` it adds kl_coef times the k3 estimate exp(ref - logp) - (ref - logp) - 1 under the
    same normalization. ``old_logp``, ``advantages_per_token`` and ``ref_logp`` are shaped like ``targets`` and read
    only at ``mask``. Returns the loss and detached stats: tokens, clip_fraction (share of tokens on the active
    clipped branch, which get no gradient), mean_ratio, and kl (mean k3, zero without ``ref_logp``)."""
    mask = mask.bool()
    logp = token_logprobs(hidden, weight, targets, mask, chunk)
    tokens = len(logp); count = max(tokens, 1)
    advantage = advantages_per_token[mask].float()
    ratio = (logp - old_logp[mask].float()).exp()
    low, high = 1 - clip_low, 1 + clip_high
    loss = -torch.minimum(ratio * advantage, ratio.clamp(low, high) * advantage).sum()
    kl = torch.zeros((), device=logp.device)
    if ref_logp is not None:
        delta = ref_logp[mask].float() - logp
        k3 = delta.exp() - delta - 1
        kl = k3.detach().sum() / count
        if kl_coef: loss = loss + kl_coef * k3.sum()
    with torch.no_grad():
        clipped = ((ratio > high) & (advantage > 0)) | ((ratio < low) & (advantage < 0))
        stats = {"tokens": tokens, "clip_fraction": clipped.sum() / count, "mean_ratio": ratio.sum() / count, "kl": kl}
    return loss / (normalizer or count), stats


def _opd_chunk(student_hidden, student_weight, teacher, rows, top_k):
    student = torch.nn.functional.linear(student_hidden, student_weight[:rows]).float()
    with torch.no_grad():
        if isinstance(teacher, tuple):
            teacher = torch.nn.functional.linear(teacher[0], teacher[1][:rows])
        teacher = teacher[:, :rows].float()
        union = torch.zeros_like(student, dtype=torch.bool)
        union.scatter_(1, student.topk(top_k, -1).indices, True).scatter_(1, teacher.topk(top_k, -1).indices, True)
        log_teacher = teacher.masked_fill(~union, -torch.inf).log_softmax(-1).masked_fill(~union, 0)
    # Zero the -inf entries after the softmax: 0 * inf outside the union would put NaN into the backward pass.
    log_student = student.masked_fill(~union, -torch.inf).log_softmax(-1).masked_fill(~union, 0)
    return (log_student.exp() * union * (log_student - log_teacher)).sum(-1)


def opd_reverse_kl(student_hidden, student_weight, teacher, mask, top_k=64, rows=None, chunk=1024, normalizer=None):
    """Per-position reverse KL(student || teacher) over the union of the student's and teacher's top-``top_k``
    tokens, both distributions renormalized on that union. ``teacher`` is either teacher logits shaped like
    ``student_hidden`` with a vocabulary last axis, or a ``(teacher_hidden, teacher_weight)`` pair whose logits are
    built per chunk. ``rows`` restricts both sides to the first ``rows`` vocabulary rows (44224 for an
    original-vocabulary Spark teacher). Returns the summed KL over ``mask`` divided by ``normalizer`` (default their
    count), differentiable in the student, and the detached per-token KL shaped like ``mask`` (zero outside it);
    negated, those are per-token advantages for ``grpo_token_loss``."""
    mask = mask.bool()
    pair = isinstance(teacher, (tuple, list))
    rows = rows or student_weight.shape[0]
    if rows > (teacher[1].shape[0] if pair else teacher.shape[-1]):
        raise ValueError("rows exceed the teacher vocabulary")
    hs = student_hidden[mask]
    ht = teacher[0][mask] if pair else teacher[mask]
    student_weight = student_weight.to(hs.dtype)
    if pair:
        teacher = (teacher[0], teacher[1].to(ht.dtype))
    parts = []
    for lo in range(0, len(hs), chunk):
        part = (ht[lo:lo + chunk], teacher[1]) if pair else ht[lo:lo + chunk]
        parts.append(checkpoint(_opd_chunk, hs[lo:lo + chunk], student_weight, part, rows, min(top_k, rows),
                                use_reentrant=False))
    values = torch.cat(parts) if parts else hs.sum(-1).float()
    per_token = torch.zeros(mask.shape, device=values.device)
    per_token[mask] = values.detach()
    return values.sum() / (normalizer or max(len(values), 1)), per_token
