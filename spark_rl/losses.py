"""2026 post-training losses for untied/tied Spark models:
GSPO sequence clipping, CISPO, POPO, SDPO rich-feedback self-distillation,
RLSD decoupled sign/magnitude, and vocabulary/optional hidden-state distillation.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from spark_cpt.model_contract import output_weight_of
from spark_cpt._vendor.trl_gkd import generalized_jsd_loss


def _logp_chunk(hidden: torch.Tensor, weight: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    logits = F.linear(hidden, weight).float()
    return logits.gather(1, targets[:, None])[:, 0] - logits.logsumexp(-1)


def token_logprobs(
    hidden: torch.Tensor,
    output_weight: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    *,
    chunk: int = 1024,
) -> torch.Tensor:
    """Differentiable per-token log p(target) at active `mask` positions."""
    mask_b = mask.bool()
    h = hidden[mask_b]
    y = targets[mask_b]
    if h.numel() == 0:
        return hidden.sum() * 0.0
    w = output_weight.to(h.dtype)
    parts = [checkpoint(_logp_chunk, h[lo:lo + chunk], w, y[lo:lo + chunk], use_reentrant=False) for lo in range(0, len(y), chunk)]
    return torch.cat(parts)


def group_advantages(
    rewards,
    group_size: int,
    *,
    mode: str = "grpo",
    pos_threshold: float = 0.5,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute centered GRPO/RLOO or POPO positive-only advantages per group."""
    r = torch.as_tensor(rewards, dtype=torch.float32)
    if group_size < 2 or r.numel() % group_size:
        raise ValueError("rewards length must be a multiple of group_size >= 2")
    r_mat = r.view(-1, group_size)
    if mode == "popo":
        pos = r_mat >= pos_threshold
        has_pos = pos.any(dim=1, keepdim=True)
        # Positive-only magnitude above threshold (implicit negative pressure via normalization)
        pos_w = torch.where(pos, (r_mat - pos_threshold + 0.25).clamp_min(0.1), torch.zeros_like(r_mat))
        denom = pos_w.sum(dim=1, keepdim=True).clamp_min(eps)
        adv = torch.where(has_pos, pos_w * group_size / denom, torch.zeros_like(r_mat))
        keep = has_pos.expand_as(r_mat)
        return adv.flatten(), keep.flatten()
    mean = r_mat.mean(dim=1, keepdim=True)
    std = r_mat.std(dim=1, keepdim=True) + eps
    adv = (r_mat - mean) / std
    keep = (r_mat.amax(dim=1) > r_mat.amin(dim=1))[:, None].expand_as(r_mat)
    return adv.flatten(), keep.flatten()


def rlsd_token_advantages(
    base_advantages: torch.Tensor,
    student_logp: torch.Tensor,
    teacher_logp: torch.Tensor,
    mask: torch.Tensor,
    *,
    alpha: float = 0.25,
    min_mag: float = 0.25,
    max_mag: float = 2.0,
) -> torch.Tensor:
    """RLSD (`arXiv:2604.03128`): decouple verifiable direction sign from self-distillation magnitude."""
    mask_b = mask.bool()
    a = base_advantages.float()
    diff = (teacher_logp.float() - student_logp.float()).detach()
    signed_diff = torch.where(a >= 0.0, diff, -diff)
    mag = (alpha * signed_diff).clamp(-4.0, 4.0).exp().clamp(min_mag, max_mag)
    out = a * mag
    return torch.where(mask_b, out, torch.zeros_like(out))


def gspo_sequence_loss(
    hidden: torch.Tensor,
    output_weight: torch.Tensor,
    targets: torch.Tensor,
    segments: torch.Tensor,
    mask: torch.Tensor,
    old_logp: torch.Tensor,
    advantages: torch.Tensor,
    *,
    sampler_logp: torch.Tensor | None = None,
    ref_logp: torch.Tensor | None = None,
    clip_low: float = 0.2,
    clip_high: float = 0.28,
    tis_cap: float = 2.0,
    kl_coef: float = 0.0,
    cispo: bool = False,
    chunk: int = 1024,
    normalizer: float | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor | int]]:
    """Sequence-level GSPO (and optional CISPO / k3 KL) over packed document segments.

    Computes sequence geometric-mean importance ratio per packed `(batch_row, segment)`
    to eliminate per-token IS variance explosions during long-CoT training on 1.57B models.
    """
    mask_b = mask.bool()
    flat_logp = token_logprobs(hidden, output_weight, targets, mask_b, chunk=chunk)
    n_tok = int(flat_logp.numel())
    if n_tok == 0:
        zero = flat_logp.sum()
        return zero, {"tokens": 0, "sequences": 0, "clip_fraction": zero.detach(), "mean_seq_ratio": zero.detach(), "kl": zero.detach()}

    logp_full = torch.zeros_like(mask_b, dtype=torch.float32)
    logp_full[mask_b] = flat_logp

    bsz, _ = mask_b.shape
    low, high = 1.0 - clip_low, 1.0 + clip_high
    seq_losses = []
    seq_ratios = []
    clipped_seqs = 0
    total_seqs = 0

    for b in range(bsz):
        row_mask = mask_b[b]
        if not bool(row_mask.any()):
            continue
        row_segs = segments[b][row_mask].unique()
        for seg_id in row_segs:
            if int(seg_id) < 0:
                continue
            s_mask = row_mask & (segments[b] == seg_id)
            cnt = int(s_mask.sum())
            if cnt == 0:
                continue
            total_seqs += 1
            lp = logp_full[b][s_mask]
            old_lp = old_logp[b][s_mask].float()
            adv = advantages[b][s_mask].float()
            # Sequence geometric mean ratio: exp(mean_t (logp - old_logp))
            mean_delta = (lp - old_lp).mean().clamp(-10.0, 10.0)
            seq_ratio = mean_delta.exp()
            if sampler_logp is not None:
                sm_lp = sampler_logp[b][s_mask].float()
                tis_mean = (old_lp - sm_lp).mean().clamp(-10.0, 10.0).exp().clamp(max=tis_cap).detach()
                adv = adv * tis_mean
            mean_adv = adv.mean()
            if cispo:
                w = seq_ratio.clamp(low, high).detach()
                seq_loss = -(w * adv * lp).sum()
            else:
                surr1 = seq_ratio * adv
                surr2 = seq_ratio.clamp(low, high) * adv
                seq_loss = -torch.minimum(surr1, surr2).sum()
            seq_losses.append(seq_loss)
            seq_ratios.append(seq_ratio.detach())
            if bool((seq_ratio > high and mean_adv > 0) or (seq_ratio < low and mean_adv < 0)):
                clipped_seqs += 1

    loss_sum = torch.stack(seq_losses).sum() if seq_losses else flat_logp.sum() * 0.0
    kl_val = flat_logp.new_zeros(())
    if ref_logp is not None:
        delta = (ref_logp[mask_b].float() - flat_logp).clamp(-10.0, 10.0)
        k3 = delta.exp() - delta - 1.0
        kl_val = k3.detach().mean()
        if kl_coef:
            loss_sum = loss_sum + kl_coef * k3.sum()

    denom = float(normalizer if normalizer is not None else max(n_tok, 1))
    mean_ratio = torch.stack(seq_ratios).mean() if seq_ratios else flat_logp.new_ones(())
    stats = {
        "tokens": n_tok,
        "sequences": total_seqs,
        "clip_fraction": torch.tensor(clipped_seqs / max(total_seqs, 1), device=hidden.device),
        "mean_seq_ratio": mean_ratio,
        "kl": kl_val,
    }
    return loss_sum / denom, stats


def _union_kl_chunk(
    s_hidden: torch.Tensor,
    s_weight: torch.Tensor,
    t_hidden: torch.Tensor,
    t_weight: torch.Tensor,
    targets: torch.Tensor | None,
    top_k: int,
    vocab_rows: int,
    divergence: str,
    kl_cap: float,
) -> torch.Tensor:
    if top_k < 0:
        raise ValueError('top_k must be nonnegative; zero selects the full vocabulary')
    s_logits = F.linear(s_hidden, s_weight[:vocab_rows]).float()
    with torch.no_grad():
        t_logits = F.linear(t_hidden, t_weight[:vocab_rows]).float()
    if top_k == 0:
        beta = {'forward_kl': 0.0, 'reverse_kl': 1.0, 'trust_reverse_kl': 1.0, 'js': 0.5}.get(divergence)
        if beta is None:
            raise ValueError(f'unknown distillation divergence: {divergence}')
        return generalized_jsd_loss(s_logits, t_logits, beta=beta, temperature=1.0,
                                    reduction='none').sum(-1)
    with torch.no_grad():
        union = torch.zeros_like(s_logits, dtype=torch.bool)
        k = min(top_k, vocab_rows)
        union.scatter_(1, s_logits.topk(k, -1).indices, True)
        union.scatter_(1, t_logits.topk(k, -1).indices, True)
        if targets is not None:
            valid_t = targets.clamp(0, vocab_rows - 1)[:, None]
            union.scatter_(1, valid_t, True)
        t_logp = t_logits.masked_fill(~union, -torch.inf).log_softmax(-1).masked_fill(~union, 0.0)
    s_logp = s_logits.masked_fill(~union, -torch.inf).log_softmax(-1).masked_fill(~union, 0.0)
    if divergence == "forward_kl":
        raw = (t_logp.exp() * union * (t_logp - s_logp)).sum(-1)
    elif divergence == "js":
        p_t = (t_logp.exp() * union).detach()
        p_s = s_logp.exp() * union
        m = (0.5 * (p_t + p_s)).clamp_min(1e-8).log()
        kl_t = (p_t * (t_logp - m)).sum(-1)
        kl_s = (p_s * (s_logp - m)).sum(-1)
        raw = 0.5 * (kl_t + kl_s)
    elif divergence in ('reverse_kl', 'trust_reverse_kl'):
        # The historical trust_reverse_kl name is a compatibility alias, not a trust-region guarantee.
        raw = (s_logp.exp() * union * (s_logp - t_logp)).sum(-1)
    else:
        raise ValueError(f'unknown distillation divergence: {divergence}')
    # kl_cap is a diagnostic threshold. Hard-clamping the loss removes the
    # corrective gradient exactly where teacher/student disagreement is largest.
    return raw


def _kl_over_positions(
    s_hs: torch.Tensor,
    s_weight: torch.Tensor,
    t_hs: torch.Tensor,
    t_weight: torch.Tensor,
    targets: torch.Tensor | None,
    *,
    top_k: int,
    vocab_rows: int,
    divergence: str,
    kl_cap: float,
    chunk: int,
) -> torch.Tensor:
    parts = []
    for lo in range(0, len(s_hs), chunk):
        t_sub = targets[lo:lo + chunk] if targets is not None else None
        parts.append(
            checkpoint(
                _union_kl_chunk,
                s_hs[lo:lo + chunk],
                s_weight,
                t_hs[lo:lo + chunk],
                t_weight,
                t_sub,
                top_k,
                vocab_rows,
                divergence,
                kl_cap,
                use_reentrant=False,
            )
        )
    return torch.cat(parts)


def sdpo_self_distill_loss(
    student_hidden: torch.Tensor,
    student_weight: torch.Tensor,
    teacher_hidden: torch.Tensor,
    teacher_weight: torch.Tensor,
    student_mask: torch.Tensor,
    teacher_mask: torch.Tensor,
    targets: torch.Tensor | None = None,
    *,
    top_k: int = 0,
    divergence: str = "js",
    kl_cap: float = 8.0,
    chunk: int = 1024,
    normalizer: float | None = None,
) -> tuple[torch.Tensor, dict[str, float | int]]:
    """SDPO (`arXiv:2601.20802`): align student tokens with rich-feedback self-teacher tokens."""
    s_hs = student_hidden[student_mask.bool()]
    t_hs = teacher_hidden[teacher_mask.bool()].detach()
    if s_hs.shape[0] != t_hs.shape[0]:
        raise ValueError(f"SDPO aligned token count mismatch: student={s_hs.shape[0]}, teacher={t_hs.shape[0]}")
    if s_hs.numel() == 0:
        return student_hidden.sum() * 0.0, {"tokens": 0, "sdpo_kl": 0.0}
    y = targets[student_mask.bool()] if targets is not None else None
    if student_weight.shape[0] != teacher_weight.shape[0]:
        raise ValueError('SDPO requires aligned vocabulary heads; use an explicit qualified token support otherwise')
    v_rows = student_weight.shape[0]
    vals = _kl_over_positions(
        s_hs,
        student_weight.to(s_hs.dtype),
        t_hs,
        teacher_weight.to(t_hs.dtype),
        y,
        top_k=top_k,
        vocab_rows=v_rows,
        divergence=divergence,
        kl_cap=kl_cap,
        chunk=chunk,
    )
    denom = float(normalizer if normalizer is not None else max(int(vals.numel()), 1))
    return vals.sum() / denom, {"tokens": int(vals.numel()), "sdpo_kl": float(vals.detach().mean()),
        "above_kl_threshold": float((vals.detach() > kl_cap).float().mean()) if kl_cap > 0 else 0.0}


def oprd_representation_loss(
    student_hidden: torch.Tensor,
    teacher_hidden: torch.Tensor,
    mask: torch.Tensor,
    *,
    cosine_weight: float = 0.7,
    l1_weight: float = 0.3,
    normalizer: float | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """OPRD (`arXiv:2606.06021`): hidden-state alignment before the 65K LM head projection."""
    mask_b = mask.bool()
    s_h = student_hidden[mask_b].float()
    t_h = teacher_hidden[mask_b].float().detach()
    if s_h.numel() == 0:
        return student_hidden.sum() * 0.0, {"cos_loss": 0.0, "l1_loss": 0.0}
    cos = 1.0 - F.cosine_similarity(s_h, t_h, dim=-1)
    l1 = F.smooth_l1_loss(F.normalize(s_h, dim=-1), F.normalize(t_h, dim=-1), reduction="none").mean(dim=-1)
    per_tok = cosine_weight * cos + l1_weight * l1
    denom = float(normalizer if normalizer is not None else max(int(per_tok.numel()), 1))
    return per_tok.sum() / denom, {
        "cos_loss": float(cos.detach().mean()),
        "l1_loss": float(l1.detach().mean()),
    }


def mopd_consolidation_loss(
    student_hidden: torch.Tensor,
    student_weight: torch.Tensor,
    teacher_hidden: torch.Tensor,
    teacher_weight: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    *,
    logits_kl_weight: float = 1.0,
    oprd_weight: float = 0.0,
    top_k: int = 0,
    divergence: str = "reverse_kl",
    kl_cap: float = 6.0,
    chunk: int = 1024,
    normalizer: float | None = None,
) -> tuple[torch.Tensor, dict[str, float | int]]:
    """Chunked vocabulary distillation; top_k=0 uses the entire aligned vocabulary."""
    mask_b = mask.bool()
    s_hs = student_hidden[mask_b]
    t_hs = teacher_hidden[mask_b].detach()
    if s_hs.numel() == 0:
        return student_hidden.sum() * 0.0, {"tokens": 0, "kl": 0.0, "oprd": 0.0}
    y = targets[mask_b]
    if student_weight.shape[0] != teacher_weight.shape[0]:
        raise ValueError('MOPD requires aligned vocabulary heads; silent vocabulary truncation is forbidden')
    v_rows = student_weight.shape[0]
    kl_vals = _kl_over_positions(
        s_hs,
        student_weight.to(s_hs.dtype),
        t_hs,
        teacher_weight.to(t_hs.dtype),
        y,
        top_k=top_k,
        vocab_rows=v_rows,
        divergence=divergence,
        kl_cap=kl_cap,
        chunk=chunk,
    )
    if oprd_weight:
        oprd_loss, oprd_stats = oprd_representation_loss(
            student_hidden, teacher_hidden, mask_b, normalizer=normalizer)
    else:
        oprd_loss=student_hidden.sum()*0.
        oprd_stats={'cos_loss':0.}
    denom = float(normalizer if normalizer is not None else max(int(kl_vals.numel()), 1))
    kl_loss = kl_vals.sum() / denom
    total = logits_kl_weight * kl_loss + oprd_weight * oprd_loss
    return total, {
        "tokens": int(kl_vals.numel()),
        "kl": float(kl_vals.detach().mean()),
        "above_kl_threshold": float((kl_vals.detach() > kl_cap).float().mean()) if kl_cap > 0 else 0.0,
        "oprd": float(oprd_stats["cos_loss"]),
    }
