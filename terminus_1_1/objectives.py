"""Objective functions with explicit estimands and no hidden GPU dependency.

RFT is supervised likelihood. CRR is an action-conditional terminal-return
contrast. OPSD uses full-vocabulary forward KL and is a separate pilot.
"""
from __future__ import annotations

import math

from .policy import cell_center, normalization_cell


def rloo_advantages(rewards, eligible):
    """Leave-one-out advantages for a complete comparable group."""
    centered, keep = cell_center(rewards, eligible)
    n = sum(keep)
    if n < 2:
        return [0.0] * len(rewards), [False] * len(rewards)
    return [x * n / (n - 1) if keep[i] else 0.0 for i, x in enumerate(centered)], keep


def centered_batch_advantages(rewards, eligible, *, floor_std=1.0):
    """Group mean with bounded batch standard deviation for the control arm."""
    if not math.isfinite(floor_std) or floor_std <= 0:
        raise ValueError("standard-deviation floor must be positive and finite")
    return cell_center(rewards, eligible, floor_std=floor_std)


def counterfactual_advantage(realized_return, counterfactual_return):
    """R(realized) - R(counterfactual), for the realized action only."""
    for value in (realized_return, counterfactual_return):
        if isinstance(value, bool) or not math.isfinite(float(value)):
            raise ValueError("finite terminal returns required")
    return float(realized_return) - float(counterfactual_return)


def adaptive_length_rewards(corrects, lengths, group_pass_rates=None, *,
                            coefficient=.03, ema=.99, previous_batch_rate=1.0, epsilon=1e-6):
    """Correctness-conditioned, model-relative length bonuses.

    Correct shorter answers are favored on relatively easy questions, while
    longer exploration is not penalized on hard ones. Incorrect responses have
    zero length bonus and can never win through brevity.
    """
    if len(corrects) != len(lengths) or not corrects:
        raise ValueError("nonempty aligned correctness/length inputs required")
    if any(type(x) is not bool for x in corrects):
        raise ValueError("correctness must be boolean")
    if any(type(n) is not int or n <= 0 for n in lengths):
        raise ValueError("positive integer response lengths required")
    if group_pass_rates is None:
        group_pass_rates = [sum(corrects) / len(corrects)] * len(corrects)
    if len(group_pass_rates) != len(corrects) or any(not math.isfinite(x) or not 0 <= x <= 1 for x in group_pass_rates):
        raise ValueError("invalid group pass ratios")
    if not math.isfinite(previous_batch_rate) or not 0 <= previous_batch_rate <= 1:
        raise ValueError("invalid batch pass ratio")
    if not math.isfinite(ema) or not 0 < ema < 1:
        raise ValueError("invalid EMA smoothing")
    batch_rate = ema * previous_batch_rate + (1 - ema) * (sum(group_pass_rates) / len(group_pass_rates))
    mean = sum(lengths) / len(lengths)
    variance = sum((n - mean) ** 2 for n in lengths) / len(lengths)
    std = math.sqrt(variance)
    bonuses = []
    for correct, length, group_rate in zip(corrects, lengths, group_pass_rates):
        if not correct:
            bonuses.append(0.0)
            continue
        beta = group_rate - batch_rate
        z = (length - mean) / (std + epsilon)
        bonuses.append(coefficient / (1 + math.exp(beta * z)))
    return bonuses, batch_rate


def outcome_reward(*, correct, closed, tokens, cap, looped=False,
                   critical_violation=False, repetition_cost=.10, correct_length_cost=.03):
    """Correct completion always dominates incorrect or truncated completion."""
    if type(correct) is not bool or type(closed) is not bool:
        raise ValueError("correct/closed must be boolean")
    if type(tokens) is not int or type(cap) is not int or cap < 1 or tokens < 0:
        raise ValueError("invalid response accounting")
    if critical_violation:
        return -1.0
    success = correct and closed
    reward = float(success)
    if looped:
        reward -= repetition_cost
    if success:
        excess = max(0.0, min(1.0, (tokens / cap - .75) / .25))
        reward -= correct_length_cost * excess
    return reward


def shortest_correct_index(corrects, lengths, closed=None):
    """Explicit concision selection, not unbiased success-only RFT."""
    if len(corrects) != len(lengths) or not corrects:
        raise ValueError("nonempty aligned inputs required")
    if closed is not None and len(closed) != len(corrects):
        raise ValueError("closed flags differ in length")
    candidates = [i for i, correct in enumerate(corrects)
                  if correct and (closed is None or closed[i])]
    if not candidates:
        return None
    return min(candidates, key=lambda i: (lengths[i], i))


def masked_mean(values, mask, normalizer=None):
    if len(values) != len(mask):
        raise ValueError("mask and value lengths differ")
    selected = [x for x, keep in zip(values, mask) if keep]
    if not selected:
        return 0.0
    if normalizer is None:
        normalizer = len(selected)
    if not math.isfinite(normalizer) or normalizer <= 0:
        raise ValueError("normalizer must be positive and finite")
    return sum(selected) / normalizer


def validated_targets(targets, mask, vocab_size):
    """Fail before any clamp can turn an invalid -100 target into token zero."""
    import torch
    if targets.shape != mask.shape or targets.dtype not in (torch.int32, torch.int64):
        raise ValueError("integer targets aligned with the mask required")
    selected = targets[mask]
    if bool((selected < 0).any()) or bool((selected >= vocab_size).any()):
        raise ValueError("masked target outside the model vocabulary")
    if bool((targets[~mask] != -100).any()):
        raise ValueError("unmasked position has a supervised target")
    return targets


def grpo_token_loss(hidden, weight, targets, mask, old_logp, advantages_per_token,
                    clip_low=.2, clip_high=.28, chunk=1024, ref_logp=None,
                    kl_coef=0.0, normalizer=None, behavior_logp=None, tis_cap=2.0):
    """Hardened token-mean clipped surrogate with sampler/training correction.

    Old logprobs describe the fixed pre-update model. Sampler logprobs describe
    the actual behavior distribution; their distinct roles must not be swapped.
    The k3 KL and surrogate share the same detached truncated correction.
    """
    import torch
    from spark_cpt.rl_loss import token_logprobs
    for value in (clip_low, clip_high, kl_coef, tis_cap):
        if isinstance(value, bool) or not math.isfinite(value) or value < 0:
            raise ValueError("invalid loss hyperparameter")
    if not 0 < clip_low < clip_high < 1 or not 1 <= tis_cap <= 100:
        raise ValueError("invalid clipping or correction bound")
    if type(chunk) is not int or chunk < 1:
        raise ValueError("positive logit chunk required")
    if normalizer is None:
        normalizer = int(mask.sum())
    if isinstance(normalizer, bool) or not math.isfinite(normalizer) or normalizer <= 0:
        raise ValueError("positive finite global cell normalizer required")
    mask = mask.bool()
    targets = validated_targets(targets, mask, weight.shape[0])
    logp = token_logprobs(hidden, weight, targets, mask, chunk).float()
    old = old_logp[mask].float()
    advantage = advantages_per_token[mask].float()
    if any(tensor.shape != logp.shape for tensor in (old, advantage)):
        raise ValueError("unaligned old logprobs or advantages")
    if not bool(torch.isfinite(logp).all()) or not bool(torch.isfinite(old).all()) or not bool(torch.isfinite(advantage).all()):
        raise ValueError("nonfinite policy inputs")
    log_ratio = logp - old
    if bool((log_ratio.abs() > 20).any()):
        raise RuntimeError("policy update left the numerical trust region")
    ratio = log_ratio.exp()
    if behavior_logp is None:
        correction = torch.ones_like(ratio)
    else:
        behavior = behavior_logp[mask].float()
        if behavior.shape != logp.shape or not bool(torch.isfinite(behavior).all()):
            raise ValueError("unaligned or nonfinite behavior logprobs")
        correction = (old - behavior).clamp(max=20).exp().clamp(max=tis_cap).detach()
    loss = -correction * torch.minimum(ratio * advantage,
                                      ratio.clamp(1 - clip_low, 1 + clip_high) * advantage)
    kl = torch.zeros((), device=logp.device)
    if ref_logp is not None:
        reference = ref_logp[mask].float()
        if reference.shape != logp.shape or not bool(torch.isfinite(reference).all()):
            raise ValueError("unaligned or nonfinite reference logprobs")
        delta = reference - logp
        if bool((delta.abs() > 20).any()):
            raise RuntimeError("reference KL exceeded the numerical trust region")
        k3 = delta.exp() - delta - 1
        kl = (correction * k3).detach().mean()
        loss = loss + kl_coef * correction * k3
    total = loss.sum() / normalizer
    if not bool(torch.isfinite(total)):
        raise RuntimeError("nonfinite policy loss")
    with torch.no_grad():
        clipped = ((ratio > 1 + clip_high) & (advantage > 0)) | ((ratio < 1 - clip_low) & (advantage < 0))
        stats = dict(tokens=logp.numel(),
                     clip_fraction=clipped.float().mean() if logp.numel() else torch.zeros((), device=logp.device),
                     mean_ratio=ratio.mean() if logp.numel() else torch.zeros((), device=logp.device),
                     kl=kl, correction=correction)
    return total, stats


def forward_kl_from_logits(student_logits, teacher_logits, mask, normalizer=None):
    """Full-vocabulary forward KL teacher||student for the OPSD pilot.

    This is not a union-of-top-k reverse-KL objective. Teacher logits are fixed;
    gradients flow only through the student.
    """
    import torch
    mask = mask.bool()
    if student_logits.shape != teacher_logits.shape or student_logits.shape[:-1] != mask.shape:
        raise ValueError("aligned student/teacher logits and position mask required")
    if not bool(torch.isfinite(student_logits).all()) or not bool(torch.isfinite(teacher_logits).all()):
        raise ValueError("nonfinite OPSD logits")
    if normalizer is None:
        normalizer = max(int(mask.sum()), 1)
    if not math.isfinite(normalizer) or normalizer <= 0:
        raise ValueError("positive finite OPSD normalizer required")
    student = student_logits[mask].float().log_softmax(-1)
    with torch.no_grad():
        teacher = teacher_logits[mask].float().log_softmax(-1)
        probability = teacher.exp()
    per_token = (probability * (teacher - student)).sum(-1)
    return per_token.sum() / normalizer


def stratified_token_normalizers(records, cell_keys):
    """Token counts per cell for a cell-weighted joint objective.

    Every cell contributes its token mean first, preventing long English traces
    from silently dominating the global objective. Records and keys are aligned
    and validated, including domain/lang/mode/family from policy.cell_key.
    """
    from .policy import normalization_cell
    if len(records) != len(cell_keys):
        raise ValueError("record/cell key lengths differ")
    counts = {}
    for record, key in zip(records, cell_keys):
        cell = normalization_cell(key)
        mask = record.get("loss_spans")
        if not mask:
            raise ValueError("assistant spans required for token normalization")
        count = sum(hi - lo for lo, hi in mask)
        if count <= 0:
            raise ValueError("empty assistant target")
        counts[cell] = counts.get(cell, 0) + count
    return counts


def cell_weighted_losses(losses, cell_keys, weights):
    """Average already-normalized cell losses using declared cell weights."""
    if len(losses) != len(cell_keys):
        raise ValueError("loss and cell key lengths differ")
    cells = [normalization_cell(key) for key in cell_keys]
    unique = set(cells)
    if set(weights) != unique:
        raise ValueError("cell weights differ from observed cells")
    if any(not math.isfinite(float(weight)) or float(weight) < 0 for weight in weights.values()):
        raise ValueError("invalid cell weight")
    if not math.isclose(sum(float(weights[cell]) for cell in unique), 1.0, rel_tol=1e-9, abs_tol=1e-12):
        raise ValueError("cell weights must sum to one")
    return sum(float(weights[cell]) * loss for cell, loss in zip(cells, losses))


def objective_weights(cells, target_shares=None):
    """Split declared domain mass evenly over observed lang/mode strata.

    Every joint update must contain all five domains. Per-cell token means then
    realize the declared domain shares without allowing long traces to dominate.
    """
    from .policy import DOMAINS, TARGET_SHARES, normalization_cell, validate_shares
    cells = [normalization_cell(cell) for cell in cells]
    observed = set(cells)
    target_shares = TARGET_SHARES if target_shares is None else target_shares
    validate_shares(target_shares, DOMAINS, "objective")
    present = {cell[0] for cell in observed}
    if present != set(DOMAINS):
        raise ValueError("joint objective requires all capability domains")
    counts = {domain: sum(cell[0] == domain for cell in observed) for domain in DOMAINS}
    return {cell: target_shares[cell[0]] / counts[cell[0]] for cell in observed}


def ratio_statistics(logp, old_logp):
    """Importance ratio, ESS and clipping diagnostics without a trust claim."""
    if len(logp) != len(old_logp):
        raise ValueError("logprob sequences differ in length")
    if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x)
           for x in list(logp) + list(old_logp)):
        raise ValueError("finite numeric logprobs required")
    if any(new - old > 20 or old - new > 20 for new, old in zip(logp, old_logp)):
        raise ValueError("logprob ratio outside numerical trust region")
    ratios = [math.exp(new - old) for new, old in zip(logp, old_logp)]
    if not ratios:
        return dict(ratio=0.0, ess=0.0, clip_fraction=0.0)
    total = sum(ratios)
    square = sum(x * x for x in ratios)
    return dict(ratio=total / len(ratios), ess=total * total / max(square, 1e-30),
                clip_fraction=sum(x > 1.28 or x < .8 for x in ratios) / len(ratios))
