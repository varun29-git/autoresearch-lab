import math

import numpy as np
import pytest
import torch

from spark_cpt.rl_loss import grpo_advantages, grpo_token_loss, opd_reverse_kl, token_logprobs

VOCAB, DIM = 64, 16


def batch(seed, length=11):
    torch.manual_seed(seed)
    hidden = torch.randn(2, length, DIM, requires_grad=True)
    weight = torch.randn(VOCAB, DIM, requires_grad=True)
    targets = torch.randint(0, VOCAB, (2, length))
    mask = torch.rand(2, length) < 0.7
    return hidden, weight, targets, mask


def full_logp(hidden, weight, targets):
    return (hidden @ weight.T).log_softmax(-1).gather(-1, targets[..., None])[..., 0]


def reference_grpo(hidden, weight, targets, mask, old_logp, advantages, ref_logp, kl_coef):
    logp = full_logp(hidden, weight, targets)
    ratio = (logp - old_logp).exp()
    per = -torch.minimum(ratio * advantages, ratio.clamp(0.8, 1.28) * advantages)
    delta = ref_logp - logp
    per = per + kl_coef * (delta.exp() - delta - 1)
    return per[mask].sum() / mask.sum()


def reference_opd(student_logits, teacher_logits, top_k, rows):
    values = []
    for s, t in zip(student_logits[:, :rows], teacher_logits[:, :rows]):
        union = sorted(set(s.topk(top_k).indices.tolist()) | set(t.topk(top_k).indices.tolist()))
        log_s, log_t = s[union].log_softmax(-1), t[union].log_softmax(-1)
        values.append((log_s.exp() * (log_s - log_t)).sum())
    return torch.stack(values)


def test_group_advantages_and_zero_variance_groups_are_flagged():
    rewards = [1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.5, 0.0, 1.0, 0.5, 0.0, 0.0, 0.0, 0.0]
    advantages, keep = grpo_advantages(rewards, 4)
    r = torch.tensor(rewards).view(4, 4)
    expected = (r - r.mean(1, keepdim=True)) / (r.std(1, keepdim=True) + 1e-6)
    torch.testing.assert_close(advantages, expected.flatten())
    assert keep.tolist() == [True] * 4 + [False] * 4 + [True] * 4 + [False] * 4
    assert int((~keep).sum()) // 4 == 2
    assert not advantages[~keep].any()
    with pytest.raises(ValueError):
        grpo_advantages(rewards[:6], 4)


def test_grpo_chunked_loss_matches_full_logits_in_value_and_gradient():
    hidden, weight, targets, mask = batch(0)
    base = full_logp(hidden, weight, targets).detach()
    old_logp, ref_logp = base + 0.3 * torch.randn_like(base), base + 0.3 * torch.randn_like(base)
    advantages = torch.randn_like(base)
    loss, stats = grpo_token_loss(hidden, weight, targets, mask, old_logp, advantages, chunk=3,
                                  ref_logp=ref_logp, kl_coef=0.1)
    loss.backward()
    got = hidden.grad.clone(), weight.grad.clone()
    hidden.grad = weight.grad = None
    expected = reference_grpo(hidden, weight, targets, mask, old_logp, advantages, ref_logp, 0.1)
    expected.backward()
    torch.testing.assert_close(loss, expected.detach(), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(got[0], hidden.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(got[1], weight.grad, rtol=1e-5, atol=1e-5)
    assert stats["tokens"] == int(mask.sum()) and 0 < float(stats["clip_fraction"]) < 1
    torch.testing.assert_close(token_logprobs(hidden, weight, targets, mask, chunk=4), base[mask])
    halved, _ = grpo_token_loss(hidden, weight, targets, mask, old_logp, advantages, chunk=3, ref_logp=ref_logp,
                                kl_coef=0.1, normalizer=2 * int(mask.sum()))
    torch.testing.assert_close(halved, loss.detach() / 2)


def test_ratio_one_with_positive_advantage_gives_minus_mean_advantage():
    hidden, weight, targets, mask = batch(1)
    old_logp = full_logp(hidden, weight, targets).detach()
    advantages = torch.rand(old_logp.shape) + 0.1
    loss, stats = grpo_token_loss(hidden, weight, targets, mask, old_logp, advantages, chunk=5)
    torch.testing.assert_close(loss, -advantages[mask].mean(), rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(stats["mean_ratio"], torch.tensor(1.0))
    assert float(stats["clip_fraction"]) == 0 and float(stats["kl"]) == 0


def test_bf16_head_updates_fp32_master_weight_outside_autocast():
    hidden, weight, targets, mask = batch(17)
    hidden = hidden.detach().bfloat16().requires_grad_()
    with torch.no_grad():
        logits = torch.nn.functional.linear(hidden, weight.bfloat16()).float()
        old = logits.log_softmax(-1).gather(-1, targets[..., None])[..., 0]
    loss, stats = grpo_token_loss(hidden, weight, targets, mask, old, torch.ones_like(old), chunk=3)
    torch.testing.assert_close(stats["mean_ratio"], torch.tensor(1.0))
    loss.backward()
    assert weight.grad.dtype == torch.float32
    assert torch.isfinite(weight.grad).all() and weight.grad.abs().sum() > 0


def test_clipping_engages_above_1_28_and_below_0_8_by_advantage_sign():
    ratios = torch.tensor([1.5, 1.5, 0.6, 0.6, 1.25, 1.30, 0.81, 0.75, 1.1, 0.9])
    signs = torch.tensor([1., -1., 1., -1., 1., 1., -1., -1., 1., -1.])
    clipped = torch.tensor([1, 0, 0, 1, 0, 1, 0, 1, 0, 0], dtype=torch.bool)
    torch.manual_seed(2)
    hidden = torch.randn(1, 10, DIM, requires_grad=True)
    weight, targets = torch.randn(VOCAB, DIM), torch.randint(0, VOCAB, (1, 10))
    mask = torch.ones(1, 10, dtype=torch.bool)
    old_logp = full_logp(hidden, weight, targets).detach() - ratios.log()
    loss, stats = grpo_token_loss(hidden, weight, targets, mask, old_logp, signs[None], chunk=4)
    loss.backward()
    terms = -torch.where(clipped, ratios.clamp(0.8, 1.28), ratios) * signs
    torch.testing.assert_close(loss, terms.mean(), rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(stats["clip_fraction"], clipped.float().mean())
    moved = hidden.grad[0].abs().sum(-1)
    assert (moved[clipped] == 0).all() and (moved[~clipped] > 0).all()


def test_masked_tokens_contribute_nothing_and_get_zero_gradient():
    hidden, weight, targets, mask = batch(3)
    base = full_logp(hidden, weight, targets).detach()
    nan = torch.full_like(base, math.nan)
    old_logp = torch.where(mask, base, nan)
    advantages = torch.where(mask, torch.randn_like(base), nan)
    ref_logp = torch.where(mask, base + 0.2 * torch.randn_like(base), nan)
    loss, stats = grpo_token_loss(hidden, weight, targets, mask, old_logp, advantages, chunk=3,
                                  ref_logp=ref_logp, kl_coef=0.1)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(weight.grad).all()
    assert (hidden.grad[~mask] == 0).all() and (hidden.grad[mask].abs().sum(-1) > 0).all()
    hidden.grad = weight.grad = None
    none = torch.zeros_like(mask)
    empty, stats = grpo_token_loss(hidden, weight, targets, none, old_logp, advantages, chunk=3)
    empty.backward()
    assert float(empty.detach()) == 0 and stats["tokens"] == 0 and not hidden.grad.any()


def test_k3_kl_is_zero_when_policy_equals_reference_and_positive_otherwise():
    hidden, weight, targets, mask = batch(4)
    base = full_logp(hidden, weight, targets).detach()
    old_logp, advantages = base + 0.1 * torch.randn_like(base), torch.randn_like(base)
    plain, _ = grpo_token_loss(hidden, weight, targets, mask, old_logp, advantages, chunk=3)
    same, stats = grpo_token_loss(hidden, weight, targets, mask, old_logp, advantages, chunk=3,
                                  ref_logp=base, kl_coef=0.5)
    assert abs(float(stats["kl"])) < 1e-6
    torch.testing.assert_close(same, plain, rtol=1e-5, atol=1e-6)
    other, stats = grpo_token_loss(hidden, weight, targets, mask, old_logp, advantages, chunk=3,
                                   ref_logp=base + 0.5 * torch.randn_like(base), kl_coef=0.5)
    assert float(stats["kl"]) > 0
    torch.testing.assert_close(other - plain, 0.5 * stats["kl"], rtol=1e-4, atol=1e-6)


def test_opd_chunked_reverse_kl_matches_union_top_k_reference():
    hidden, weight, _, mask = batch(5)
    teacher_hidden, teacher_weight = torch.randn(2, 11, DIM), torch.randn(VOCAB, DIM)
    mean, per_token = opd_reverse_kl(hidden, weight, (teacher_hidden, teacher_weight), mask, top_k=8, chunk=3)
    mean.backward()
    got = hidden.grad.clone(), weight.grad.clone()
    hidden.grad = weight.grad = None
    expected = reference_opd(hidden[mask] @ weight.T, teacher_hidden[mask] @ teacher_weight.T, 8, VOCAB)
    expected.mean().backward()
    torch.testing.assert_close(mean, expected.mean().detach(), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(per_token[mask], expected.detach(), rtol=1e-5, atol=1e-5)
    assert not per_token[~mask].any()
    torch.testing.assert_close(got[0], hidden.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(got[1], weight.grad, rtol=1e-5, atol=1e-5)
    from_logits, _ = opd_reverse_kl(hidden, weight, teacher_hidden @ teacher_weight.T, mask, top_k=8, chunk=4)
    torch.testing.assert_close(from_logits, mean.detach(), rtol=1e-5, atol=1e-5)


def test_opd_is_zero_for_an_identical_teacher_and_positive_otherwise():
    hidden, weight, _, mask = batch(6)
    same, per_token = opd_reverse_kl(hidden, weight, (hidden.detach(), weight.detach()), mask, chunk=3)
    assert abs(float(same.detach())) < 1e-5 and per_token.abs().max() < 1e-5
    other, per_token = opd_reverse_kl(hidden, weight, (torch.randn(2, 11, DIM), weight.detach()), mask, top_k=8,
                                      chunk=3)
    assert float(other.detach()) > 0 and (per_token[mask] > 0).all()


def test_opd_rows_restriction_ignores_rows_at_and_above_n():
    hidden, weight, _, mask = batch(7)
    teacher_hidden, teacher_weight = torch.randn(2, 11, DIM), torch.randn(VOCAB, DIM)
    mean, per_token = opd_reverse_kl(hidden, weight, (teacher_hidden, teacher_weight), mask, top_k=8, rows=40,
                                     chunk=3)
    expected = reference_opd(hidden[mask] @ weight[:40].T, teacher_hidden[mask] @ teacher_weight[:40].T, 8, 40)
    torch.testing.assert_close(per_token[mask], expected.detach(), rtol=1e-5, atol=1e-5)
    with torch.no_grad():
        loud_student, loud_teacher = weight.clone(), teacher_weight.clone()
        loud_student[40:] += 100 * torch.randn(VOCAB - 40, DIM); loud_teacher[40:] += 100 * torch.randn(VOCAB - 40, DIM)
    moved, moved_per_token = opd_reverse_kl(hidden, loud_student, (teacher_hidden, loud_teacher), mask, top_k=8,
                                            rows=40, chunk=3)
    torch.testing.assert_close(moved, mean)
    torch.testing.assert_close(moved_per_token, per_token)
    whole, _ = opd_reverse_kl(hidden, weight, (teacher_hidden, teacher_weight), mask, top_k=64, rows=40, chunk=3)
    log_s = (hidden[mask] @ weight[:40].T).log_softmax(-1)
    log_t = (teacher_hidden[mask] @ teacher_weight[:40].T).log_softmax(-1)
    torch.testing.assert_close(whole, (log_s.exp() * (log_s - log_t)).sum(-1).mean().detach(), rtol=1e-5, atol=1e-5)
    with pytest.raises(ValueError):
        opd_reverse_kl(hidden, weight, torch.randn(2, 11, 32), mask, rows=40)


def test_autograd_never_holds_more_than_one_chunk_of_logits():
    torch.manual_seed(9)
    hidden, weight = torch.randn(4, 300, DIM, requires_grad=True), torch.randn(VOCAB, DIM, requires_grad=True)
    targets, mask, zeros = torch.randint(0, VOCAB, (4, 300)), torch.ones(4, 300, dtype=torch.bool), torch.zeros(4, 300)
    teacher = (torch.randn(4, 300, DIM), torch.randn(VOCAB, DIM))
    for loss in (lambda: grpo_token_loss(hidden, weight, targets, mask, zeros, torch.randn(4, 300), chunk=16,
                                         ref_logp=zeros, kl_coef=0.1)[0],
                 lambda: opd_reverse_kl(hidden, weight, teacher, mask, top_k=8, chunk=16)[0]):
        sizes = []
        with torch.autograd.graph.saved_tensors_hooks(lambda t: sizes.append(t.numel()) or t, lambda t: t):
            value = loss()
        value.backward()
        assert max(sizes) <= 1200 < 1200 * VOCAB


def test_hooked_hidden_gives_the_model_log_probs_and_grpo_reaches_every_parameter():
    from terminus.document_attention import DocumentLayout
    from terminus.spark import SparkBitNetLlama, spark_x26_1_7b_config
    from terminus.spark_test import _tiny_overrides
    from spark_cpt.train import final_hidden

    torch.manual_seed(8)
    model = SparkBitNetLlama(spark_x26_1_7b_config(**(_tiny_overrides() | dict(
        fused_pointwise=False, fused_qkv=False, gradient_checkpointing=True)))).float().train()
    box = final_hidden(model)
    inputs = torch.randint(3, 97, (2, 12)); inputs[:, 0] = 0
    positions = np.zeros((2, 12), dtype=np.int64); segments = np.full((2, 12), -1, dtype=np.int64)
    positions[0, :12], positions[1, :9] = np.arange(12), np.arange(9); segments[0, :12], segments[1, :9] = 0, 0
    targets = torch.where(torch.from_numpy(segments) >= 0, torch.randint(3, 97, (2, 12)), -100)
    result = model(inputs, targets, return_logits=False, document_layout=DocumentLayout.from_cpu(positions, segments))
    mask = targets != -100
    logp = token_logprobs(box[0], model.tok_embeddings.weight, targets, mask, chunk=5)
    torch.testing.assert_close(-logp.sum(), result["loss_sum"].float(), rtol=1e-5, atol=1e-4)
    old = torch.zeros(targets.shape); old[mask] = logp.detach()
    loss, stats = grpo_token_loss(box[0], model.tok_embeddings.weight, targets, mask, old,
                                  torch.randn(targets.shape), chunk=5)
    loss.backward()
    assert stats["tokens"] == int(mask.sum())
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad)
