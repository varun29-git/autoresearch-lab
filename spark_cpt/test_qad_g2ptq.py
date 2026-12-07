import copy

import pytest
import torch

from spark_cpt.qad_g2ptq import (StageStatistics, cholesky_inverse, native_ranges,
    quantize_native, trust_region, upstream_identity)
from spark_cpt.qad_int2 import (GROUP, MIN_RANGE, pack_q2k, reconstruction, unpack_q2k)


def fixture(rows=2, columns=512):
    torch.manual_seed(101)
    weight = torch.randn(rows, columns) * .03
    x = torch.randn(17, columns)
    hessian = (x.T @ x / len(x)).unsqueeze(0)
    hessian += torch.eye(columns).unsqueeze(0) * 1e-3
    gradient = torch.randn_like(weight) * 1e-4
    return weight, hessian, gradient


def naive_gptq(weight, hessian, ranges, permutation=None):
    inverse, _, dead, _ = cholesky_inverse(hessian)
    work = weight.clone()
    work[:, dead] = 0
    if permutation is None:
        permutation = torch.arange(weight.shape[1])
    inverse = inverse[permutation][:, permutation]
    factor = torch.linalg.cholesky(inverse, upper=True)
    work = work[:, permutation]
    output = torch.empty_like(work)
    groups = ranges.reshape(weight.shape[0], -1)
    for column in range(weight.shape[1]):
        values = work[:, column]
        original_group = int(permutation[column]) // GROUP
        alpha = groups[:, original_group].clamp_min(MIN_RANGE)
        code = (values / alpha * 2 + 1.5).round().clamp(0, 3)
        q = code * (alpha * .5).half().float() - (alpha * .75).half().float()
        error = (values - q) / factor[column, column]
        output[:, column] = q
        if column + 1 < weight.shape[1]:
            work[:, column + 1:] -= error[:, None] * factor[column, column + 1:]
    return output[:, torch.argsort(permutation)]


def test_pinned_upstream_and_cholesky_match_direct_inverse():
    assert upstream_identity()['revision'] == '4cae20597cb4bc66c8699adb67b7ff001514c932'
    _, hessian, _ = fixture()
    inverse, factor, dead, damping = cholesky_inverse(hessian[0])
    assert not dead.any() and damping == .01
    damped = hessian[0] + torch.eye(hessian.shape[-1]) * (.01 * torch.diagonal(hessian[0]).mean())
    torch.testing.assert_close(inverse @ damped, torch.eye(hessian.shape[-1]), rtol=2e-4, atol=2e-3)
    torch.testing.assert_close(factor.T @ factor, inverse, rtol=2e-4, atol=2e-5)


def test_trust_region_has_gptq_limit_and_bounded_finite_strength():
    weight, hessian, gradient = fixture()
    inverse, _, _, _ = cholesky_inverse(hessian[0])
    quantized = weight + torch.randn_like(weight) * .01
    assert not trust_region(weight, quantized, gradient, inverse, 0).any()
    assert not trust_region(weight, quantized, torch.zeros_like(weight), inverse, 2).any()
    for alpha in (1e-8, .1, 1, 3, 100):
        beta = trust_region(weight, quantized, gradient, inverse, alpha)
        assert torch.isfinite(beta).all() and ((0 <= beta) & (beta <= 1)).all()


def test_zero_gradient_matches_independent_naive_gptq():
    weight, hessian, gradient = fixture(rows=2, columns=256)
    ranges = native_ranges(weight, torch.diagonal(hessian[0]).expand_as(weight))
    expected = naive_gptq(weight, hessian[0], ranges)
    result = quantize_native(weight, hessian, gradient, channel_groups=1, alpha=0,
                             act_order=False, block_size=256)
    torch.testing.assert_close(result.weight, expected, rtol=2e-4, atol=2e-6)
    assert result.metrics['mean_trust_region'] == 0


def test_activation_order_matches_independent_permuted_gptq():
    weight, hessian, gradient = fixture(rows=2, columns=512)
    ranges = native_ranges(weight, torch.diagonal(hessian[0]).expand_as(weight))
    permutation = torch.argsort(torch.diagonal(hessian[0]), descending=True)
    expected = naive_gptq(weight, hessian[0], ranges, permutation)
    result = quantize_native(weight, hessian, gradient, channel_groups=1, alpha=0,
                             act_order=True, block_size=64)
    torch.testing.assert_close(result.weight, expected, rtol=2e-4, atol=2e-6)


def test_every_candidate_is_exact_standard_q2k_with_and_without_actorder():
    weight, hessian, gradient = fixture()
    for act_order in (False, True):
        result = quantize_native(weight, hessian, gradient, channel_groups=1,
                                 alpha=.5, act_order=act_order, block_size=64)
        deployed = reconstruction(result.weight, result.ranges)[0]
        torch.testing.assert_close(deployed, result.weight, rtol=0, atol=0)
        packed = pack_q2k(result.weight, result.ranges)
        restored = torch.from_numpy(unpack_q2k(packed, weight.shape))
        torch.testing.assert_close(restored, result.weight, rtol=0, atol=0)
        assert packed.shape == (weight.shape[0], weight.shape[1] // GROUP * 84)
        assert result.metrics['weight_mse'] > 0


def test_hessian_weighted_ranges_never_accept_nonfinite_or_bad_shapes():
    weight, hessian, _ = fixture(columns=256)
    ranges = native_ranges(weight, torch.diagonal(hessian[0]).expand_as(weight))
    assert ranges.shape == (2, 1) and torch.isfinite(ranges).all() and (ranges > 0).all()
    with pytest.raises(ValueError, match='complete Q2_K'):
        quantize_native(weight[:, :255], hessian[:, :255, :255])
    with pytest.raises(ValueError, match='finite'):
        quantize_native(weight.clone().fill_(float('nan')), hessian)


def test_streaming_statistics_are_normalized_by_real_token_count():
    torch.manual_seed(108)
    module = torch.nn.Linear(GROUP, 4, bias=False)
    target_module = copy.deepcopy(module)
    x = torch.randn(2, 3, GROUP)
    target = target_module(x).detach()
    noise = torch.randn_like(target) * target.shape[-1] ** .5

    def collect(repeats):
        stats = StageStatistics([module], channel_groups=2)
        try:
            for _ in range(repeats):
                module.weight.grad = None
                output = module(x)
                fisher = (output - (output + noise).detach()).square().mean() / 2
                exact = (output - target).square().mean() / 2
                stats.backward(fisher, exact)
            return stats.finish()
        finally:
            stats.close()

    hessians1, gradients1 = collect(1)
    hessians2, gradients2 = collect(2)
    torch.testing.assert_close(hessians1[module], hessians2[module], rtol=1e-5, atol=1e-7)
    torch.testing.assert_close(gradients1[module], gradients2[module], rtol=1e-5, atol=1e-7)
    assert torch.isfinite(hessians1[module]).all() and torch.isfinite(gradients1[module]).all()


def test_target_normalization_uses_global_selected_token_denominator():
    module = torch.nn.Linear(GROUP, 4, bias=False)
    x = torch.randn(2, 3, GROUP)
    stats = StageStatistics([module], channel_groups=2)
    try:
        for targets in (2, 4):
            module.weight.grad = None
            output = module(x)
            stats.backward(output.sum() * 0., output.sum(), normalization_tokens=targets)
        _, gradients = stats.finish()
        assert stats.tokens == 6
        expected = torch.autograd.grad(module(x).sum(), module.weight)[0]
        torch.testing.assert_close(gradients[module], expected, rtol=1e-5, atol=1e-6)
    finally:
        stats.close()
