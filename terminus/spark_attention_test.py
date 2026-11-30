"""Correctness and opt-in production benchmarks for spark_varlen_attn.

Run small tests with:
    python -m pytest terminus/spark_attention_test.py -q

On the MI300X, add SPARK_ATTENTION_PRODUCTION=1 for finite full-size backward
checks or SPARK_ATTENTION_BENCHMARK=1 for reference timing comparisons.
CPU checks use 1e-4 tolerances. GPU output/gradient checks use BF16-appropriate
2e-2/3e-2 relative tolerances; strict 1e-4 is below one BF16 ulp for much of
the test range and is not a meaningful generic GPU kernel tolerance.
"""
from __future__ import annotations

import importlib.util
import math
import os
import time

import pytest
import torch

from terminus.document_attention import DocumentLayout, reference_attention
from terminus.spark_attention import spark_varlen_attn, spark_varlen_attn_backward


def _gpu_available():
    return torch.cuda.is_available() and importlib.util.find_spec("triton") is not None


def _packed_inputs(lengths, heads, kv_heads, head_dim, device, *, seed=7, scale=0.25):
    generator = torch.Generator(device=device).manual_seed(seed)
    total = sum(lengths)

    def make(shape):
        return (torch.randn(shape, generator=generator, device=device, dtype=torch.float32) * scale).to(
            torch.bfloat16
        ).requires_grad_()

    q = make((total, heads, head_dim))
    k = make((total, kv_heads, head_dim))
    v = make((total, kv_heads, head_dim))
    cumulative = [0]
    for length in lengths:
        cumulative.append(cumulative[-1] + length)
    cu = torch.tensor(cumulative, device=device, dtype=torch.int32)
    return q, k, v, cu


def _head_map(q, k):
    return torch.arange(q.shape[1], device=q.device) * k.shape[1] // q.shape[1]


def _reference(q, k, v, lengths, window_size):
    outputs = []
    start = 0
    local_window = None if window_size[0] < 0 else window_size[0] + 1
    for length in lengths:
        end = start + length
        layout = DocumentLayout.from_cpu([list(range(length))], [[0] * length])
        operands = [x[start:end].transpose(0, 1).unsqueeze(0) for x in (q, k, v)]
        if q.shape[1] % k.shape[1]:
            operands[1] = operands[1][:, _head_map(q, k)]
            operands[2] = operands[2][:, _head_map(q, k)]
        result = reference_attention(*operands, layout, local_window=local_window)
        outputs.append(result[0].transpose(0, 1))
        start = end
    return torch.cat(outputs)


def _reference_lse(q, k, v, lengths, window_size):
    rows = []
    start = 0
    for length in lengths:
        end = start + length
        query = q[start:end].float().transpose(0, 1)
        key = k[start:end].float().transpose(0, 1)[_head_map(q, k)]
        scores = torch.matmul(query, key.transpose(-1, -2)) / math.sqrt(q.shape[-1])
        distance = torch.arange(length, device=q.device)[:, None] - torch.arange(length, device=q.device)[None, :]
        mask = distance >= 0
        if window_size[0] >= 0:
            mask &= distance <= window_size[0]
        rows.append(torch.logsumexp(scores.masked_fill(~mask, -float("inf")), dim=-1))
        start = end
    return torch.cat(rows, dim=1)


def _assert_cpu_close(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)


def _assert_gpu_close(actual, expected, *, gradient=False):
    if gradient:
        torch.testing.assert_close(actual, expected, rtol=3e-2, atol=3e-3)
    else:
        torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-3)


@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize("heads,kv_heads", [(8, 2), (16, 6), (18, 6)])
@pytest.mark.parametrize("window_size", [(-1, -1), (2, 0)])
def test_cpu_reference_and_gradients(head_dim, heads, kv_heads, window_size):
    lengths = [1, 3, 8, 17]
    q, k, v, cu = _packed_inputs(lengths, heads, kv_heads, head_dim, "cpu")
    grad = (torch.randn_like(q.float()) * 0.25).to(torch.bfloat16)
    expected = _reference(q, k, v, lengths, window_size)
    actual, lse = spark_varlen_attn(
        q, k, v, cu, cu, max(lengths), max(lengths), causal=True, window_size=window_size
    )
    _assert_cpu_close(actual, expected)
    _assert_cpu_close(lse, _reference_lse(q, k, v, lengths, window_size))
    actual.backward(grad)
    actual_gradients = [tensor.grad.clone() for tensor in (q, k, v)]
    for tensor in (q, k, v):
        tensor.grad = None
    expected.backward(grad)
    for actual_gradient, tensor in zip(actual_gradients, (q, k, v)):
        _assert_cpu_close(actual_gradient, tensor.grad)


@pytest.mark.skipif(not _gpu_available(), reason="requires a Triton GPU")
@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize("heads,kv_heads", [(8, 2), (16, 6), (18, 6)])
@pytest.mark.parametrize("window_size", [(-1, -1), (2, 0)])
def test_gpu_reference_and_gradients(head_dim, heads, kv_heads, window_size):
    device = torch.device("cuda")
    lengths = [1, 2, 5, 9, 17, 33]
    q, k, v, cu = _packed_inputs(lengths, heads, kv_heads, head_dim, device)
    grad = (torch.randn(q.shape, device=device, dtype=torch.float32) * 0.25).to(torch.bfloat16)
    expected = _reference(q, k, v, lengths, window_size)
    actual, lse = spark_varlen_attn(
        q, k, v, cu, cu, max(lengths), max(lengths), causal=True, window_size=window_size
    )
    _assert_gpu_close(actual, expected)
    torch.testing.assert_close(
        lse, _reference_lse(q, k, v, lengths, window_size), rtol=2e-4, atol=2e-4
    )
    actual.backward(grad)
    actual_gradients = [tensor.grad.clone() for tensor in (q, k, v)]
    for tensor in (q, k, v):
        tensor.grad = None
    expected.backward(grad)
    for actual_gradient, tensor in zip(actual_gradients, (q, k, v)):
        _assert_gpu_close(actual_gradient, tensor.grad, gradient=True)


@pytest.mark.skipif(not _gpu_available(), reason="requires a Triton GPU")
@pytest.mark.parametrize("window_size", [(-1, -1), (511, 0)])
def test_gpu_explicit_backward_is_deterministic(window_size):
    device = torch.device("cuda")
    lengths = [1, 7, 31, 65]
    q, k, v, cu = _packed_inputs(lengths, 8, 2, 256, device)
    out, lse = spark_varlen_attn(
        q, k, v, cu, cu, max(lengths), max(lengths), causal=True, window_size=window_size
    )
    grad = torch.randn_like(out)
    first = spark_varlen_attn_backward(
        q, k, v, out, lse, grad, cu, cu, max(lengths), max(lengths),
        causal=True, window_size=window_size,
    )
    second = spark_varlen_attn_backward(
        q, k, v, out, lse, grad, cu, cu, max(lengths), max(lengths),
        causal=True, window_size=window_size,
    )
    out.backward(grad)
    for a, b, autograd_gradient in zip(first, second, (q.grad, k.grad, v.grad)):
        assert torch.equal(a, b)
        assert torch.equal(a, autograd_gradient)


@pytest.mark.skipif(not _gpu_available(), reason="requires a Triton GPU")
def test_gpu_window_511_boundary():
    device = torch.device("cuda")
    lengths = [514]
    q, k, v, cu = _packed_inputs(lengths, 8, 2, 64, device)
    actual, _ = spark_varlen_attn(q, k, v, cu, cu, 514, 514, causal=True, window_size=(511, 0))
    expected = _reference(q, k, v, lengths, (511, 0))
    _assert_gpu_close(actual, expected)


def _production_case(head_dim, window_size):
    device = torch.device("cuda")
    lengths = [4096] * 16
    q, k, v, cu = _packed_inputs(lengths, 8, 2, head_dim, device, scale=0.1)
    out, lse = spark_varlen_attn(
        q, k, v, cu, cu, 4096, 4096, causal=True, window_size=window_size
    )
    assert out.shape == q.shape and lse.shape == (8, 65536)
    assert torch.isfinite(out).all() and torch.isfinite(lse).all()
    grad = (torch.randn(out.shape, device=device, dtype=torch.float32) * 0.1).to(torch.bfloat16)
    out.backward(grad)
    assert all(torch.isfinite(tensor.grad).all() for tensor in (q, k, v))


@pytest.mark.skipif(
    not _gpu_available() or os.environ.get("SPARK_ATTENTION_PRODUCTION") != "1",
    reason="set SPARK_ATTENTION_PRODUCTION=1 on a large GPU",
)
@pytest.mark.parametrize("head_dim", [128, 256])
@pytest.mark.parametrize("window_size", [(-1, -1), (511, 0)])
def test_gpu_production_shapes_are_finite(head_dim, window_size):
    _production_case(head_dim, window_size)


def _elapsed_ms(function, *, warmup, repetitions):
    for _ in range(warmup):
        function()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repetitions):
        start = time.perf_counter()
        function()
        torch.cuda.synchronize()
        samples.append((time.perf_counter() - start) * 1000)
    return min(samples), sum(samples) / len(samples)


@pytest.mark.skipif(
    not _gpu_available() or os.environ.get("SPARK_ATTENTION_BENCHMARK") != "1",
    reason="set SPARK_ATTENTION_BENCHMARK=1 on a large GPU",
)
@pytest.mark.parametrize("head_dim", [128, 256])
@pytest.mark.parametrize("window_size", [(-1, -1), (511, 0)])
def test_gpu_production_reference_timing(head_dim, window_size, capsys):
    device = torch.device("cuda")
    lengths = [4096] * 16
    q, k, v, cu = _packed_inputs(lengths, 8, 2, head_dim, device, scale=0.1)
    grad = (torch.randn(q.shape, device=device, dtype=torch.float32) * 0.1).to(torch.bfloat16)

    def triton_forward():
        return spark_varlen_attn(
            q, k, v, cu, cu, 4096, 4096, causal=True, window_size=window_size
        )[0]

    def reference_forward():
        return _reference(q, k, v, lengths, window_size)

    def triton_forward_backward():
        for tensor in (q, k, v):
            tensor.grad = None
        triton_forward().backward(grad)

    def reference_forward_backward():
        for tensor in (q, k, v):
            tensor.grad = None
        reference_forward().backward(grad)

    triton_forward_ms = _elapsed_ms(triton_forward, warmup=2, repetitions=5)
    reference_forward_ms = _elapsed_ms(reference_forward, warmup=1, repetitions=2)
    triton_backward_ms = _elapsed_ms(triton_forward_backward, warmup=1, repetitions=3)
    reference_backward_ms = _elapsed_ms(reference_forward_backward, warmup=1, repetitions=1)
    with capsys.disabled():
        print(
            f"hd={head_dim} window={window_size} "
            f"triton fwd min/mean={triton_forward_ms[0]:.3f}/{triton_forward_ms[1]:.3f} ms "
            f"reference fwd min/mean={reference_forward_ms[0]:.3f}/{reference_forward_ms[1]:.3f} ms "
            f"triton fwd+bwd min/mean={triton_backward_ms[0]:.3f}/{triton_backward_ms[1]:.3f} ms "
            f"reference fwd+bwd min/mean={reference_backward_ms[0]:.3f}/{reference_backward_ms[1]:.3f} ms"
        )
