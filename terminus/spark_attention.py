"""Packed variable-length attention for Spark, with deterministic Triton backward.

Q/K/V use [tokens, heads, head_dim] storage and documents may have unequal
lengths. Causality is bottom-right aligned when query and key lengths differ.
The GPU path requires BF16 tensors on a Triton-compatible device. The CPU path
is a PyTorch reference fallback, not a Triton CPU implementation.

Query heads map to KV heads by ``q_head * kv_heads // q_heads``. This is the
usual contiguous GQA mapping when the counts divide evenly and also defines a
balanced mapping for 16/6. The backward launches independent DQ and DK/DV
passes. Each output tile has a single owner and mapped query heads are
accumulated in a fixed loop, so no atomics or random-order floating-point
reductions are used. LSE is laid out as [query_heads, total_query_tokens] and
stores natural logarithms in FP32.
"""
from __future__ import annotations

import math
import operator

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None


_LOG2E = 1.4426950408889634
_LN2 = 0.6931471805599453
_SUPPORTED_HEAD_DIMS = {64, 128, 256}


if triton is not None:

    @triton.jit
    def _spark_fwd(
        Q, K, V, O, LSE, CU_Q, CU_K,
        stride_qt: tl.constexpr, stride_qh: tl.constexpr,
        stride_kt: tl.constexpr, stride_kh: tl.constexpr,
        stride_vt: tl.constexpr, stride_vh: tl.constexpr,
        stride_ot: tl.constexpr, stride_oh: tl.constexpr,
        total_q, sm_scale,
        Q_HEADS: tl.constexpr, KV_HEADS: tl.constexpr, HEAD_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
        CAUSAL: tl.constexpr, WINDOW_LEFT: tl.constexpr, WINDOW_RIGHT: tl.constexpr,
    ):
        start_m = tl.program_id(0) * BLOCK_M
        doc = tl.program_id(1)
        head = tl.program_id(2)
        q_begin = tl.load(CU_Q + doc)
        q_end = tl.load(CU_Q + doc + 1)
        k_begin = tl.load(CU_K + doc)
        k_end = tl.load(CU_K + doc + 1)
        q_len = q_end - q_begin
        k_len = k_end - k_begin
        if start_m < q_len:
            offs_m = start_m + tl.arange(0, BLOCK_M)
            offs_n = tl.arange(0, BLOCK_N)
            offs_d = tl.arange(0, HEAD_DIM)
            q_mask = offs_m < q_len
            q_offset = q_begin * stride_qt + head * stride_qh + offs_m[:, None] * stride_qt + offs_d[None, :]
            q = tl.load(Q + q_offset, q_mask[:, None], other=0.0)
            kv_head = head * KV_HEADS // Q_HEADS
            k_base = K + k_begin * stride_kt + kv_head * stride_kh
            v_base = V + k_begin * stride_vt + kv_head * stride_vh
            m_i = tl.full((BLOCK_M,), float("-inf"), tl.float32)
            l_i = tl.zeros((BLOCK_M,), tl.float32)
            acc = tl.zeros((BLOCK_M, HEAD_DIM), tl.float32)
            position_offset = k_len - q_len
            qk_scale = sm_scale * _LOG2E
            lo = 0
            hi = k_len
            if WINDOW_LEFT >= 0:
                lo = tl.maximum(0, (start_m + position_offset - WINDOW_LEFT) // BLOCK_N * BLOCK_N)
            if CAUSAL or WINDOW_RIGHT >= 0:
                tile_q_end = tl.minimum(q_len, start_m + BLOCK_M)
                hi = tl.minimum(k_len, tile_q_end + position_offset + WINDOW_RIGHT)
            for start_n in range(lo, hi, BLOCK_N):
                keys = start_n + offs_n
                k = tl.load(
                    k_base + keys[:, None] * stride_kt + offs_d[None, :],
                    (keys < k_len)[:, None], other=0.0,
                )
                scores = tl.dot(q, tl.trans(k))
                mask = q_mask[:, None] & (keys < k_len)[None, :]
                distance = offs_m[:, None] + position_offset - keys[None, :]
                if CAUSAL or WINDOW_RIGHT >= 0:
                    mask = mask & (distance >= -WINDOW_RIGHT)
                if WINDOW_LEFT >= 0:
                    mask = mask & (distance <= WINDOW_LEFT)
                scores = tl.where(mask, scores, float("-inf"))
                m_new = tl.maximum(m_i, tl.max(scores, axis=1) * qk_scale)
                m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
                p = tl.exp2(scores * qk_scale - m_safe[:, None])
                alpha = tl.exp2(m_i - m_safe)
                l_i = l_i * alpha + tl.sum(p, axis=1)
                values = tl.load(
                    v_base + keys[:, None] * stride_vt + offs_d[None, :],
                    (keys < k_len)[:, None], other=0.0,
                )
                acc = acc * alpha[:, None] + tl.dot(p.to(Q.dtype.element_ty), values)
                m_i = m_new
            l_safe = tl.where(l_i > 0, l_i, 1.0)
            result = tl.where((l_i > 0)[:, None], acc / l_safe[:, None], 0.0)
            o_offset = q_begin * stride_ot + head * stride_oh + offs_m[:, None] * stride_ot + offs_d[None, :]
            tl.store(O + o_offset, result.to(O.dtype.element_ty), q_mask[:, None])
            row_lse = tl.where(l_i > 0, m_i * _LN2 + tl.log(l_i), float("-inf"))
            tl.store(LSE + head * total_q + q_begin + offs_m, row_lse, q_mask)


    @triton.jit
    def _spark_delta(
        O, DO, DELTA, CU_Q,
        stride_ot: tl.constexpr, stride_oh: tl.constexpr,
        stride_dt: tl.constexpr, stride_dh: tl.constexpr,
        total_q,
        HEAD_DIM: tl.constexpr, BLOCK_M: tl.constexpr,
    ):
        start_m = tl.program_id(0) * BLOCK_M
        doc = tl.program_id(1)
        head = tl.program_id(2)
        q_begin = tl.load(CU_Q + doc)
        q_end = tl.load(CU_Q + doc + 1)
        q_len = q_end - q_begin
        if start_m < q_len:
            offs_m = start_m + tl.arange(0, BLOCK_M)
            offs_d = tl.arange(0, HEAD_DIM)
            mask = (offs_m < q_len)[:, None]
            o_offset = q_begin * stride_ot + head * stride_oh + offs_m[:, None] * stride_ot + offs_d[None, :]
            d_offset = q_begin * stride_dt + head * stride_dh + offs_m[:, None] * stride_dt + offs_d[None, :]
            out = tl.load(O + o_offset, mask, other=0.0).to(tl.float32)
            grad = tl.load(DO + d_offset, mask, other=0.0).to(tl.float32)
            delta = tl.sum(out * grad, axis=1)
            tl.store(DELTA + head * total_q + q_begin + offs_m, delta, offs_m < q_len)


    @triton.jit
    def _spark_bwd_dq(
        Q, K, V, DO, O, LSE, DELTA, DQ, CU_Q, CU_K,
        stride_qt: tl.constexpr, stride_qh: tl.constexpr,
        stride_kt: tl.constexpr, stride_kh: tl.constexpr,
        stride_vt: tl.constexpr, stride_vh: tl.constexpr,
        stride_dt: tl.constexpr, stride_dh: tl.constexpr,
        stride_ot: tl.constexpr, stride_oh: tl.constexpr,
        stride_gqt: tl.constexpr, stride_gqh: tl.constexpr,
        total_q, sm_scale,
        Q_HEADS: tl.constexpr, KV_HEADS: tl.constexpr, HEAD_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
        CAUSAL: tl.constexpr, WINDOW_LEFT: tl.constexpr, WINDOW_RIGHT: tl.constexpr,
    ):
        start_m = tl.program_id(0) * BLOCK_M
        doc = tl.program_id(1)
        head = tl.program_id(2)
        q_begin = tl.load(CU_Q + doc)
        q_end = tl.load(CU_Q + doc + 1)
        k_begin = tl.load(CU_K + doc)
        k_end = tl.load(CU_K + doc + 1)
        q_len = q_end - q_begin
        k_len = k_end - k_begin
        if start_m < q_len:
            offs_m = start_m + tl.arange(0, BLOCK_M)
            offs_n = tl.arange(0, BLOCK_N)
            offs_d = tl.arange(0, HEAD_DIM)
            q_mask = offs_m < q_len
            q_offset = q_begin * stride_qt + head * stride_qh + offs_m[:, None] * stride_qt + offs_d[None, :]
            o_offset = q_begin * stride_ot + head * stride_oh + offs_m[:, None] * stride_ot + offs_d[None, :]
            d_offset = q_begin * stride_dt + head * stride_dh + offs_m[:, None] * stride_dt + offs_d[None, :]
            q = tl.load(Q + q_offset, q_mask[:, None], other=0.0)
            grad = tl.load(DO + d_offset, q_mask[:, None], other=0.0)
            row_lse = tl.load(LSE + head * total_q + q_begin + offs_m, q_mask, other=float("inf"))
            delta = tl.load(DELTA + head * total_q + q_begin + offs_m, q_mask, other=0.0)
            kv_head = head * KV_HEADS // Q_HEADS
            k_base = K + k_begin * stride_kt + kv_head * stride_kh
            v_base = V + k_begin * stride_vt + kv_head * stride_vh
            dq = tl.zeros((BLOCK_M, HEAD_DIM), tl.float32)
            position_offset = k_len - q_len
            qk_scale = sm_scale * _LOG2E
            lo = 0
            hi = k_len
            if WINDOW_LEFT >= 0:
                lo = tl.maximum(0, (start_m + position_offset - WINDOW_LEFT) // BLOCK_N * BLOCK_N)
            if CAUSAL or WINDOW_RIGHT >= 0:
                tile_q_end = tl.minimum(q_len, start_m + BLOCK_M)
                hi = tl.minimum(k_len, tile_q_end + position_offset + WINDOW_RIGHT)
            for start_n in range(lo, hi, BLOCK_N):
                keys = start_n + offs_n
                key_mask = keys < k_len
                k = tl.load(
                    k_base + keys[:, None] * stride_kt + offs_d[None, :],
                    key_mask[:, None], other=0.0,
                )
                values = tl.load(
                    v_base + keys[:, None] * stride_vt + offs_d[None, :],
                    key_mask[:, None], other=0.0,
                )
                scores = tl.dot(q, tl.trans(k))
                mask = q_mask[:, None] & key_mask[None, :]
                distance = offs_m[:, None] + position_offset - keys[None, :]
                if CAUSAL or WINDOW_RIGHT >= 0:
                    mask = mask & (distance >= -WINDOW_RIGHT)
                if WINDOW_LEFT >= 0:
                    mask = mask & (distance <= WINDOW_LEFT)
                p = tl.exp2(scores * qk_scale - row_lse[:, None] * _LOG2E)
                p = tl.where(mask, p, 0.0)
                dp = tl.dot(grad, tl.trans(values))
                ds = p * (dp - delta[:, None]) * sm_scale
                dq += tl.dot(ds.to(Q.dtype.element_ty), k)
            gq_offset = q_begin * stride_gqt + head * stride_gqh + offs_m[:, None] * stride_gqt + offs_d[None, :]
            tl.store(DQ + gq_offset, dq.to(DQ.dtype.element_ty), q_mask[:, None])


    @triton.jit
    def _spark_bwd_dkdv(
        Q, K, V, DO, O, LSE, DELTA, DK, DV, CU_Q, CU_K,
        stride_qt: tl.constexpr, stride_qh: tl.constexpr,
        stride_kt: tl.constexpr, stride_kh: tl.constexpr,
        stride_vt: tl.constexpr, stride_vh: tl.constexpr,
        stride_dt: tl.constexpr, stride_dh: tl.constexpr,
        stride_ot: tl.constexpr, stride_oh: tl.constexpr,
        stride_gkt: tl.constexpr, stride_gkh: tl.constexpr,
        stride_gvt: tl.constexpr, stride_gvh: tl.constexpr,
        total_q, sm_scale,
        Q_HEADS: tl.constexpr, KV_HEADS: tl.constexpr, HEAD_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
        CAUSAL: tl.constexpr, WINDOW_LEFT: tl.constexpr, WINDOW_RIGHT: tl.constexpr,
    ):
        start_n = tl.program_id(0) * BLOCK_N
        doc = tl.program_id(1)
        kv_head = tl.program_id(2)
        q_begin = tl.load(CU_Q + doc)
        q_end = tl.load(CU_Q + doc + 1)
        k_begin = tl.load(CU_K + doc)
        k_end = tl.load(CU_K + doc + 1)
        q_len = q_end - q_begin
        k_len = k_end - k_begin
        if start_n < k_len:
            offs_m = tl.arange(0, BLOCK_M)
            offs_n = start_n + tl.arange(0, BLOCK_N)
            offs_d = tl.arange(0, HEAD_DIM)
            key_mask = offs_n < k_len
            k_offset = k_begin * stride_kt + kv_head * stride_kh + offs_n[:, None] * stride_kt + offs_d[None, :]
            v_offset = k_begin * stride_vt + kv_head * stride_vh + offs_n[:, None] * stride_vt + offs_d[None, :]
            k = tl.load(K + k_offset, key_mask[:, None], other=0.0)
            values = tl.load(V + v_offset, key_mask[:, None], other=0.0)
            dk = tl.zeros((BLOCK_N, HEAD_DIM), tl.float32)
            dv = tl.zeros((BLOCK_N, HEAD_DIM), tl.float32)
            position_offset = k_len - q_len
            qk_scale = sm_scale * _LOG2E
            lo = 0
            hi = q_len
            if CAUSAL or WINDOW_RIGHT >= 0:
                lo = tl.maximum(0, (start_n - position_offset - WINDOW_RIGHT) // BLOCK_M * BLOCK_M)
            if WINDOW_LEFT >= 0:
                tile_k_end = tl.minimum(k_len, start_n + BLOCK_N)
                hi = tl.minimum(q_len, tile_k_end - position_offset + WINDOW_LEFT)
            head_begin = (kv_head * Q_HEADS + KV_HEADS - 1) // KV_HEADS
            head_end = ((kv_head + 1) * Q_HEADS + KV_HEADS - 1) // KV_HEADS
            for head in range(head_begin, head_end):
                for start_m in range(lo, hi, BLOCK_M):
                    queries = start_m + offs_m
                    query_mask = queries < q_len
                    q_offset = q_begin * stride_qt + head * stride_qh + queries[:, None] * stride_qt + offs_d[None, :]
                    d_offset = q_begin * stride_dt + head * stride_dh + queries[:, None] * stride_dt + offs_d[None, :]
                    q = tl.load(Q + q_offset, query_mask[:, None], other=0.0)
                    grad = tl.load(DO + d_offset, query_mask[:, None], other=0.0)
                    row_lse = tl.load(LSE + head * total_q + q_begin + queries, query_mask, other=float("inf"))
                    delta = tl.load(DELTA + head * total_q + q_begin + queries, query_mask, other=0.0)
                    scores = tl.dot(k, tl.trans(q))
                    mask = key_mask[:, None] & query_mask[None, :]
                    distance = queries[None, :] + position_offset - offs_n[:, None]
                    if CAUSAL or WINDOW_RIGHT >= 0:
                        mask = mask & (distance >= -WINDOW_RIGHT)
                    if WINDOW_LEFT >= 0:
                        mask = mask & (distance <= WINDOW_LEFT)
                    p = tl.exp2(scores * qk_scale - row_lse[None, :] * _LOG2E)
                    p = tl.where(mask, p, 0.0)
                    dv += tl.dot(p.to(V.dtype.element_ty), grad)
                    dp = tl.dot(values, tl.trans(grad))
                    ds = p * (dp - delta[None, :]) * sm_scale
                    dk += tl.dot(ds.to(K.dtype.element_ty), q)
            dk_offset = k_begin * stride_gkt + kv_head * stride_gkh + offs_n[:, None] * stride_gkt + offs_d[None, :]
            dv_offset = k_begin * stride_gvt + kv_head * stride_gvh + offs_n[:, None] * stride_gvt + offs_d[None, :]
            tl.store(DK + dk_offset, dk.to(DK.dtype.element_ty), key_mask[:, None])
            tl.store(DV + dv_offset, dv.to(DV.dtype.element_ty), key_mask[:, None])


def _window(causal, window_size):
    try:
        left, right = (operator.index(value) for value in window_size)
    except (TypeError, ValueError) as error:
        raise ValueError("window_size must be a (left, right) pair of integers") from error
    if left < -1 or right < -1:
        raise ValueError("window sizes must be nonnegative or -1 for unlimited")
    if causal and right not in (-1, 0):
        raise ValueError("causal attention requires window_size right to be 0 or -1")
    return left, 0 if causal else right


def _validate(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, causal, window_size):
    if not all(isinstance(x, torch.Tensor) for x in (q, k, v, cu_seqlens_q, cu_seqlens_k)):
        raise TypeError("Q/K/V and cumulative sequence lengths must be tensors")
    if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
        raise ValueError("Q/K/V must have [tokens, heads, head_dim] shapes")
    if q.shape[2] not in _SUPPORTED_HEAD_DIMS or k.shape != (k.shape[0], k.shape[1], q.shape[2]) or v.shape != k.shape:
        raise ValueError("Q/K/V must share head_dim 64, 128, or 256 and K/V must have identical shapes")
    if q.shape[1] == 0 or k.shape[1] == 0 or q.shape[1] < k.shape[1]:
        raise ValueError("attention requires at least as many nonzero query heads as KV heads")
    if q.device != k.device or q.device != v.device:
        raise ValueError("Q/K/V must be colocated")
    if q.dtype != torch.bfloat16 or k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError("Spark attention requires matching BF16 Q/K/V")
    if any(x.stride(-1) != 1 for x in (q, k, v)):
        raise ValueError("Q/K/V head channels must be contiguous")
    if q.device.type not in {"cpu", "cuda"}:
        raise ValueError("Spark attention supports CPU tensors or Triton GPU tensors")
    for cu in (cu_seqlens_q, cu_seqlens_k):
        if cu.device != q.device or cu.dtype != torch.int32 or cu.ndim != 1 or cu.numel() < 1:
            raise ValueError("cu_seqlens must be colocated one-dimensional nonempty int32 tensors")
    if cu_seqlens_q.numel() != cu_seqlens_k.numel():
        raise ValueError("Q and K cumulative lengths must describe the same document count")
    max_q = operator.index(max_seqlen_q)
    max_k = operator.index(max_seqlen_k)
    if max_q < 0 or max_k < 0 or (max_q == 0 and q.shape[0]) or (max_k == 0 and k.shape[0]):
        raise ValueError("maximum sequence lengths must be nonnegative and cover nonempty inputs")
    if causal and max_k < max_q:
        raise ValueError("bottom-right causal attention requires key length at least query length")
    left, right = _window(causal, window_size)
    if q.device.type == "cuda" and triton is None:
        raise ImportError("GPU spark_varlen_attn requires Triton")
    return max_q, max_k, left, right


def _tile_config(head_dim):
    if head_dim == 256:
        return 32, 32, 8
    return 64, 64, 4


def _forward_gpu(q, k, v, cu_q, cu_k, max_q, max_k, left, right, causal):
    total_q, heads, head_dim = q.shape
    kv_heads = k.shape[1]
    out = torch.empty_like(q, memory_format=torch.contiguous_format)
    lse = torch.empty((heads, total_q), device=q.device, dtype=torch.float32)
    if total_q == 0 or max_q == 0:
        return out, lse
    block_m, block_n, warps = _tile_config(head_dim)
    grid = (triton.cdiv(max_q, block_m), cu_q.numel() - 1, heads)
    _spark_fwd[grid](
        q, k, v, out, lse, cu_q, cu_k,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1), v.stride(0), v.stride(1),
        out.stride(0), out.stride(1), total_q, 1.0 / math.sqrt(head_dim),
        heads, kv_heads, head_dim, block_m, block_n, causal, left, right,
        num_warps=warps, num_stages=2, enable_fp_fusion=False,
    )
    return out, lse


def _backward_gpu(q, k, v, out, lse, grad_out, cu_q, cu_k, max_q, max_k, left, right, causal):
    total_q, heads, head_dim = q.shape
    kv_heads = k.shape[1]
    dq = torch.empty_like(q, memory_format=torch.contiguous_format)
    dk = torch.empty_like(k, memory_format=torch.contiguous_format)
    dv = torch.empty_like(v, memory_format=torch.contiguous_format)
    if total_q == 0 and k.shape[0] == 0:
        return dq, dk, dv
    if grad_out.shape != out.shape or grad_out.dtype != out.dtype or grad_out.device != out.device:
        raise ValueError("grad_out must match the attention output shape, dtype, and device")
    if grad_out.stride(-1) != 1:
        grad_out = grad_out.contiguous()
    delta = torch.empty_like(lse)
    block_m, block_n, warps = _tile_config(head_dim)
    if total_q and max_q:
        grid_q = (triton.cdiv(max_q, block_m), cu_q.numel() - 1, heads)
        _spark_delta[grid_q](
            out, grad_out, delta, cu_q,
            out.stride(0), out.stride(1), grad_out.stride(0), grad_out.stride(1), total_q,
            head_dim, block_m, num_warps=warps, num_stages=2, enable_fp_fusion=False,
        )
        _spark_bwd_dq[grid_q](
            q, k, v, grad_out, out, lse, delta, dq, cu_q, cu_k,
            q.stride(0), q.stride(1), k.stride(0), k.stride(1), v.stride(0), v.stride(1),
            grad_out.stride(0), grad_out.stride(1), out.stride(0), out.stride(1),
            dq.stride(0), dq.stride(1), total_q, 1.0 / math.sqrt(head_dim),
            heads, kv_heads, head_dim, block_m, block_n, causal, left, right,
            num_warps=warps, num_stages=2, enable_fp_fusion=False,
        )
    if k.shape[0] and max_k:
        grid_k = (triton.cdiv(max_k, block_n), cu_k.numel() - 1, kv_heads)
        _spark_bwd_dkdv[grid_k](
            q, k, v, grad_out, out, lse, delta, dk, dv, cu_q, cu_k,
            q.stride(0), q.stride(1), k.stride(0), k.stride(1), v.stride(0), v.stride(1),
            grad_out.stride(0), grad_out.stride(1), out.stride(0), out.stride(1),
            dk.stride(0), dk.stride(1), dv.stride(0), dv.stride(1),
            total_q, 1.0 / math.sqrt(head_dim), heads, kv_heads, head_dim,
            block_m, block_n, causal, left, right,
            num_warps=warps, num_stages=2, enable_fp_fusion=False,
        )
    return dq, dk, dv


def _torch_cpu(q, k, v, cu_q, cu_k, left, right, causal):
    heads = q.shape[1]
    kv_heads = k.shape[1]
    head_map = torch.arange(heads, device=q.device) * kv_heads // heads
    q_parts, lse_parts = [], []
    q_starts = cu_q.tolist()
    k_starts = cu_k.tolist()
    for q_lo, q_hi, k_lo, k_hi in zip(q_starts[:-1], q_starts[1:], k_starts[:-1], k_starts[1:]):
        q_len, k_len = q_hi - q_lo, k_hi - k_lo
        if q_len == 0:
            continue
        if q_len < 0 or k_len < 0 or (causal and k_len < q_len):
            raise ValueError("invalid document lengths for bottom-right causal attention")
        query = q[q_lo:q_hi].transpose(0, 1).unsqueeze(0)
        key = k[k_lo:k_hi].transpose(0, 1).unsqueeze(0)
        value = v[k_lo:k_hi].transpose(0, 1).unsqueeze(0)
        if heads % kv_heads:
            key = key[:, head_map]
            value = value[:, head_map]
        query_pos = torch.arange(q_len, device=q.device)[:, None]
        key_pos = torch.arange(k_len, device=q.device)[None, :]
        distance = query_pos + k_len - q_len - key_pos
        mask = torch.ones((q_len, k_len), device=q.device, dtype=torch.bool)
        if causal or right >= 0:
            mask &= distance >= -right
        if left >= 0:
            mask &= distance <= left
        simple_causal = causal and left < 0 and q_len == k_len
        result = torch.nn.functional.scaled_dot_product_attention(
            query, key, value, attn_mask=None if simple_causal else mask,
            is_causal=simple_causal, enable_gqa=key.shape[1] != heads,
        )
        q_parts.append(result[0].transpose(0, 1))
        score_query = query[0].float()
        score_key = key[0].float()
        if score_key.shape[0] != heads:
            score_key = score_key[head_map]
        scores = torch.matmul(score_query, score_key.transpose(-1, -2)) / math.sqrt(q.shape[2])
        row_lse = torch.logsumexp(scores.masked_fill(~mask, -float("inf")), dim=-1)
        lse_parts.append(row_lse)
    if q_parts:
        return torch.cat(q_parts), torch.cat(lse_parts, dim=1).detach()
    out = q * 0 + (k.sum() + v.sum()) * 0
    lse = torch.empty((heads, q.shape[0]), device=q.device, dtype=torch.float32)
    return out, lse


class _SparkVarlenAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, cu_q, cu_k, max_q, max_k, causal, window_size):
        left, right = window_size
        out, lse = _forward_gpu(q, k, v, cu_q, cu_k, max_q, max_k, left, right, causal)
        ctx.save_for_backward(q, k, v, out, lse, cu_q, cu_k)
        ctx.max_q = max_q
        ctx.max_k = max_k
        ctx.left = left
        ctx.right = right
        ctx.causal = causal
        ctx.mark_non_differentiable(lse)
        return out, lse

    @staticmethod
    def backward(ctx, grad_out, grad_lse):
        q, k, v, out, lse, cu_q, cu_k = ctx.saved_tensors
        if grad_out is None:
            grad_out = torch.zeros_like(out)
        dq, dk, dv = _backward_gpu(
            q, k, v, out, lse, grad_out, cu_q, cu_k,
            ctx.max_q, ctx.max_k, ctx.left, ctx.right, ctx.causal,
        )
        return dq, dk, dv, None, None, None, None, None, None


def spark_varlen_attn(
    q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, *,
    causal=True, window_size=(-1, -1),
):
    """Return packed BF16 attention output and FP32 log-sum-exp.

    The two returned tensors have shapes [total_q, query_heads, head_dim] and
    [query_heads, total_q]. Backpropagating through the output returns BF16
    Q/K/V gradients. LSE is intentionally non-differentiable.
    """
    max_q, max_k, left, right = _validate(
        q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, causal, window_size,
    )
    cu_q = cu_seqlens_q.contiguous()
    cu_k = cu_seqlens_k.contiguous()
    if q.device.type == "cpu":
        return _torch_cpu(q, k, v, cu_q, cu_k, left, right, causal)
    return _SparkVarlenAttention.apply(q, k, v, cu_q, cu_k, max_q, max_k, causal, (left, right))


def spark_varlen_attn_backward(
    q, k, v, out, softmax_lse, grad_out, cu_seqlens_q, cu_seqlens_k,
    max_seqlen_q, max_seqlen_k, *, causal=True, window_size=(-1, -1),
):
    """Explicit deterministic GPU backward matching ``spark_varlen_attn``."""
    max_q, max_k, left, right = _validate(
        q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, causal, window_size,
    )
    if q.device.type != "cuda":
        raise RuntimeError("explicit backward is GPU-only; use autograd with the CPU fallback")
    if out.shape != q.shape or out.dtype != q.dtype or softmax_lse.shape != (q.shape[1], q.shape[0]):
        raise ValueError("saved output or LSE does not match Q")
    if softmax_lse.dtype != torch.float32 or softmax_lse.device != q.device or out.device != q.device:
        raise ValueError("saved output and LSE must be colocated with Q and LSE must be FP32")
    return _backward_gpu(
        q, k, v, out, softmax_lse, grad_out, cu_seqlens_q.contiguous(), cu_seqlens_k.contiguous(),
        max_q, max_k, left, right, causal,
    )
