"""Register-pressure-tuned packed variable-length attention for Spark.

The public interface and deterministic backward match ``spark_attention``. The
256-wide kernels form QK^T and DO*V^T as two 128-channel dots and use smaller
tiles with fewer pipeline stages. Q/K/V use [tokens, heads, head_dim] storage;
LSE is FP32 with natural logarithms and [query_heads, total_query_tokens] layout.
"""
from __future__ import annotations

import math

import torch

from terminus.spark_attention import _torch_cpu, _validate

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None


_LOG2E = 1.4426950408889634
_LN2 = 0.6931471805599453

# (forward, dq, dkdv); each entry is (BLOCK_M, BLOCK_N, warps, stages).
_TILE_CONFIGS = {
    64: ((64, 64, 4, 2), (64, 64, 4, 2), (64, 64, 4, 2)),
    128: ((64, 64, 4, 2), (64, 64, 4, 2), (64, 64, 4, 2)),
    256: ((16, 64, 8, 1), (16, 64, 8, 1), (64, 16, 8, 1)),
}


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
            q_mask = offs_m < q_len
            kv_head = head * KV_HEADS // Q_HEADS
            k_base = K + k_begin * stride_kt + kv_head * stride_kh
            v_base = V + k_begin * stride_vt + kv_head * stride_vh
            m_i = tl.full((BLOCK_M,), float("-inf"), tl.float32)
            l_i = tl.zeros((BLOCK_M,), tl.float32)
            if HEAD_DIM == 256:
                offs_d0 = tl.arange(0, 128)
                offs_d1 = 128 + tl.arange(0, 128)
                q_offset = q_begin * stride_qt + head * stride_qh + offs_m[:, None] * stride_qt
                q0 = tl.load(Q + q_offset + offs_d0[None, :], q_mask[:, None], other=0.0)
                q1 = tl.load(Q + q_offset + offs_d1[None, :], q_mask[:, None], other=0.0)
                acc0 = tl.zeros((BLOCK_M, 128), tl.float32)
                acc1 = tl.zeros((BLOCK_M, 128), tl.float32)
            else:
                offs_d = tl.arange(0, HEAD_DIM)
                q_offset = q_begin * stride_qt + head * stride_qh + offs_m[:, None] * stride_qt + offs_d[None, :]
                q = tl.load(Q + q_offset, q_mask[:, None], other=0.0)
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
                key_mask = keys < k_len
                if HEAD_DIM == 256:
                    k0 = tl.load(
                        k_base + keys[:, None] * stride_kt + offs_d0[None, :],
                        key_mask[:, None], other=0.0,
                    )
                    k1 = tl.load(
                        k_base + keys[:, None] * stride_kt + offs_d1[None, :],
                        key_mask[:, None], other=0.0,
                    )
                    scores = tl.dot(q0, tl.trans(k0))
                    scores = tl.dot(q1, tl.trans(k1), scores)
                else:
                    k = tl.load(
                        k_base + keys[:, None] * stride_kt + offs_d[None, :],
                        key_mask[:, None], other=0.0,
                    )
                    scores = tl.dot(q, tl.trans(k))
                mask = q_mask[:, None] & key_mask[None, :]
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
                if HEAD_DIM == 256:
                    v0 = tl.load(
                        v_base + keys[:, None] * stride_vt + offs_d0[None, :],
                        key_mask[:, None], other=0.0,
                    )
                    v1 = tl.load(
                        v_base + keys[:, None] * stride_vt + offs_d1[None, :],
                        key_mask[:, None], other=0.0,
                    )
                    acc0 = acc0 * alpha[:, None] + tl.dot(p.to(Q.dtype.element_ty), v0)
                    acc1 = acc1 * alpha[:, None] + tl.dot(p.to(Q.dtype.element_ty), v1)
                else:
                    values = tl.load(
                        v_base + keys[:, None] * stride_vt + offs_d[None, :],
                        key_mask[:, None], other=0.0,
                    )
                    acc = acc * alpha[:, None] + tl.dot(p.to(Q.dtype.element_ty), values)
                m_i = m_new
            l_safe = tl.where(l_i > 0, l_i, 1.0)
            if HEAD_DIM == 256:
                o_offset = q_begin * stride_ot + head * stride_oh + offs_m[:, None] * stride_ot
                result0 = tl.where((l_i > 0)[:, None], acc0 / l_safe[:, None], 0.0)
                result1 = tl.where((l_i > 0)[:, None], acc1 / l_safe[:, None], 0.0)
                tl.store(O + o_offset + offs_d0[None, :], result0.to(O.dtype.element_ty), q_mask[:, None])
                tl.store(O + o_offset + offs_d1[None, :], result1.to(O.dtype.element_ty), q_mask[:, None])
            else:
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
            q_mask = offs_m < q_len
            row_lse = tl.load(LSE + head * total_q + q_begin + offs_m, q_mask, other=float("inf"))
            delta = tl.load(DELTA + head * total_q + q_begin + offs_m, q_mask, other=0.0)
            kv_head = head * KV_HEADS // Q_HEADS
            k_base = K + k_begin * stride_kt + kv_head * stride_kh
            v_base = V + k_begin * stride_vt + kv_head * stride_vh
            if HEAD_DIM == 256:
                offs_d0 = tl.arange(0, 128)
                offs_d1 = 128 + tl.arange(0, 128)
                q_offset = q_begin * stride_qt + head * stride_qh + offs_m[:, None] * stride_qt
                d_offset = q_begin * stride_dt + head * stride_dh + offs_m[:, None] * stride_dt
                q0 = tl.load(Q + q_offset + offs_d0[None, :], q_mask[:, None], other=0.0)
                q1 = tl.load(Q + q_offset + offs_d1[None, :], q_mask[:, None], other=0.0)
                grad0 = tl.load(DO + d_offset + offs_d0[None, :], q_mask[:, None], other=0.0)
                grad1 = tl.load(DO + d_offset + offs_d1[None, :], q_mask[:, None], other=0.0)
                dq0 = tl.zeros((BLOCK_M, 128), tl.float32)
                dq1 = tl.zeros((BLOCK_M, 128), tl.float32)
            else:
                offs_d = tl.arange(0, HEAD_DIM)
                q_offset = q_begin * stride_qt + head * stride_qh + offs_m[:, None] * stride_qt + offs_d[None, :]
                d_offset = q_begin * stride_dt + head * stride_dh + offs_m[:, None] * stride_dt + offs_d[None, :]
                q = tl.load(Q + q_offset, q_mask[:, None], other=0.0)
                grad = tl.load(DO + d_offset, q_mask[:, None], other=0.0)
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
                if HEAD_DIM == 256:
                    k0 = tl.load(
                        k_base + keys[:, None] * stride_kt + offs_d0[None, :],
                        key_mask[:, None], other=0.0,
                    )
                    k1 = tl.load(
                        k_base + keys[:, None] * stride_kt + offs_d1[None, :],
                        key_mask[:, None], other=0.0,
                    )
                    v0 = tl.load(
                        v_base + keys[:, None] * stride_vt + offs_d0[None, :],
                        key_mask[:, None], other=0.0,
                    )
                    v1 = tl.load(
                        v_base + keys[:, None] * stride_vt + offs_d1[None, :],
                        key_mask[:, None], other=0.0,
                    )
                    scores = tl.dot(q0, tl.trans(k0))
                    scores = tl.dot(q1, tl.trans(k1), scores)
                else:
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
                if HEAD_DIM == 256:
                    dp = tl.dot(grad0, tl.trans(v0))
                    dp = tl.dot(grad1, tl.trans(v1), dp)
                else:
                    dp = tl.dot(grad, tl.trans(values))
                ds = p * (dp - delta[:, None]) * sm_scale
                if HEAD_DIM == 256:
                    dq0 += tl.dot(ds.to(Q.dtype.element_ty), k0)
                    dq1 += tl.dot(ds.to(Q.dtype.element_ty), k1)
                else:
                    dq += tl.dot(ds.to(Q.dtype.element_ty), k)
            if HEAD_DIM == 256:
                gq_offset = q_begin * stride_gqt + head * stride_gqh + offs_m[:, None] * stride_gqt
                tl.store(DQ + gq_offset + offs_d0[None, :], dq0.to(DQ.dtype.element_ty), q_mask[:, None])
                tl.store(DQ + gq_offset + offs_d1[None, :], dq1.to(DQ.dtype.element_ty), q_mask[:, None])
            else:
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
            key_mask = offs_n < k_len
            if HEAD_DIM == 256:
                offs_d0 = tl.arange(0, 128)
                offs_d1 = 128 + tl.arange(0, 128)
                k_offset = k_begin * stride_kt + kv_head * stride_kh + offs_n[:, None] * stride_kt
                v_offset = k_begin * stride_vt + kv_head * stride_vh + offs_n[:, None] * stride_vt
                k0 = tl.load(K + k_offset + offs_d0[None, :], key_mask[:, None], other=0.0)
                k1 = tl.load(K + k_offset + offs_d1[None, :], key_mask[:, None], other=0.0)
                v0 = tl.load(V + v_offset + offs_d0[None, :], key_mask[:, None], other=0.0)
                v1 = tl.load(V + v_offset + offs_d1[None, :], key_mask[:, None], other=0.0)
                dk0 = tl.zeros((BLOCK_N, 128), tl.float32)
                dk1 = tl.zeros((BLOCK_N, 128), tl.float32)
                dv0 = tl.zeros((BLOCK_N, 128), tl.float32)
                dv1 = tl.zeros((BLOCK_N, 128), tl.float32)
            else:
                offs_d = tl.arange(0, HEAD_DIM)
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
                    row_lse = tl.load(LSE + head * total_q + q_begin + queries, query_mask, other=float("inf"))
                    delta = tl.load(DELTA + head * total_q + q_begin + queries, query_mask, other=0.0)
                    if HEAD_DIM == 256:
                        q_offset = q_begin * stride_qt + head * stride_qh + queries[:, None] * stride_qt
                        d_offset = q_begin * stride_dt + head * stride_dh + queries[:, None] * stride_dt
                        q0 = tl.load(Q + q_offset + offs_d0[None, :], query_mask[:, None], other=0.0)
                        q1 = tl.load(Q + q_offset + offs_d1[None, :], query_mask[:, None], other=0.0)
                        grad0 = tl.load(DO + d_offset + offs_d0[None, :], query_mask[:, None], other=0.0)
                        grad1 = tl.load(DO + d_offset + offs_d1[None, :], query_mask[:, None], other=0.0)
                        scores = tl.dot(k0, tl.trans(q0))
                        scores = tl.dot(k1, tl.trans(q1), scores)
                    else:
                        q_offset = q_begin * stride_qt + head * stride_qh + queries[:, None] * stride_qt + offs_d[None, :]
                        d_offset = q_begin * stride_dt + head * stride_dh + queries[:, None] * stride_dt + offs_d[None, :]
                        q = tl.load(Q + q_offset, query_mask[:, None], other=0.0)
                        grad = tl.load(DO + d_offset, query_mask[:, None], other=0.0)
                        scores = tl.dot(k, tl.trans(q))
                    mask = key_mask[:, None] & query_mask[None, :]
                    distance = queries[None, :] + position_offset - offs_n[:, None]
                    if CAUSAL or WINDOW_RIGHT >= 0:
                        mask = mask & (distance >= -WINDOW_RIGHT)
                    if WINDOW_LEFT >= 0:
                        mask = mask & (distance <= WINDOW_LEFT)
                    p = tl.exp2(scores * qk_scale - row_lse[None, :] * _LOG2E)
                    p = tl.where(mask, p, 0.0)
                    if HEAD_DIM == 256:
                        dv0 += tl.dot(p.to(V.dtype.element_ty), grad0)
                        dv1 += tl.dot(p.to(V.dtype.element_ty), grad1)
                        dp = tl.dot(v0, tl.trans(grad0))
                        dp = tl.dot(v1, tl.trans(grad1), dp)
                    else:
                        dv += tl.dot(p.to(V.dtype.element_ty), grad)
                        dp = tl.dot(values, tl.trans(grad))
                    ds = p * (dp - delta[None, :]) * sm_scale
                    if HEAD_DIM == 256:
                        dk0 += tl.dot(ds.to(K.dtype.element_ty), q0)
                        dk1 += tl.dot(ds.to(K.dtype.element_ty), q1)
                    else:
                        dk += tl.dot(ds.to(K.dtype.element_ty), q)
            if HEAD_DIM == 256:
                dk_offset = k_begin * stride_gkt + kv_head * stride_gkh + offs_n[:, None] * stride_gkt
                dv_offset = k_begin * stride_gvt + kv_head * stride_gvh + offs_n[:, None] * stride_gvt
                tl.store(DK + dk_offset + offs_d0[None, :], dk0.to(DK.dtype.element_ty), key_mask[:, None])
                tl.store(DK + dk_offset + offs_d1[None, :], dk1.to(DK.dtype.element_ty), key_mask[:, None])
                tl.store(DV + dv_offset + offs_d0[None, :], dv0.to(DV.dtype.element_ty), key_mask[:, None])
                tl.store(DV + dv_offset + offs_d1[None, :], dv1.to(DV.dtype.element_ty), key_mask[:, None])
            else:
                dk_offset = k_begin * stride_gkt + kv_head * stride_gkh + offs_n[:, None] * stride_gkt + offs_d[None, :]
                dv_offset = k_begin * stride_gvt + kv_head * stride_gvh + offs_n[:, None] * stride_gvt + offs_d[None, :]
                tl.store(DK + dk_offset, dk.to(DK.dtype.element_ty), key_mask[:, None])
                tl.store(DV + dv_offset, dv.to(DV.dtype.element_ty), key_mask[:, None])


def _forward_gpu(q, k, v, cu_q, cu_k, max_q, max_k, left, right, causal):
    total_q, heads, head_dim = q.shape
    kv_heads = k.shape[1]
    out = torch.empty_like(q, memory_format=torch.contiguous_format)
    lse = torch.empty((heads, total_q), device=q.device, dtype=torch.float32)
    if total_q == 0 or max_q == 0:
        return out, lse
    block_m, block_n, warps, stages = _TILE_CONFIGS[head_dim][0]
    grid = (triton.cdiv(max_q, block_m), cu_q.numel() - 1, heads)
    _spark_fwd[grid](
        q, k, v, out, lse, cu_q, cu_k,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1), v.stride(0), v.stride(1),
        out.stride(0), out.stride(1), total_q, 1.0 / math.sqrt(head_dim),
        heads, kv_heads, head_dim, block_m, block_n, causal, left, right,
        num_warps=warps, num_stages=stages, enable_fp_fusion=False,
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
    _, dq_config, dkdv_config = _TILE_CONFIGS[head_dim]
    if total_q and max_q:
        block_m, block_n, warps, stages = dq_config
        grid_q = (triton.cdiv(max_q, block_m), cu_q.numel() - 1, heads)
        _spark_delta[grid_q](
            out, grad_out, delta, cu_q,
            out.stride(0), out.stride(1), grad_out.stride(0), grad_out.stride(1), total_q,
            head_dim, block_m, num_warps=warps, num_stages=stages, enable_fp_fusion=False,
        )
        _spark_bwd_dq[grid_q](
            q, k, v, grad_out, out, lse, delta, dq, cu_q, cu_k,
            q.stride(0), q.stride(1), k.stride(0), k.stride(1), v.stride(0), v.stride(1),
            grad_out.stride(0), grad_out.stride(1), out.stride(0), out.stride(1),
            dq.stride(0), dq.stride(1), total_q, 1.0 / math.sqrt(head_dim),
            heads, kv_heads, head_dim, block_m, block_n, causal, left, right,
            num_warps=warps, num_stages=stages, enable_fp_fusion=False,
        )
    if k.shape[0] and max_k:
        block_m, block_n, warps, stages = dkdv_config
        grid_k = (triton.cdiv(max_k, block_n), cu_k.numel() - 1, kv_heads)
        _spark_bwd_dkdv[grid_k](
            q, k, v, grad_out, out, lse, delta, dk, dv, cu_q, cu_k,
            q.stride(0), q.stride(1), k.stride(0), k.stride(1), v.stride(0), v.stride(1),
            grad_out.stride(0), grad_out.stride(1), out.stride(0), out.stride(1),
            dk.stride(0), dk.stride(1), dv.stride(0), dv.stride(1),
            total_q, 1.0 / math.sqrt(head_dim), heads, kv_heads, head_dim,
            block_m, block_n, causal, left, right,
            num_warps=warps, num_stages=stages, enable_fp_fusion=False,
        )
    return dq, dk, dv


class _SparkVarlenAttentionV2(torch.autograd.Function):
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
    """Return packed BF16 attention output and FP32 log-sum-exp."""
    max_q, max_k, left, right = _validate(
        q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, causal, window_size,
    )
    cu_q = cu_seqlens_q.contiguous()
    cu_k = cu_seqlens_k.contiguous()
    if q.device.type == "cpu":
        return _torch_cpu(q, k, v, cu_q, cu_k, left, right, causal)
    return _SparkVarlenAttentionV2.apply(q, k, v, cu_q, cu_k, max_q, max_k, causal, (left, right))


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
