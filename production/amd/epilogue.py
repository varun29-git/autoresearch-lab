"""Contract for a GEMM epilogue that must reproduce today's BF16 rounding.

Gate and up are still produced as BF16 and then consumed by the packed SwiGLU
producer. A fused epilogue is allowed only when its BF16 result equals this
rounding. The launch does not replace the producer with an unchecked kernel.
"""
from __future__ import annotations

import torch


def rounded_swiglu(packed):
    if packed.dtype != torch.bfloat16 or packed.shape[-1] % 2:
        raise ValueError("packed SwiGLU input must be BF16 with an even last dimension")
    gate, up = packed.float().chunk(2, dim=-1)
    return (torch.nn.functional.silu(gate) * up).to(torch.bfloat16)


def same_rounded_swiglu(candidate, packed):
    expected = rounded_swiglu(packed)
    if candidate.shape != expected.shape or candidate.dtype != expected.dtype:
        raise ValueError("epilogue result must match the rounded SwiGLU shape and dtype")
    return torch.equal(candidate, expected)
