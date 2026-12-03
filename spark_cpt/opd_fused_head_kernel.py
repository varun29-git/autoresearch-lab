"""ROCm/CUDA fused full-support reverse-KL value and analytic logit gradient."""
import torch
import triton
import triton.language as tl


@triton.jit
def _reverse_kl(S, T, VALUES, V: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    present = cols < V
    s = tl.load(S + row * V + cols, present, other=float('-inf'))
    t = tl.load(T + row * V + cols, present, other=float('-inf'))
    smax, tmax = tl.max(s, 0), tl.max(t, 0)
    ls = s - smax - tl.log(tl.sum(tl.exp(s - smax), 0))
    lt = t - tmax - tl.log(tl.sum(tl.exp(t - tmax), 0))
    p = tl.exp(ls)
    delta = tl.where(present, ls - lt, 0.)
    value = tl.sum(p * delta, 0)
    tl.store(VALUES + row, value)
    tl.store(S + row * V + cols, p * (delta - value), present)


def reverse_kl_inplace(student, teacher):
    if student.dtype != torch.float32 or teacher.dtype != torch.float32:
        raise ValueError('KL reduction requires FP32 logits')
    if student.shape != teacher.shape or not student.is_contiguous() or not teacher.is_contiguous():
        raise ValueError('aligned contiguous logit matrices required')
    rows, vocab = student.shape
    values = torch.empty(rows, device=student.device, dtype=torch.float32)
    _reverse_kl[(rows,)](student, teacher, values, V=vocab,
        BLOCK=triton.next_power_of_2(vocab), num_warps=16 if vocab > 16384 else 4)
    return values
