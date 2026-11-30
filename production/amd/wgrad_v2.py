"""Experimental gfx942 blockwise-FP8 weight-gradient GEMM candidates.

The numerical recipe is the production 1Dx1D recipe: every 128-wide K block
uses one FP32 row scale from each operand, an FP8 dot with FP32 output, and an
FP32 accumulator. Split-K changes only reduction order. A split workspace can
be reused to make the ordered final reduction part of the GEMM launch.
"""
import torch
import triton
import triton.language as tl

from .fp8_kernels import check_operands


class WgradWorkspace:
    """Reusable split partials and self-resetting per-tile arrival counters.

    A workspace belongs to one exact GEMM/tile configuration and must not be
    used by concurrent calls. The first construction zeroes the counters;
    subsequent calls need no counter-initialization kernel.
    """

    def __init__(self, m, n, k, *, splits, bm, bn, device):
        self.m, self.n, self.k = m, n, k
        self.splits, self.bm, self.bn = splits, bm, bn
        self.device = torch.device(device)
        self.tiles = triton.cdiv(m, bm) * triton.cdiv(n, bn)
        self.partials = (torch.empty((splits, m, n), device=device, dtype=torch.float32)
                         if splits > 1 else torch.empty(1, device=device, dtype=torch.float32))
        self.locks = torch.zeros(self.tiles, device=device, dtype=torch.int32)


@triton.jit
def _wgrad(A, B, AS, BS, PARTS, LOCKS, OUT,
           M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
           AS0: tl.constexpr, AS1: tl.constexpr,
           BS0: tl.constexpr, BS1: tl.constexpr,
           BM: tl.constexpr, BN: tl.constexpr, SPLITS: tl.constexpr,
           BLOCKS_PER_SPLIT: tl.constexpr, JOBS: tl.constexpr,
           PROGRAMS: tl.constexpr):
    for job in range(tl.program_id(0), JOBS, PROGRAMS):
        tile = job // SPLITS
        part = job - tile * SPLITS

        # Group eight M tiles together for weight-tile reuse in the LLC.
        nm, nn = tl.cdiv(M, BM), tl.cdiv(N, BN)
        group_id = tile // (8 * nn)
        first_m = group_id * 8
        group_m = tl.minimum(nm - first_m, 8)
        pm = first_m + (tile % (8 * nn)) % group_m
        pn = (tile % (8 * nn)) // group_m

        mi = pm.to(tl.int64) * BM + tl.arange(0, BM)
        ni = pn.to(tl.int64) * BN + tl.arange(0, BN)
        ki = tl.arange(0, 128)
        acc = tl.full((BM, BN), 0.0, tl.float32)
        start = part * BLOCKS_PER_SPLIT
        stop = tl.minimum((part + 1) * BLOCKS_PER_SPLIT, K // 128)
        for block in range(start, stop):
            kk = block * 128 + ki
            a = tl.load(A + mi[:, None] * K + kk[None, :],
                        mi[:, None] < M, other=0.0)
            b = tl.load(B + ni[None, :] * K + kk[:, None],
                        ni[None, :] < N, other=0.0)
            sa = tl.load(AS + mi * AS0 + block * AS1, mi < M, other=0.0)
            sb = tl.load(BS + ni * BS0 + block * BS1, ni < N, other=0.0)
            dot = tl.dot(a, b, out_dtype=tl.float32)
            scale = sa[:, None] * sb[None, :]
            acc += dot * scale

        offsets = mi[:, None] * N + ni[None, :]
        mask = (mi[:, None] < M) & (ni[None, :] < N)
        if SPLITS == 1:
            tl.store(OUT + offsets, acc, mask)
        else:
            tl.store(PARTS + part.to(tl.int64) * M * N + offsets, acc, mask)

            # Only the arrival counter is atomic. Its acq_rel ordering makes
            # every partial visible to the last CTA, which sums in split order.
            tl.debug_barrier()
            previous = tl.atomic_add(LOCKS + tile, 1, sem="acq_rel", scope="gpu")
            if previous == SPLITS - 1:
                acc = tl.full((BM, BN), 0.0, tl.float32)
                for split in tl.static_range(SPLITS):
                    acc += tl.load(PARTS + split * M * N + offsets, mask, other=0.0)
                tl.store(OUT + offsets, acc, mask)
                tl.atomic_xchg(LOCKS + tile, 0, sem="release", scope="gpu")


def _validate_launch(k, splits, bm, bn, num_warps, num_stages, waves_per_eu, programs):
    if type(splits) is not int or splits not in (1, 2, 4, 8, 16, 32):
        raise ValueError("wgrad_v2 split count must be 1, 2, 4, 8, 16 or 32")
    if splits > k // 128:
        raise ValueError("wgrad_v2 split count exceeds the number of K blocks")
    if bm not in (32, 64, 128) or bn not in (64, 128, 256):
        raise ValueError("unsupported wgrad_v2 tile")
    if num_warps not in (4, 8, 16) or num_stages not in (1, 2, 3, 4, 5):
        raise ValueError("unsupported wgrad_v2 launch geometry")
    if waves_per_eu not in (0, 1, 2, 3, 4):
        raise ValueError("unsupported wgrad_v2 waves_per_eu")
    if type(programs) is not int or programs < 0:
        raise ValueError("programs=0 selects a full grid; positive values select persistent CTAs")


def gemm(lhs, rhs, *, rhs_group_size=1, out_dtype=torch.float32, splits=4,
         bm=128, bn=128, num_warps=8, num_stages=2, waves_per_eu=0,
         programs=0, workspace=None):
    """Run a 1Dx1D FP32 wgrad candidate with production-format operands.

    ``programs=0`` launches one CTA per tile/split job. A positive value
    launches that many persistent CTAs. Passing a reusable ``WgradWorkspace``
    avoids both allocation and counter-zeroing in steady-state timing.
    """
    check_operands(lhs, rhs, rhs_group_size, out_dtype)
    if rhs_group_size != 1 or out_dtype != torch.float32:
        raise ValueError("wgrad_v2 supports only 1Dx1D FP32 weight gradients")
    _validate_launch(lhs[0].shape[1], splits, bm, bn, num_warps, num_stages,
                     waves_per_eu, programs)
    a, sa = lhs
    b, sb = rhs
    m, k = a.shape
    n = b.shape[0]
    if workspace is None:
        workspace = WgradWorkspace(m, n, k, splits=splits, bm=bm, bn=bn, device=a.device)
    expected = (m, n, k, splits, bm, bn, triton.cdiv(m, bm) * triton.cdiv(n, bn), a.device)
    actual = (workspace.m, workspace.n, workspace.k, workspace.splits,
              workspace.bm, workspace.bn, workspace.tiles, workspace.device)
    if actual != expected:
        raise ValueError("wgrad_v2 workspace does not match the GEMM configuration")

    output = torch.empty((m, n), device=a.device, dtype=torch.float32)
    tiles = workspace.tiles
    jobs = tiles * splits
    resident = jobs if programs == 0 else min(programs, jobs)
    _wgrad[(resident,)](
        a, b, sa, sb, workspace.partials, workspace.locks, output,
        m, n, k, *sa.stride(), *sb.stride(), bm, bn, splits,
        triton.cdiv(k // 128, splits), jobs, resident,
        num_warps=num_warps, num_stages=num_stages, waves_per_eu=waves_per_eu,
        matrix_instr_nonkdim=16)
    return output
