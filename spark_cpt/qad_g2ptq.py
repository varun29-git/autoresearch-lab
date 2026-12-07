"""G2PTQ compensation on Spark's exact native Q2_K grid.

Adapted from G2PTQ/G2PTQ at 4cae20597cb4bc66c8699adb67b7ff001514c932
(MIT; see _vendor/G2PTQ-LICENSE). The asymmetric-calibration interpretation
follows Qronos (arXiv:2505.11695). This module is pure PyTorch and has no
ambient G2PTQ, Triton, compressed-tensors, or CUDA-only dependency.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from spark_cpt.qad_int2 import GROUP, MAX_RANGE, MIN_RANGE, initial_ranges, reconstruction

UPSTREAM = dict(
    repository="G2PTQ/G2PTQ",
    revision="4cae20597cb4bc66c8699adb67b7ff001514c932",
    license="MIT",
    paper="https://arxiv.org/abs/2609.31009",
    qronos="https://arxiv.org/abs/2505.11695",
)


def upstream_identity():
    return dict(UPSTREAM)


@dataclass
class NativeResult:
    weight: torch.Tensor
    ranges: torch.Tensor
    metrics: dict


def _validate(weight, hessian, gradient, channel_groups, alpha, damping):
    if weight.ndim != 2 or not weight.numel() or weight.shape[1] % GROUP:
        raise ValueError("weight must be a nonempty matrix with complete Q2_K input groups")
    if not weight.is_floating_point() or not torch.isfinite(weight).all():
        raise ValueError("finite floating-point source weights required")
    rows, columns = weight.shape
    if type(channel_groups) is not int or not 1 <= channel_groups <= rows or rows % channel_groups:
        raise ValueError("channel_groups must divide the output rows")
    expected = (channel_groups, columns, columns)
    if tuple(hessian.shape) != expected or hessian.device != weight.device:
        raise ValueError(f"hessian must have shape {expected} on the weight device")
    if not torch.isfinite(hessian).all():
        raise ValueError("nonfinite Hessian")
    if gradient is not None and (gradient.shape != weight.shape or not torch.isfinite(gradient).all()):
        raise ValueError("gradient must be finite and match weight")
    if not math.isfinite(alpha) or not 0 <= alpha <= 100 or not math.isfinite(damping) or not 0 < damping < 1:
        raise ValueError("invalid trust-region strength or Hessian damping")


def native_ranges(weight, hessian_diagonal=None, candidates=31):
    """Fit the deployed FP16 grid, optionally minimizing Hessian-diagonal error."""
    if weight.ndim != 2 or weight.shape[1] % GROUP or candidates < 1:
        raise ValueError("invalid native range fitting shape or candidate count")
    groups = weight.reshape(-1, GROUP).float()
    maximum = groups.abs().amax(-1, keepdim=True).clamp(MIN_RANGE, MAX_RANGE)
    if hessian_diagonal is None:
        return initial_ranges(groups).reshape(weight.shape[0], -1)
    diagonal = hessian_diagonal.float().reshape(-1, GROUP)
    if diagonal.shape != groups.shape or not torch.isfinite(diagonal).all() or (diagonal < 0).any():
        raise ValueError("invalid Hessian diagonal for native range fitting")
    best = maximum.clone()
    error = None
    for fraction in torch.linspace(.5, 1.25, candidates, device=weight.device):
        alpha = (maximum * fraction).clamp(MIN_RANGE, MAX_RANGE)
        residual = reconstruction(groups, alpha)[0] - groups
        score = (residual.square() * diagonal).sum(-1, keepdim=True) / diagonal.sum(-1, keepdim=True).clamp_min(1e-30)
        if error is None:
            best, error = alpha, score
        else:
            improve = score < error
            best, error = torch.where(improve, alpha, best), torch.minimum(error, score)
    return best.reshape(weight.shape[0], -1)


def _native_values(values, alpha):
    effective = alpha.clamp_min(MIN_RANGE)
    codes = (values / effective * 2 + 1.5).round().clamp(0, 3)
    d = (effective * .5).half().float()
    minimum = (effective * .75).half().float()
    return codes.float() * d - minimum


def cholesky_inverse(hessian, damping=.01):
    """Return H^-1 and its upper Cholesky factor with adaptive diagonal damping."""
    if hessian.ndim != 2 or hessian.shape[0] != hessian.shape[1]:
        raise ValueError("square Hessian required")
    hessian = hessian.float()
    hessian = (hessian + hessian.T) * .5
    diagonal = torch.diagonal(hessian)
    dead = diagonal <= 0
    work = hessian.clone()
    work[dead, :] = 0
    work[:, dead] = 0
    work[dead, dead] = 1
    mean = torch.diagonal(work).mean().clamp_min(torch.finfo(torch.float32).tiny)
    eye = torch.eye(work.shape[0], device=work.device, dtype=work.dtype)
    percent = damping
    for _ in range(100):
        try:
            chol = torch.linalg.cholesky(work + eye * (percent * mean))
            inverse = torch.cholesky_inverse(chol)
            factor = torch.linalg.cholesky(inverse, upper=True)
            if not torch.isfinite(factor).all():
                raise torch.linalg.LinAlgError("nonfinite inverse Cholesky")
            return inverse, factor, dead, percent
        except torch.linalg.LinAlgError:
            percent += .0015
            if percent >= 1:
                break
    raise ValueError("Hessian is not positive definite after adaptive damping")


def trust_region(weight, quantized, gradient, inverse, alpha):
    """G2PTQ theorem 3, including the zero-gradient GPTQ limit."""
    if alpha == 0 or gradient is None or not gradient.abs().any():
        return torch.zeros(weight.shape[0], device=weight.device, dtype=torch.float32)
    ghinv = gradient @ inverse
    diagonal = torch.diagonal(inverse).unsqueeze(0).clamp_min(torch.finfo(torch.float32).tiny)
    error = quantized - weight
    loss = ((error * ghinv + error.square() / 2) / diagonal).abs()
    c = (gradient * ghinv).sum(-1, keepdim=True) - ghinv.square() / diagonal
    c = c.clamp_min(2 * alpha * loss).clamp_min(torch.finfo(torch.float32).tiny)
    beta = 1 - torch.sqrt(torch.clamp(1 - 2 * alpha * loss / c, min=0))
    return beta.mean(-1).clamp(0, 1).float()


def _static_ranges(weight, hessian, channel_groups):
    rows, columns = weight.shape
    ranges = torch.empty(rows, columns // GROUP, device=weight.device, dtype=torch.float32)
    for group in range(channel_groups):
        lo, hi = rows * group // channel_groups, rows * (group + 1) // channel_groups
        diagonal = torch.diagonal(hessian[group], dim1=0, dim2=1).expand(hi - lo, columns)
        ranges[lo:hi] = native_ranges(weight[lo:hi], diagonal)
    return ranges


def _quantize_group(weight, hessian, gradient, alpha, damping, act_order, block_size):
    """Compensate rows sharing one Fisher Hessian, retaining original Q2_K groups."""
    rows, columns = weight.shape
    ranges = _static_ranges(weight, hessian.unsqueeze(0), 1)
    inverse, _, dead, used_damping = cholesky_inverse(hessian, damping)
    weight = weight.clone()
    weight[:, dead] = 0
    if act_order:
        permutation = torch.argsort(torch.diagonal(hessian), descending=True)
        inverse_permutation = torch.argsort(permutation)
        weight = weight[:, permutation]
        inverse = inverse[permutation][:, permutation]
        gradient = None if gradient is None else gradient[:, permutation]
    else:
        permutation = torch.arange(columns, device=weight.device)
        inverse_permutation = permutation
    factor = torch.linalg.cholesky(inverse, upper=True)

    initial_quantized = torch.empty_like(weight)
    for column in range(columns):
        original_group = int(permutation[column]) // GROUP
        initial_quantized[:, column] = _native_values(weight[:, column], ranges[:, original_group])
    beta = trust_region(weight, initial_quantized, gradient, inverse, alpha)
    z = torch.zeros_like(weight) if gradient is None else (gradient @ factor.T) * beta[:, None]
    ghinv = torch.zeros_like(weight) if gradient is None else z @ factor

    quantized = torch.empty_like(weight)
    for start in range(0, columns, block_size):
        end = min(start + block_size, columns)
        width = end - start
        diagonal = torch.arange(width - 1, -1, -1, device=weight.device)
        local_weight = weight[:, start:end].clone()
        local_inverse = factor[start:end, start:end]
        local_z = z[:, start:end]
        local_ghinv = ghinv[:, start:end].clone()
        errors = torch.empty_like(local_weight)
        for offset in range(width):
            column = start + offset
            values = local_weight[:, offset]
            original_group = int(permutation[column]) // GROUP
            q = _native_values(values, ranges[:, original_group])
            error = (values - q - local_ghinv[:, offset]) / local_inverse[offset, offset]
            local_weight[:, offset] = q
            quantized[:, column] = q
            errors[:, offset] = error
            if offset + 1 < width:
                row = local_inverse[offset, offset + 1:].unsqueeze(0)
                local_weight[:, offset + 1:].sub_(local_ghinv[:, offset + 1:]).addmm_(error[:, None], row, alpha=-1)
                local_ghinv[:, offset + 1:].addmm_(local_z[:, offset, None], row, alpha=-1)
        if end < columns:
            trailing_inverse = factor[start:end, end:]
            gradient_update = width * ghinv[:, end:]
            gradient_update.addmm_(-(local_z * diagonal[:width]), trailing_inverse)
            weight[:, end:].sub_(gradient_update).addmm_(-errors, trailing_inverse)
            ghinv[:, end:].addmm_(-z[:, start:end], trailing_inverse)
    quantized = quantized[:, inverse_permutation]
    return quantized, ranges, dict(mean_trust_region=float(beta.mean()), damping=used_damping,
                                   dead_columns=int(dead.sum()))


@torch.no_grad()
def quantize_native(weight, hessian, gradient=None, *, channel_groups=4, alpha=1.,
                    damping=.01, act_order=True, block_size=128):
    """Quantize a matrix to exact Q2_K values using grouped G2PTQ compensation.

    ``hessian`` contains one input covariance/Fisher estimate per output-channel
    group. The returned shadow is the quantized matrix itself, so subsequent
    ``reconstruction(shadow, ranges)`` is an exact no-op up to grid rounding.
    """
    _validate(weight, hessian, gradient, channel_groups, alpha, damping)
    if type(block_size) is not int or not 1 <= block_size <= GROUP:
        raise ValueError("block_size must be between 1 and 256")
    source = weight.float()
    rows, columns = source.shape
    quantized = torch.empty_like(source)
    ranges = torch.empty(rows, columns // GROUP, device=source.device, dtype=torch.float32)
    metrics = dict(mean_trust_region=0., dead_columns=0, maximum_damping=0.)
    for group in range(channel_groups):
        lo, hi = rows * group // channel_groups, rows * (group + 1) // channel_groups
        q, r, report = _quantize_group(
            source[lo:hi], hessian[group].float(),
            None if gradient is None else gradient[lo:hi].float(),
            alpha, damping, act_order, block_size)
        quantized[lo:hi], ranges[lo:hi] = q, r
        metrics['mean_trust_region'] += report['mean_trust_region'] / channel_groups
        metrics['dead_columns'] += report['dead_columns']
        metrics['maximum_damping'] = max(metrics['maximum_damping'], report['damping'])
    if not torch.isfinite(quantized).all() or not torch.isfinite(ranges).all():
        raise ValueError("nonfinite compensated weights or native ranges")
    deployed = reconstruction(quantized, ranges.reshape(-1, 1))[0]
    if not torch.allclose(deployed, quantized, rtol=0, atol=0):
        raise ValueError("G2PTQ result is not exactly representable on the native Q2_K grid")
    residual = quantized - source
    metrics.update(weight_mse=float(residual.square().mean()),
                   weight_relative_error=float(residual.square().sum() / source.square().sum().clamp_min(1e-30)))
    return NativeResult(quantized, ranges.reshape(-1, 1), metrics)


class StageStatistics:
    """Streaming exact weight gradients and output-channel-group Fisher Hessians."""
    def __init__(self, modules, channel_groups=4):
        self.modules = list(modules)
        if not self.modules:
            raise ValueError("stage requires projection modules")
        self.channel_groups = channel_groups
        self.inputs, self.outputs = {}, {}
        self.hessians = {m: torch.zeros(channel_groups, m.weight.shape[1], m.weight.shape[1],
                                          device=m.weight.device, dtype=torch.float32) for m in self.modules}
        self.gradients = {m: torch.zeros_like(m.weight, dtype=torch.float32) for m in self.modules}
        self.tokens = 0
        self.handles = [m.register_forward_hook(self._capture) for m in self.modules]

    def _capture(self, module, inputs, output):
        self.inputs[module] = inputs[0].detach()
        self.outputs[module] = output

    def _fisher(self, loss, normalization_tokens):
        modules = [m for m in self.modules if m in self.outputs]
        if not modules:
            raise ValueError("stage forward did not execute every projection")
        gradients = torch.autograd.grad(loss, [self.outputs[m] for m in modules], retain_graph=True,
                                        allow_unused=False)
        batch_tokens = 0
        for module, output_gradient in zip(modules, gradients):
            values = self.inputs[module].reshape(-1, self.inputs[module].shape[-1]).float()
            saliency = output_gradient.reshape(-1, output_gradient.shape[-1]).float()
            saliency = saliency.square().reshape(len(saliency), self.channel_groups, -1).mean(-1)
            weighted = values[:, None, :] * saliency[:, :, None]
            self.hessians[module].add_(torch.einsum("ni,ngj->gij", values, weighted))
            batch_tokens = len(values)
        self.batch_tokens = batch_tokens if normalization_tokens is None else normalization_tokens
        if type(self.batch_tokens) is not int or self.batch_tokens <= 0:
            raise ValueError("calibration normalization requires positive target tokens")
        self.tokens += self.batch_tokens

    def _gradient(self):
        for module in self.modules:
            if module.weight.grad is None:
                raise ValueError("stage projection did not receive an exact weight gradient")
            self.gradients[module].add_(module.weight.grad.float() * self.batch_tokens)

    def backward(self, fisher_loss, exact_loss, normalization_tokens=None):
        self._fisher(fisher_loss, normalization_tokens)
        for module in self.modules:
            module.weight.grad = None
        exact_loss.backward()
        self._gradient()

    def finish(self):
        if self.tokens <= 0:
            raise ValueError("empty calibration statistics")
        for module in self.modules:
            self.hessians[module].div_(self.tokens)
            self.gradients[module].div_(self.tokens)
            if not torch.isfinite(self.hessians[module]).all() or not torch.isfinite(self.gradients[module]).all():
                raise ValueError("nonfinite accumulated G2PTQ statistics")
        return self.hessians, self.gradients

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.inputs.clear()
        self.outputs.clear()
