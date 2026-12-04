"""Four-level Spark QAD using Meta ParetoQ and native GGML Q2_K storage.

The unmodified BSD-licensed upstream SEQ computes weight/range gradients.
This adapter rounds its reconstruction to the *deployed* FP16 scale/min grid.
Each 256-weight Q2_K block uses all four codes; subscales/mins are exactly one.
No inference kernel or second post-training quantizer is required.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from spark_cpt._vendor.paretoq.utils_quant import StretchedElasticQuant
from spark_cpt.qat import _fast_spark_installed, ternary_modules
from terminus.model import BitLinear

GROUP = 256
FORMAT = 'spark_paretoq_int2_q2k_v1'
UPSTREAM_SHA256 = '70b7d7e6f91983df30b1c4a7a9ae70d35e208194792f1c6c430ef373466928f6'
MIN_RANGE, MAX_RANGE = 1e-5, 65504.


def upstream_identity():
    path = Path(__file__).parent / '_vendor/paretoq/utils_quant.py'
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != UPSTREAM_SHA256:
        raise ValueError('vendored ParetoQ source changed')
    return dict(repository='facebookresearch/ParetoQ',
                revision='4cdfa0f1ae6936565d4043639530baaac7dc316a', sha256=digest)


class _NativeForward(torch.autograd.Function):
    """Use the native reconstruction exactly; preserve upstream SEQ gradients."""
    @staticmethod
    def forward(ctx, upstream, native):
        return native

    @staticmethod
    def backward(ctx, grad):
        return grad, None


def reconstruction(weight, alpha):
    if weight.ndim != 2 or weight.shape[-1] % GROUP:
        raise ValueError('Q2_K requires complete 256-value input blocks')
    groups = weight.reshape(-1, GROUP)
    if alpha.shape != (len(groups), 1):
        raise ValueError('one learned range required per 256-value block')
    upstream = StretchedElasticQuant.apply(groups, alpha, 2, False)
    with torch.no_grad():
        effective = alpha.clamp_min(MIN_RANGE)
        codes = (upstream / effective * 2 + 1.5).round().clamp(0, 3).to(torch.uint8)
        d = (effective * .5).half().float()
        minimum = (effective * .75).half().float()
        native = codes.float() * d - minimum
    return _NativeForward.apply(upstream, native).reshape_as(weight), codes, d, minimum


class Int2Linear(BitLinear):
    def forward(self, values, activation_rows=None):
        if activation_rows is not None:
            raise ValueError('INT2 QAD does not accept the FP8 activation bypass')
        weight, _, _, _ = reconstruction(self.weight, self.qad_range)
        return F.linear(values, weight.to(values.dtype))


@torch.no_grad()
def initial_ranges(weight):
    """Choose clipping by block weight MSE on the exact deployed FP16 grid.

    This is initialization only; subsequent gradients remain upstream SEQ.
    The absolute-max candidate is included, so initialization cannot increase
    block reconstruction MSE relative to that baseline.
    """
    groups = weight.reshape(-1, GROUP)
    maximum = groups.abs().amax(-1, keepdim=True).clamp(MIN_RANGE, MAX_RANGE)
    best = maximum.clone()
    error = (reconstruction(groups, best)[0]-groups).square().mean(-1, keepdim=True)
    for fraction in (.5, .65, .8, 1.25):
        candidate = (maximum*fraction).clamp(MIN_RANGE, MAX_RANGE)
        score = (reconstruction(groups, candidate)[0]-groups).square().mean(-1, keepdim=True)
        improve = score < error
        best = torch.where(improve, candidate, best)
        error = torch.minimum(error, score)
    return best


def apply_int2(model):
    if _fast_spark_installed():
        raise ValueError('fused dense FP8 forwards bypass INT2 QAD')
    selected = ternary_modules(model)
    if not selected:
        raise ValueError('no Spark decoder projections found')
    # Validate all modules before mutating any of them.
    for name, module in selected:
        if hasattr(module, 'qad_range'):
            raise ValueError('INT2 adapter is already installed: '+name)
        if (module.linear_backend != 'torch' or module.quantize_activations
                or module.weight.dtype != torch.float32 or module.weight.shape[1] % GROUP):
            raise ValueError(f'{name}: requires FP32 shadows, BF16 linears and input width divisible by 256')
        if not torch.isfinite(module.weight).all():
            raise ValueError(f'{name}: nonfinite source weight')
    for name, module in selected:
        module.register_parameter('qad_range', torch.nn.Parameter(initial_ranges(module.weight)))
        module.__class__ = Int2Linear
    return dict(format=FORMAT, bits=2, levels=4, group_size=GROUP,
                native_tensor_type='Q2_K', effective_decoder_bits=2.625,
                scale_dtype='float16', range_gradient='upstream ParetoQ SEQ',
                range_initialization='minimum native-grid block MSE over absmax fractions .5/.65/.8/1/1.25',
                protected=['tied_embedding_head', 'normalization', 'attention_gates'],
                projections=[name for name, _ in selected], upstream=upstream_identity())


@torch.no_grad()
def project_ranges(model):
    ranges = [module.qad_range for module in model.modules() if isinstance(module, Int2Linear)]
    if ranges and not torch.isfinite(torch.cat([r.reshape(-1) for r in ranges])).all():
        raise RuntimeError('nonfinite learned quantization range')
    for alpha in ranges:
        alpha.clamp_(MIN_RANGE, MAX_RANGE)


def optimizer(model, lr=5e-6, range_lr_multiplier=1.):
    if not np.isfinite(lr) or lr <= 0 or not np.isfinite(range_lr_multiplier) or range_lr_multiplier <= 0:
        raise ValueError('positive finite learning rates required')
    scales, weights = [], []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            (scales if name.endswith('.qad_range') else weights).append(parameter)
    if not scales or not weights:
        raise ValueError('INT2 weights and ranges required')
    return torch.optim.AdamW([
        dict(params=weights, lr=lr, base_lr=lr, name='weights'),
        dict(params=scales, lr=lr*range_lr_multiplier, base_lr=lr*range_lr_multiplier, name='ranges')],
        betas=(.9, .95), eps=1e-8, weight_decay=0.)


@torch.no_grad()
def materialized_state(model):
    """Deployment/rollout state without learned ranges or shadow projections."""
    state = {name: value.detach() for name, value in model.state_dict().items()
             if not name.endswith('.qad_range')}
    for name, module in model.named_modules():
        if isinstance(module, Int2Linear):
            state[name+'.weight'] = reconstruction(module.weight, module.qad_range)[0].detach()
    return state


@torch.no_grad()
def sync_sampler(sampler, student):
    """Existing dense BF16 decode kernels consume the materialized INT2 weights."""
    state = materialized_state(student)
    destination = dict(sampler.model.named_parameters())
    if set(destination) != {name for name, _ in student.named_parameters() if not name.endswith('.qad_range')}:
        raise ValueError('sampler parameter inventory differs from the student')
    for name, parameter in destination.items():
        parameter.copy_(state[name])
    sampler.model.clear_fp8_weight_cache()


def sampler_class(base):
    """Compose with existing supported_sampler/rollout classes without bypasses."""
    class QuantizedSampler(base):
        @torch.no_grad()
        def load_from(self, student):
            sync_sampler(self, student)
    return QuantizedSampler


@torch.no_grad()
def pack_q2k(weight, alpha):
    """Exact standard GGML block_q2_K bytes; never re-quantize trained weights."""
    if (not torch.isfinite(weight).all() or not torch.isfinite(alpha).all()
            or (alpha < MIN_RANGE).any() or (alpha > MAX_RANGE).any()):
        raise ValueError('nonfinite weights or inadmissible deployment ranges')
    _, codes, d, minimum = reconstruction(weight, alpha)
    if not torch.isfinite(d).all() or not torch.isfinite(minimum).all() or (d <= 0).any():
        raise ValueError('nonfinite or unrepresentable deployment scales')
    q = codes.cpu().numpy().reshape(-1, 2, 4, 32)
    packed = np.bitwise_or.reduce(q << np.array([0, 2, 4, 6], dtype=np.uint8)[None, None, :, None], axis=2)
    blocks = np.empty((len(q), 84), dtype=np.uint8)
    blocks[:, :16] = 0x11  # sixteen (scale=1,min=1) subblocks
    blocks[:, 16:80] = packed.reshape(-1, 64)
    blocks[:, 80:82] = d.cpu().numpy().astype('<f2').reshape(-1, 1).view(np.uint8)
    blocks[:, 82:84] = minimum.cpu().numpy().astype('<f2').reshape(-1, 1).view(np.uint8)
    return blocks.reshape(weight.shape[0], weight.shape[1]//GROUP*84)


def unpack_q2k(blocks, shape):
    """Reference decoder; release tests additionally use upstream GGUF's decoder."""
    raw = np.asarray(blocks, dtype=np.uint8).reshape(-1, 84)
    if not np.all(raw[:, :16] == 0x11):
        raise ValueError('not the admitted fixed-subscale Q2_K encoding')
    q = raw[:, 16:80].reshape(-1, 2, 32)
    codes = np.stack([(q >> shift) & 3 for shift in (0, 2, 4, 6)], axis=2).reshape(-1, GROUP)
    d = raw[:, 80:82].copy().view('<f2').astype(np.float32)
    minimum = raw[:, 82:84].copy().view('<f2').astype(np.float32)
    return (codes.astype(np.float32)*d-minimum).reshape(shape)


class HiddenForward(torch.nn.Module):
    """Expose the existing Spark hidden-state hook as a real DDP output."""
    def __init__(self, model):
        super().__init__()
        from spark_cpt.train import final_hidden
        self.model = model
        self.box = final_hidden(model)

    def forward(self, inputs, layout):
        self.model(inputs, None, return_logits=False, document_layout=layout)
        return self.box.pop()


def _kl_chunk(student, teacher, student_weight, teacher_weight):
    from spark_cpt._vendor.trl_gkd import generalized_jsd_loss
    logits = F.linear(student, student_weight).float()
    with torch.no_grad():
        target = F.linear(teacher, teacher_weight).float()
    return generalized_jsd_loss(logits, target, beta=0., reduction='sum')


def forward_kl_sum(student, teacher, student_weight, teacher_weight, mask, chunk=256):
    """Full-vocabulary teacher KL with bounded token chunks and frozen teacher."""
    from torch.utils.checkpoint import checkpoint
    if chunk < 1 or student.shape != teacher.shape or student.shape[:-1] != mask.shape:
        raise ValueError('hidden/mask alignment or chunk differs')
    if student_weight.shape != teacher_weight.shape or mask.dtype != torch.bool:
        raise ValueError('same teacher/student vocabulary and boolean masks required')
    hs, ht = student[mask], teacher.detach()[mask]
    result = hs.sum()*0.
    for lo in range(0, len(hs), chunk):
        result = result + checkpoint(_kl_chunk, hs[lo:lo+chunk], ht[lo:lo+chunk],
                                    student_weight, teacher_weight.detach(), use_reentrant=False)
    return result
