"""Optional PyTorch STE-QAT layers and teacher losses; CPU execution by default."""

from __future__ import annotations


def _torch():
    try:
        import torch
    except ImportError as error:
        raise RuntimeError("QAT requires the project's Torch dependency; NumPy PTQ remains available") from error
    return torch


def ternary_ste(weight, group_size=128, clip_gradient=False):
    torch = _torch()
    if weight.ndim != 2 or weight.shape[-1] % group_size:
        raise ValueError("weight must be 2D with input dimension divisible by group_size")
    groups = weight.reshape(*weight.shape[:-1], weight.shape[-1] // group_size, group_size)
    scale = groups.abs().mean(dim=-1, keepdim=True).clamp_min(torch.finfo(weight.dtype).eps)
    normalized = groups / scale
    quantized = normalized.round().clamp(-1, 1)
    if clip_gradient:
        mask = (normalized.abs() <= 1).to(weight.dtype)

        class ClippedSTE(torch.autograd.Function):
            @staticmethod
            def forward(ctx, values, target, group_scale, gradient_mask):
                reconstructed = values + (target - values).detach()
                ctx.save_for_backward(gradient_mask, reconstructed)
                return reconstructed * group_scale

            @staticmethod
            def backward(ctx, grad_output):
                gradient_mask, reconstructed = ctx.saved_tensors
                grad_scale = (grad_output * reconstructed).sum(dim=-1, keepdim=True)
                return grad_output * gradient_mask, None, grad_scale, None

        result = ClippedSTE.apply(groups, quantized, scale, mask)
    else:
        result = (groups + (quantized - groups).detach()) * scale
    return result.reshape_as(weight)


def activation_int8_ste(activations):
    torch = _torch()
    if activations.ndim < 1:
        raise ValueError("activations must have at least one dimension")
    scale = (activations.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 127).detach()
    normalized = activations / scale
    quantized = normalized.round().clamp(-127, 127)
    return (normalized + (quantized - normalized).detach()) * scale


def teacher_kl_loss(student_logits, teacher_logits, temperature=1.0):
    torch = _torch()
    if student_logits.shape != teacher_logits.shape:
        raise ValueError("teacher and student logits must have identical shapes")
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    functional = torch.nn.functional
    student = functional.log_softmax(student_logits.float() / temperature, dim=-1)
    teacher = functional.softmax(teacher_logits.float().detach() / temperature, dim=-1)
    return functional.kl_div(student, teacher, reduction="batchmean") * temperature ** 2


def hidden_recovery_loss(student_hidden, teacher_hidden):
    torch = _torch()
    if student_hidden.shape != teacher_hidden.shape:
        raise ValueError("teacher and student hidden states must have identical shapes")
    return torch.nn.functional.mse_loss(student_hidden.float(), teacher_hidden.float().detach())


def build_qat_loss(ground_truth_loss, student_logits=None, teacher_logits=None,
                   distillation_weight=0.0, temperature=1.0):
    if distillation_weight < 0:
        raise ValueError("distillation_weight cannot be negative")
    if distillation_weight == 0:
        return ground_truth_loss
    if student_logits is None or teacher_logits is None:
        raise ValueError("teacher-guided QAT requires student and teacher logits")
    return ground_truth_loss + distillation_weight * teacher_kl_loss(
        student_logits, teacher_logits, temperature)


def make_ternary_linear(linear, group_size=128, quantize_activations=False):
    torch = _torch()

    class TernaryLinear(torch.nn.Module):
        def __init__(self, source):
            super().__init__()
            if not isinstance(source, torch.nn.Linear):
                raise TypeError("source must be torch.nn.Linear")
            self.weight = source.weight
            self.bias = source.bias
            self.group_size = group_size
            self.quantize_activations = quantize_activations
            if source.in_features % group_size:
                raise ValueError(f"{source.in_features} input features are incompatible with group {group_size}")

        def forward(self, inputs):
            weight = ternary_ste(self.weight, self.group_size)
            if self.quantize_activations:
                inputs = activation_int8_ste(inputs)
            return torch.nn.functional.linear(inputs, weight, self.bias)

        def extra_repr(self):
            return f"group_size={self.group_size}, quantize_activations={self.quantize_activations}"

    return TernaryLinear(linear)


def replace_linear_modules(model, group_size=128, exclude=(), quantize_activations=False):
    """Replace explicitly allowed Linear modules; embeddings and heads are untouched."""
    torch = _torch()
    excluded = set(exclude)
    replaced = []
    skipped = []

    def visit(module, prefix):
        for name, child in list(module.named_children()):
            path = f"{prefix}.{name}" if prefix else name
            if path in excluded or any(path.startswith(item + ".") for item in excluded):
                skipped.append(path)
                continue
            if isinstance(child, torch.nn.Linear):
                if child.in_features % group_size:
                    skipped.append(path)
                    continue
                setattr(module, name, make_ternary_linear(child, group_size, quantize_activations))
                replaced.append(path)
            else:
                visit(child, path)

    visit(model, "")
    return {"replaced": replaced, "skipped": skipped,
            "exceptions_retained": sorted(excluded),
            "embedding_modules_modified": False}
