"""Capture a fixed-shape, single-device training microstep.

Optimizer, clipping, finite checks, schedules, data and checkpointing stay outside
the graph. Weight quantization is captured and runs on every replay, so updated
latent weights cannot reuse stale FP8 codes. Gradients accumulate into persistent
FP32 buffers and must be zeroed with set_to_none=False between updates.
"""
import torch

_LAYOUT_TENSORS = ("positions", "segment_ids", "token_indices", "cu_seqlens")


def layouts_match(captured, new):
    """Replay is valid when the host launch argument and the buffer shapes match.

    Segment values are copied into the captured buffers. A different maximum
    segment length would keep the first batch's launch configuration.
    """
    if captured is None or new is None:
        return captured is None and new is None
    if captured.max_segment_length != new.max_segment_length:
        return False
    for name in _LAYOUT_TENSORS:
        left, right = getattr(captured, name), getattr(new, name)
        if left.shape != right.shape or left.dtype != right.dtype or left.device != right.device:
            return False
    return True


def copy_layout(captured, new):
    if not layouts_match(captured, new):
        raise ValueError("document layout cannot reuse the captured segment buffers")
    for name in _LAYOUT_TENSORS:
        getattr(captured, name).copy_(getattr(new, name))


class CapturedMicrostep:
    def __init__(self, model, inputs, targets, *, amp_dtype=torch.bfloat16, document_layout=None):
        if not inputs.is_cuda or model.config.dropout or model.config.gradient_checkpointing:
            raise ValueError("CUDA graph microsteps require CUDA, zero dropout and retained activations")
        self.model = model
        self.inputs, self.targets = inputs.contiguous().clone(), targets.contiguous().clone()
        self.layout = None if document_layout is None else document_layout._map(lambda tensor: tensor.contiguous().clone())
        self.scale = torch.ones((), device=inputs.device)
        self.parameters = [p for p in model.parameters() if p.requires_grad]
        for p in self.parameters:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
        self.gradients = [p.grad for p in self.parameters]
        self.graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream(device=inputs.device)
        stream.wait_stream(torch.cuda.current_stream(inputs.device))

        def forward_backward():
            layout = {} if self.layout is None else {"document_layout": self.layout}
            with torch.autocast("cuda", dtype=amp_dtype):
                loss_sum = model(self.inputs, self.targets, return_logits=False, **layout)["loss_sum"]
                loss = loss_sum * self.scale
            loss.backward()
            return loss_sum

        # Compile/JIT and initialize all lazy kernel state before capture.
        with torch.cuda.stream(stream):
            for _ in range(3):
                torch._foreach_zero_(self.gradients)
                model.clear_fp8_weight_cache()
                forward_backward()
        torch.cuda.current_stream(inputs.device).wait_stream(stream)
        torch.cuda.synchronize(inputs.device)
        torch._foreach_zero_(self.gradients)
        model.clear_fp8_weight_cache()
        with torch.cuda.graph(self.graph, stream=stream):
            self.loss_sum = forward_backward()
        # Retain operands whose addresses are embedded in captured native calls.
        self.weight_operands = [module._fp8_weight_cache for _, module in model.bitlinear_named_modules()]
        torch._foreach_zero_(self.gradients)

    def matches(self, inputs, targets, document_layout=None):
        return (inputs.shape == self.inputs.shape and targets.shape == self.targets.shape
                and inputs.dtype == self.inputs.dtype and targets.dtype == self.targets.dtype
                and inputs.device == self.inputs.device and targets.device == self.targets.device
                and layouts_match(self.layout, document_layout))

    def run(self, inputs, targets, loss_scale, document_layout=None):
        if not self.matches(inputs, targets, document_layout):
            raise ValueError("captured microstep shape, dtype, device, or document layout changed")
        if self.layout is not None:
            copy_layout(self.layout, document_layout)
        if any(p.grad is not gradient for p, gradient in zip(self.parameters, self.gradients)):
            raise RuntimeError("captured gradient buffers were replaced; use zero_grad(set_to_none=False)")
        self.inputs.copy_(inputs)
        self.targets.copy_(targets)
        self.scale.fill_(loss_scale)
        self.graph.replay()
        return self.loss_sum
