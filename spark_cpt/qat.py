"""Ternary quantization-aware training for Spark-X2.6-1.7B (POSTTRAIN_PLAN section 4).

The student keeps FP32 shadow weights. Every projection inside the decoder layers (fused QKV, output,
fused gate/up, down) runs its forward with ``scale * code``: codes in {-1, 0, +1}, one mean-absolute scale
per 128x128 block (ragged edge blocks average only their real elements), scales detached, and an identity
straight-through estimator that hands the output gradient to the shadow weight unchanged. This is the
reviewed reference of ``production/amd/QAT_ALLOCATION.md`` (``BitLinear(weight_mode="ternary")``), except
that the forward weight is exactly ``scale * code`` instead of ``latent + (target - latent)``, so the packed
export reproduces the training forward bit for bit.

High precision: the tied embedding / output head, every norm gain, and the 8-row sigmoid output gate
``g_proj``. ``apply_qat`` swaps the class of the selected ``BitLinear`` modules in place, so parameter
names, the state dict and the optimizer groups are unchanged and the shadow weights are never written by
quantization.

The ternary GEMMs run in BF16 on the fake-quantized weights (``linear_backend="torch"``); the fused ROCm
FP8 forwards of ``fast_spark`` read ``module.weight`` directly and are refused.

``python3 -m spark_cpt.qat --checkpoint ckpt.pt --output DIR`` writes ``DIR/ternary.safetensors`` (packed
codes + scales, everything else as trained) and ``DIR/shadow.safetensors`` (the FP32 shadow state dict).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

from terminus.model import BitLinear

GROUP = (128, 128)
EPS = 1e-6
FORMAT = "spark_ternary_v1"
STUDENT = dict(linear_backend="torch", quantize_activations=False, fp8_backward="bf16", fp8_quantizer="torch",
               fp8_cache_weights=False)


def _group(group):
    group = tuple(group)
    if len(group) != 2 or any(isinstance(g, bool) or not isinstance(g, int) or g <= 0 for g in group):
        raise ValueError("group must be two positive integers (rows, columns)")
    return group


def expand(scales, shape, group=GROUP):
    rows, cols = shape
    return scales.repeat_interleave(group[0], dim=0).repeat_interleave(group[1], dim=1)[:rows, :cols]


@torch.no_grad()
def absmean_scales(weight, group=GROUP, eps=EPS):
    """Mean |w| per (rows x columns) block, FP32, floored at ``eps``; the arithmetic of
    ``terminus.quantization.weight_scales`` generalized to rectangular blocks."""
    group = _group(group)
    if weight.ndim != 2 or min(weight.shape) <= 0:
        raise ValueError("weight must be a nonempty matrix")
    (rows, cols), (gr, gc) = weight.shape, group
    pr, pc = (-rows) % gr, (-cols) % gc
    blocks = F.pad(weight.float().abs(), (0, pc, 0, pr)).reshape((rows + pr) // gr, gr, (cols + pc) // gc, gc)
    if not pr and not pc:
        return blocks.mean(dim=(1, 3)).clamp_min(eps)
    row_counts = (rows - torch.arange(blocks.shape[0], device=weight.device) * gr).clamp(max=gr)
    col_counts = (cols - torch.arange(blocks.shape[2], device=weight.device) * gc).clamp(max=gc)
    return (blocks.sum(dim=(1, 3)) / (row_counts[:, None] * col_counts[None, :])).clamp_min(eps)


@torch.no_grad()
def ternary_codes(weight, group=GROUP, eps=EPS):
    """int8 codes round(w / scale) clamped to {-1, 0, +1}, and the block scales."""
    scales = absmean_scales(weight, group, eps)
    codes = (weight.float() / expand(scales, weight.shape, group)).round().clamp(-1, 1).to(torch.int8)
    return codes, scales


def dequantize(codes, scales, group=GROUP):
    return expand(scales, codes.shape, group) * codes.float()


@torch.no_grad()
def ternary_absmean(w, group=GROUP, eps=EPS):
    """The fake-quantized weight ``scale * code`` (FP32) and its block scales."""
    codes, scales = ternary_codes(w, group, eps)
    return dequantize(codes, scales, group), scales


class TernarySTE(torch.autograd.Function):
    """Forward ``scale * code``; backward passes the gradient through unchanged (identity STE)."""

    @staticmethod
    def forward(ctx, weight, group, eps):
        return ternary_absmean(weight, group, eps)[0].to(weight.dtype)

    @staticmethod
    def backward(ctx, grad):
        return grad, None, None


def fake_quant(weight, group=GROUP, eps=EPS):
    return TernarySTE.apply(weight, _group(group), eps)


class TernaryLinear(BitLinear):
    qat_group = GROUP

    def forward(self, values, activation_rows=None):
        if activation_rows is not None:
            raise ValueError("ternary QAT takes BF16 activations, not FP8 activation rows")
        return F.linear(values, fake_quant(self.weight, self.qat_group).to(values.dtype))


def _check_alignment(config, group):
    if not config.fuse_projections:
        return
    slices = {"q": config.n_heads * config.head_dim, "k/v": config.n_kv_heads * config.head_dim,
              "gate/up": config.ffn_dim}
    if bad := {name: rows for name, rows in slices.items() if rows % group[0]}:
        raise ValueError(f"fused projection slices {bad} are not multiples of {group[0]} rows: "
                         "a scale block would straddle two logical matrices")


def _fast_spark_installed():
    fast = sys.modules.get("spark_cpt.fast_spark")
    if fast is None or not fast._REFERENCE:
        return False
    from terminus.spark import SparkAttention, SparkFeedForward
    return (SparkAttention.forward is not fast._REFERENCE["attention"]
            or SparkFeedForward.forward is not fast._REFERENCE["ffn"])


def ternary_modules(model, keep_layers=()):
    """(name, module) of every BitLinear in the decoder layers except ``keep_layers``. Nothing outside
    the layers is a BitLinear in Spark: the embedding is the tied head and g_proj is an nn.Linear."""
    outside = [name for name, module in model.named_modules()
               if isinstance(module, BitLinear) and not name.startswith("layers.")]
    if outside:
        raise ValueError(f"BitLinear outside the decoder layers has no QAT policy: {outside}")
    keep = set(keep_layers)
    if unknown := keep - set(range(len(model.layers))):
        raise ValueError(f"keep_layers outside the model: {sorted(unknown)}")
    return [(f"layers.{index}.{name}", module)
            for index, layer in enumerate(model.layers) if index not in keep
            for name, module in layer.named_modules() if isinstance(module, BitLinear)]


def apply_qat(model, group=GROUP, keep_layers=()):
    """Make the policy's projections ternary in the forward; returns the summary recorded in the run contract."""
    group = _group(group)
    if _fast_spark_installed():
        raise ValueError("fast_spark's fused FP8 forwards bypass BitLinear.forward; QAT v1 runs the BF16 path")
    _check_alignment(model.config, group)
    selected = ternary_modules(model, keep_layers)
    for name, module in selected:
        if module.linear_backend != "torch" or module.quantize_activations:
            raise ValueError(f"{name}: QAT v1 runs BF16 GEMMs on fake-quantized weights; "
                             "build the student with linear_backend='torch' and no activation quantization")
        if module.weight.dtype != torch.float32:
            raise ValueError(f"{name}: shadow weights must be FP32")
    for _, module in selected:
        module.__class__ = TernaryLinear
        module.qat_group = group
    ternary = sum(module.weight.numel() for _, module in selected)
    return {"group": list(group), "eps": EPS, "ste": "identity", "keep_layers": sorted(set(keep_layers)),
            "ternary_modules": len(selected), "ternary_parameters": ternary,
            "high_precision_parameters": sum(p.numel() for p in model.parameters()) - ternary}


def ternary_names(model):
    return [f"{name}.weight" for name, module in model.named_modules() if isinstance(module, TernaryLinear)]


def pack_codes(codes):
    """Codes in {-1, 0, +1} to uint8, four per byte along the last dimension, ``code + 1`` in two bits,
    first code in the low bits; the tail is padded with code 0."""
    if codes.dtype != torch.int8 or codes.ndim != 2 or ((codes < -1) | (codes > 1)).any():
        raise ValueError("codes must be an int8 matrix in {-1, 0, +1}")
    fields = F.pad((codes + 1).to(torch.uint8), (0, (-codes.shape[1]) % 4), value=1)
    fields = fields.reshape(codes.shape[0], -1, 4)
    return fields[..., 0] | fields[..., 1] << 2 | fields[..., 2] << 4 | fields[..., 3] << 6


def unpack_codes(packed, width):
    if packed.dtype != torch.uint8 or packed.ndim != 2 or packed.shape[1] != -(-width // 4):
        raise ValueError("packed codes do not match the declared width")
    shifts = torch.tensor([0, 2, 4, 6], dtype=torch.uint8, device=packed.device)
    fields = (packed.unsqueeze(-1) >> shifts) & 3
    if (fields == 3).any():
        raise ValueError("packed codes hold the unused field value 3")
    return fields.reshape(packed.shape[0], -1)[:, :width].to(torch.int8) - 1


@torch.no_grad()
def export_ternary(state, ternary, path, group=GROUP):
    """Write ``path``: ``<name>.codes`` (packed) and ``<name>.scales`` for every weight in ``ternary``, every
    other tensor of ``state`` unchanged; the layout is in the safetensors metadata."""
    from safetensors.torch import save_file
    group, ternary = _group(group), set(ternary)
    if missing := ternary - set(state):
        raise ValueError(f"ternary weights missing from the state: {sorted(missing)}")
    tensors, shapes = {}, {}
    for name, tensor in state.items():
        if name in ternary:
            codes, scales = ternary_codes(tensor, group)
            tensors[f"{name}.codes"], tensors[f"{name}.scales"] = pack_codes(codes), scales
            shapes[name] = list(tensor.shape)
        else:
            tensors[name] = tensor.detach().clone().contiguous()
    metadata = {"format": FORMAT, "group": json.dumps(list(group)), "eps": repr(EPS),
                "codes": "uint8, four 2-bit fields (code + 1) per byte along the input dimension, low bits first",
                "shapes": json.dumps(shapes, sort_keys=True)}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(path), metadata=metadata)


def load_ternary(path):
    """(state with each ternary weight dequantized to FP32 ``scale * code``, codes, scales)."""
    from safetensors import safe_open
    from safetensors.torch import load_file
    with safe_open(str(path), framework="pt") as handle:
        metadata = handle.metadata()
    if metadata.get("format") != FORMAT:
        raise ValueError(f"not a {FORMAT} file")
    group, shapes = tuple(json.loads(metadata["group"])), json.loads(metadata["shapes"])
    tensors = load_file(str(path))
    state, codes, scales = {}, {}, {}
    for name, (rows, cols) in shapes.items():
        codes[name] = unpack_codes(tensors.pop(f"{name}.codes"), cols)
        scales[name] = tensors.pop(f"{name}.scales")
        if codes[name].shape != (rows, cols) or scales[name].shape != (-(-rows // group[0]), -(-cols // group[1])):
            raise ValueError(f"{name}: codes or scales do not match the declared shape")
        state[name] = dequantize(codes[name], scales[name], group)
    state.update(tensors)
    return state, codes, scales


def export_shadow(state, path):
    from safetensors.torch import save_file
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    save_file({name: tensor.detach().clone().contiguous() for name, tensor in state.items()}, str(path),
              metadata={"format": "spark_shadow_v1"})


def load_shadow(path):
    from safetensors.torch import load_file
    return load_file(str(path))


def main():
    parser = argparse.ArgumentParser(description="Export a train.py --qat checkpoint")
    parser.add_argument("--checkpoint", required=True, help="ckpt-*.pt or model-*.pt written by train.py --qat")
    parser.add_argument("--output", required=True)
    a = parser.parse_args()
    from terminus.spark import SparkBitNetLlama, spark_x26_1_7b_config
    payload = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    recipe = payload["contract"]["recipe"].get("qat")
    if not recipe:
        raise ValueError("checkpoint was not trained with --qat")
    state = payload["model"]
    with torch.device("meta"):
        model = SparkBitNetLlama(spark_x26_1_7b_config(vocab_size=state["tok_embeddings.weight"].shape[0], **STUDENT))
    apply_qat(model, recipe["group"], recipe["keep_layers"])
    if set(state) != set(model.state_dict()):
        raise ValueError("checkpoint tensors differ from the Spark student")
    out = Path(a.output)
    export_ternary(state, ternary_names(model), out / "ternary.safetensors", recipe["group"])
    export_shadow(state, out / "shadow.safetensors")
    print(json.dumps({"checkpoint": a.checkpoint, "state": payload.get("state"), "output": str(out),
                      "ternary_weights": len(ternary_names(model)), **recipe}))


if __name__ == "__main__":
    main()
