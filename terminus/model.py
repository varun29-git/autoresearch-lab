from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as functional
from torch.utils.checkpoint import checkpoint

from .kernels import attention
from .quantization import (
    deepgemm_bitlinear,
    validate_fp8_options,
    quantize_weight_directions,
    dequantize_activation_fp8_e4m3,
    expand_scales,
    quantize_activation_fp8_e4m3,
    validate_block,
    weight_scales,
)


@dataclass(frozen=True)
class BitNetLlamaConfig:
    vocab_size: int = 32_000
    dim: int = 768
    n_layers: int = 20
    n_heads: int = 12
    n_kv_heads: int = 4
    ffn_dim: int = 2048
    max_seq_len: int = 4096
    rms_norm_eps: float = 1e-5
    rope_theta: float = 10_000.0
    dropout: float = 0.0
    pad_token_id: int | None = None
    weight_init: str = "normal"
    alpha_group_size: int = 128
    attention_backend: str = "fa3"
    use_subln: bool = True
    use_attention_subln: bool | None = None
    use_ffn_subln: bool | None = None
    ffn_activation: str = "swiglu"
    use_embedding_projection: bool = False
    quantize_activations: bool = False
    quantization_strength: float = 1.0
    weight_mode: str = "ternary"
    residual_init_scale: float = 1.0
    gradient_checkpointing: bool = False
    local_attention_window: int = 1024
    global_attention_every: int = 5
    qk_norm_mode: str = "unit_rms"
    weight_scale_layout: str = "rowwise"
    linear_backend: str = "torch"
    loss_chunk_size: int = 256
    fp8_backward: str = "bf16"
    fp8_quantizer: str = "torch"
    fp8_cache_weights: bool = False
    loss_backend: str = "checkpoint"
    fused_pointwise: bool = False
    fuse_projections: bool = False
    residual_dtype: str = "fp32"
    embedding_dim: int | None = None
    fused_mlp: bool = False
    fused_qkv: bool = False
    fp8_wgrad_splits: int = 0
    fp8_wgrad_recipe: str = "1d1d"
    branch_norm: str = "none"
    value_residual: str = "none"
    local_attention_backend: str = ""
    fused_fp8_producers: bool = False
    attention_head_dim: int = 0  # 0: dim // n_heads; Spark-X2.6-4B has 16 heads of 256 at width 2560

    def __post_init__(self):
        validate_fp8_options(self.fp8_backward, self.fp8_quantizer)
        if isinstance(self.fp8_wgrad_splits, bool) or not isinstance(self.fp8_wgrad_splits, int) or self.fp8_wgrad_splits not in {0, 1, 2, 4, 8, 16}:
            raise ValueError("fp8_wgrad_splits must be 0 (DeepGEMM), 1, 2, 4, 8 or 16")
        if self.fp8_wgrad_splits and (self.linear_backend not in {"deepgemm", "rocm_fp8", "rocm_fp8_triton", "rocm_fp8_te"} or self.fp8_backward != "full"):
            raise ValueError("split-K FP8 wgrad requires DeepGEMM with full FP8 backward")
        if self.fp8_wgrad_recipe not in {"1d1d", "1d2d_bf16"}:
            raise ValueError("fp8_wgrad_recipe must be 1d1d or 1d2d_bf16")
        if self.fp8_wgrad_recipe != "1d1d" and (self.linear_backend != "deepgemm" or self.fp8_backward != "full" or self.fp8_wgrad_splits):
            raise ValueError("the 1d2d_bf16 wgrad recipe requires DeepGEMM full FP8 backward without split-K")
        if self.fused_mlp and (not self.fused_pointwise or not self.fuse_projections or self.ffn_activation != "swiglu"):
            raise ValueError("fused_mlp requires fused pointwise, fused projections and SwiGLU")
        if self.fused_qkv and (not self.fused_pointwise or not self.fuse_projections):
            raise ValueError("fused_qkv requires fused pointwise and fused projections")
        if self.linear_backend not in {"deepgemm", "rocm_fp8", "rocm_fp8_triton", "rocm_fp8_te"} and (self.fp8_backward != "bf16" or self.fp8_quantizer != "torch" or self.fp8_cache_weights):
            raise ValueError("FP8 backward and fused quantizers require the explicit DeepGEMM backend")
        if self.loss_backend not in {"checkpoint", "streaming", "triton", "triton_fp8", "triton_fp8_quack"}:
            raise ValueError("unknown linear cross entropy backend")
        if self.loss_backend.startswith("triton_fp8") and not self.quantize_activations:
            raise ValueError("the FP8 head branch requires the FP8 activation recipe")
        if self.fused_fp8_producers and not (self.fused_pointwise and self.fuse_projections and (self.linear_backend == "deepgemm" or self.linear_backend.startswith("rocm_fp8")) and self.quantize_activations):
            raise ValueError("producer FP8 fusion requires fused pointwise kernels, packed projections and an explicit native FP8 recipe")
        if self.residual_dtype not in {"fp32", "bf16"}:
            raise ValueError("residual_dtype must be fp32 or bf16")
        if self.embedding_dim is not None and (isinstance(self.embedding_dim, bool)
                or not isinstance(self.embedding_dim, int) or not 0 < self.embedding_dim <= self.dim):
            raise ValueError("embedding_dim must be a positive integer no larger than model width")
        for name in ("use_subln", "use_embedding_projection", "quantize_activations", "gradient_checkpointing", "fp8_cache_weights", "fused_pointwise", "fuse_projections", "fused_mlp", "fused_qkv", "fused_fp8_producers"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a boolean")
        for name in ("use_attention_subln", "use_ffn_subln"):
            if getattr(self, name) is not None and not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a boolean or null")
        for name in ("vocab_size", "dim", "n_layers", "n_heads", "n_kv_heads", "ffn_dim", "max_seq_len", "alpha_group_size", "local_attention_window", "global_attention_every", "loss_chunk_size"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("rms_norm_eps", "rope_theta", "residual_init_scale"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if isinstance(self.attention_head_dim, bool) or not isinstance(self.attention_head_dim, int) or self.attention_head_dim < 0:
            raise ValueError("attention_head_dim must be a non-negative integer")
        if (not self.attention_head_dim and self.dim % self.n_heads) or self.n_heads % self.n_kv_heads or self.head_dim % 2:
            raise ValueError("invalid GQA dimensions or odd RoPE head dimension")
        if self.n_layers % self.global_attention_every or self.local_attention_window > self.max_seq_len:
            raise ValueError("require complete local/global cycles and window <= context")
        if not 0 <= self.dropout < 1 or not 0 <= self.quantization_strength <= 1:
            raise ValueError("invalid dropout or quantization strength")
        if self.attention_backend not in {"fa3", "flex", "sdpa_reference", "rocm_aiter", "rocm_ck"}:
            raise ValueError("unknown attention backend")
        if self.local_attention_backend not in {"", "fa3", "flex", "sdpa_reference", "rocm_aiter", "rocm_ck"}:
            raise ValueError("unknown local attention backend")
        if self.local_attention_backend == "sdpa_reference" and self.attention_backend != "sdpa_reference":
            raise ValueError("a reference local backend cannot be mixed into a production run")
        if self.local_attention_backend and self.local_attention_backend != "sdpa_reference" and self.dropout:
            raise ValueError("production local attention requires dropout=0")
        if self.attention_backend != "sdpa_reference" and self.dropout:
            raise ValueError("production attention requires dropout=0")
        if self.attention_backend != "sdpa_reference" and self.head_dim not in {64, 128, 256}:
            raise ValueError("production attention requires head_dim 64, 128 or 256")
        if self.weight_init not in {"normal", "orthogonal"} or self.ffn_activation not in {"swiglu", "relu2"}:
            raise ValueError("unsupported initialization or FFN activation")
        if self.qk_norm_mode not in {"learned_rms", "unit_rms", "none"}:
            raise ValueError("Q/K normalization must be learned_rms, unit_rms or none")
        if self.branch_norm not in {"none", "peri"}:
            raise ValueError("branch_norm must be none or peri")
        if self.value_residual not in {"none", "learned"}:
            raise ValueError("value_residual must be none or learned")
        if self.qk_norm_mode == "learned_rms" and self.fused_qkv and not self.fused_pointwise:
            raise ValueError("the packed learned-gain Q/K path requires fused_pointwise")
        if self.pad_token_id is not None and not 0 <= self.pad_token_id < self.vocab_size:
            raise ValueError("pad_token_id is outside the vocabulary")
        if self.weight_scale_layout not in {"rowwise", "blockwise"} or self.linear_backend not in {"torch", "deepgemm", "rocm_fp8", "rocm_fp8_triton", "rocm_fp8_te"}:
            raise ValueError("unknown quantization layout or linear backend")
        if self.weight_mode not in {"ternary", "dense"}:
            raise ValueError("weight_mode must be ternary (QAT) or dense (FP8/BF16 dense-weight pretraining)")
        if self.linear_backend == "deepgemm" and (
            not self.quantize_activations or self.weight_scale_layout != "blockwise"
            or self.alpha_group_size != 128 or self.quantization_strength != 1
            or self.dim % 128 or self.ffn_dim % 128 or (self.n_kv_heads * self.head_dim) % 128
        ):
            raise ValueError("DeepGEMM requires full FP8, blockwise 128 scales and aligned dimensions")
        if self.linear_backend.startswith("rocm_fp8"):
            from production.amd.backend import validate_recipe

            validate_recipe(self)

    @property
    def head_dim(self):
        return self.attention_head_dim or self.dim // self.n_heads

    @property
    def attention_subln_enabled(self):
        return self.use_subln if self.use_attention_subln is None else self.use_attention_subln

    @property
    def ffn_subln_enabled(self):
        return self.use_subln if self.use_ffn_subln is None else self.use_ffn_subln


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5, *, gain="channel", fused=False): # yi​=gi​x^i​
        super().__init__()
        self.dim, self.eps = dim, eps
        self.fused = fused
        self.weight = None if gain == "none" else nn.Parameter(torch.ones(()) if gain == "scalar" else torch.ones(dim))

    def forward(self, values):
        if self.fused:
            from .pointwise import rms_norm

            return rms_norm(values, self.weight, self.eps)
        values_fp32 = values.float() # RMSNorm is calculated in FP32.
        normalized = values_fp32 * torch.rsqrt(values_fp32.square().mean(dim=-1, keepdim=True) + self.eps) # y=xd1​∑i​xi2​+ϵ
        if self.weight is not None:
            normalized = normalized * self.weight.float()
        return normalized.to(values.dtype) # BF16 → FP32 normalization → BF16


class BitLinear(nn.Module):
    """Identity STE; activation precision never implicitly changes weight grouping."""

    def __init__(self, in_features, out_features, *, eps=1e-6, weight_init="normal", alpha_group_size=128,
                 quantization_strength=1.0, quantize_activations=False, init_scale=1.0,
                 weight_scale_layout="rowwise", linear_backend="torch", fp8_backward="bf16", fp8_quantizer="torch", fp8_cache_weights=False,
                 fp8_wgrad_splits=0, fp8_wgrad_recipe="1d1d", weight_mode="ternary"):
        super().__init__()
        validate_fp8_options(fp8_backward, fp8_quantizer)
        if fp8_wgrad_recipe not in {"1d1d", "1d2d_bf16"}:
            raise ValueError("fp8_wgrad_recipe must be 1d1d or 1d2d_bf16")
        if weight_mode not in {"ternary", "dense"}:
            raise ValueError("weight_mode must be ternary or dense")
        if isinstance(fp8_wgrad_splits, bool) or not isinstance(fp8_wgrad_splits, int) or fp8_wgrad_splits not in {0, 1, 2, 4, 8, 16}:
            raise ValueError("invalid FP8 wgrad split count")
        if fp8_wgrad_splits and (linear_backend not in {"deepgemm", "rocm_fp8", "rocm_fp8_triton", "rocm_fp8_te"} or fp8_backward != "full"):
            raise ValueError("split-K FP8 wgrad requires DeepGEMM with full FP8 backward")
        if linear_backend == "rocm_fp8_te" and fp8_wgrad_splits:
            raise ValueError("TE owns its split-K scheduling; fp8_wgrad_splits must be zero")
        if not isinstance(fp8_cache_weights, bool):
            raise ValueError("fp8_cache_weights must be a boolean")
        if linear_backend not in {"deepgemm", "rocm_fp8", "rocm_fp8_triton", "rocm_fp8_te"} and (fp8_backward != "bf16" or fp8_quantizer != "torch" or fp8_cache_weights):
            raise ValueError("FP8 backward and fused quantizers require DeepGEMM")
        validate_block(alpha_group_size, eps)
        if min(in_features, out_features) <= 0 or weight_init not in {"normal", "orthogonal"}:
            raise ValueError("invalid linear dimensions or initialization")
        if not 0 <= quantization_strength <= 1 or not math.isfinite(init_scale) or init_scale <= 0:
            raise ValueError("invalid strength or initialization scale")
        if weight_scale_layout not in {"rowwise", "blockwise"} or linear_backend not in {"torch", "deepgemm", "rocm_fp8", "rocm_fp8_triton", "rocm_fp8_te"}:
            raise ValueError("unknown quantization layout or linear backend")
        if linear_backend == "deepgemm" and (eps != 1e-6 or weight_scale_layout != "blockwise" or alpha_group_size != 128
                or not quantize_activations or quantization_strength != 1 or in_features % 128 or out_features % 128):
            raise ValueError("DeepGEMM requires full FP8 quantization and aligned 128x128 weight blocks")
        if linear_backend.startswith("rocm_fp8") and (
                weight_mode not in {"dense", "ternary"} or fp8_backward != "full" or fp8_quantizer != "triton_split"
                or weight_scale_layout != "blockwise" or alpha_group_size != 128
                or not quantize_activations or quantization_strength != 1
                or in_features % 128 or out_features % 128 or fp8_wgrad_recipe != "1d1d"):
            raise ValueError("ROCm FP8 requires full-backward 128-block scaling and immediate weight quantization")
        self.in_features, self.out_features = in_features, out_features
        self.eps, self.alpha_group_size = eps, alpha_group_size
        self.quantize_activations = quantize_activations
        self.weight_scale_layout, self.linear_backend = weight_scale_layout, linear_backend
        self.fp8_backward, self.fp8_quantizer = fp8_backward, fp8_quantizer
        self.fp8_wgrad_splits = fp8_wgrad_splits
        self.fp8_wgrad_recipe = fp8_wgrad_recipe
        self.fp8_cache_weights = fp8_cache_weights
        self.weight_mode = weight_mode
        self._fp8_weight_cache = None
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.register_buffer("quantization_strength", torch.tensor(float(quantization_strength)))
        if weight_init == "orthogonal":
            nn.init.orthogonal_(self.weight)
        else:
            nn.init.normal_(self.weight, std=1 / math.sqrt(in_features))
        with torch.no_grad():
            self.weight.mul_(init_scale)

    def alpha_values(self):
        return weight_scales(self.weight, self.alpha_group_size, self.eps, layout=self.weight_scale_layout)

    def alpha_scale(self):
        return expand_scales(self.alpha_values(), self.out_features, self.in_features, self.alpha_group_size, self.weight_scale_layout)

    @torch.no_grad()
    def ternary_weight(self, scale=None):
        scale = self.alpha_scale() if scale is None else scale
        return (self.weight.float() / scale).round().clamp(-1, 1).to(torch.int8)

    def quantized_weight(self):
        latent = self.weight.float()
        if self.weight_mode == "dense":
            return latent  # dense stage: FP32 latent weights, no ternarization
        with torch.no_grad():
            scale = self.alpha_scale()
            target = scale * self.ternary_weight(scale).float()
        return latent + self.quantization_strength * (target - latent).detach()

    def quantized_activation(self, values):
        codes, scales = quantize_activation_fp8_e4m3(values, self.alpha_group_size)
        target = dequantize_activation_fp8_e4m3(codes, scales, self.alpha_group_size, values.dtype)
        return values + self.quantization_strength.to(values.dtype) * (target - values).detach(), scales

    def clear_fp8_weight_cache(self):
        self._fp8_weight_cache = None

    def _weight_operands(self, values):
        if not self.fp8_cache_weights or self.weight.is_inference():
            return None
        transposed = torch.is_grad_enabled() and values.requires_grad and self.fp8_backward != "bf16"
        identity = (id(self.weight), self.weight.data_ptr(), self.weight._version, self.weight.device,
                    self.weight.dtype, self.weight.shape, self.weight.stride(), self.fp8_quantizer, transposed,
                    self.weight_mode, torch.is_inference_mode_enabled())
        if self._fp8_weight_cache is None or self._fp8_weight_cache[0] != identity:
            if self.linear_backend.startswith("rocm_fp8"):
                from production.amd.backend import quantize_weight

                operands = quantize_weight(self.weight, transposed=transposed,
                                           weight_mode=self.weight_mode)
            else:
                operands = quantize_weight_directions(self.weight, weight_mode=self.weight_mode,
                                                      transposed=transposed, backend=self.fp8_quantizer)
            self._fp8_weight_cache = (identity, operands)
        return self._fp8_weight_cache[1]

    def forward(self, values, activation_rows=None):
        if self.linear_backend.startswith("rocm_fp8"):
            from production.amd.backend import linear

            return linear(values.to(torch.bfloat16), self.weight,
                          weight_operands=self._weight_operands(values),
                          backend=self.linear_backend, splits=self.fp8_wgrad_splits or 1,
                          weight_mode=self.weight_mode, activation_rows=activation_rows)
        if self.linear_backend == "deepgemm":
            return deepgemm_bitlinear(values.to(torch.bfloat16), self.weight,
                                     backward_mode=self.fp8_backward, quantizer=self.fp8_quantizer,
                                     weight_operands=self._weight_operands(values),
                                     wgrad_splits=self.fp8_wgrad_splits, weight_mode=self.weight_mode,
                                     wgrad_recipe=self.fp8_wgrad_recipe, activation_rows=activation_rows)
        if self.quantize_activations:
            values, _ = self.quantized_activation(values)
        return functional.linear(values, self.quantized_weight().to(values.dtype))


class RotaryEmbedding(nn.Module):
    def __init__(self, dim, max_seq_len, theta=10_000.0):
        super().__init__()
        if dim <= 0 or dim % 2:
            raise ValueError("RoPE requires a positive even dimension")
        self.dim, self.max_seq_len, self.theta = dim, max_seq_len, theta

    def forward(self, seq_len, *, device, dtype, offset=0):
        if seq_len <= 0 or offset < 0 or offset + seq_len > self.max_seq_len:
            raise ValueError("RoPE positions exceed configured context")
        with torch.autocast(device_type=device.type, enabled=False):
            positions = torch.arange(offset, offset + seq_len, device=device, dtype=torch.float32)
            frequencies = self.theta ** (-torch.arange(0, self.dim, 2, device=device, dtype=torch.float32) / self.dim)
            angles = torch.outer(positions, frequencies)
            return angles.cos().to(dtype)[None, None], angles.sin().to(dtype)[None, None]


def apply_rotary(values, cos, sin):
    # Embeddings/residuals are FP32 while projection outputs are BF16. Do not
    # accidentally promote Q/K to FP32 and reject them at the FA3 boundary.
    cos, sin = cos.to(values.dtype), sin.to(values.dtype)
    first, second = values.chunk(2, dim=-1)
    return torch.cat((first * cos - second * sin, second * cos + first * sin), dim=-1)


class LayerKVCache:
    def __init__(self, capacity):
        if capacity <= 0:
            raise ValueError("cache capacity must be positive")
        self.capacity, self.length = capacity, 0
        self.keys = self.values = None

    def attention_inputs(self, keys, values):
        if self.keys is None:
            shape = (*keys.shape[:2], self.capacity, keys.shape[-1])
            self.keys, self.values = keys.new_empty(shape), values.new_empty(shape)
        elif (keys.shape[:2] != self.keys.shape[:2] or keys.shape[-1] != self.keys.shape[-1]
              or keys.device != self.keys.device or keys.dtype != self.keys.dtype):
            raise ValueError("cache batch, heads, device or dtype changed")
        offset = self.length
        total = offset + keys.shape[2]
        if total <= self.capacity:
            self.keys[:, :, offset:total].copy_(keys)
            self.values[:, :, offset:total].copy_(values)
            return self.keys[:, :, :total], self.values[:, :, :total], offset
        return (torch.cat((self.keys[:, :, :offset], keys), dim=2),
                torch.cat((self.values[:, :, :offset], values), dim=2), offset)

    def commit(self, keys, values):
        length = min(keys.shape[2], self.capacity)
        if keys.shape[2] > self.capacity:
            self.keys[:, :, :length].copy_(keys[:, :, -length:])
            self.values[:, :, :length].copy_(values[:, :, -length:])
        self.length = length


class InferenceKVCache:
    def __init__(self, config):
        self.config, self.position = config, 0
        self.layers = [LayerKVCache(config.max_seq_len if (index + 1) % config.global_attention_every == 0
                                    else config.local_attention_window) for index in range(config.n_layers)]
        # Rolling raw layer-0 values for value_residual="learned"; capacity
        # config.max_seq_len, lazily allocated on the first cached step.
        self.value_residual_buffer = None


def make_linear(config, in_features, out_features, *, residual=False):
    return BitLinear(in_features, out_features, weight_init=config.weight_init,
                     alpha_group_size=config.alpha_group_size, quantization_strength=config.quantization_strength,
                     quantize_activations=config.quantize_activations,
                     init_scale=config.residual_init_scale if residual else 1.0,
                     weight_scale_layout=config.weight_scale_layout, linear_backend=config.linear_backend,
                     fp8_backward=config.fp8_backward, fp8_quantizer=config.fp8_quantizer,
                     fp8_cache_weights=config.fp8_cache_weights, fp8_wgrad_splits=config.fp8_wgrad_splits,
                     fp8_wgrad_recipe=config.fp8_wgrad_recipe, weight_mode=config.weight_mode)


class BitNetAttention(nn.Module):
    def __init__(self, config, *, layer_index):
        super().__init__()
        self.config = config
        self.is_global_layer = (layer_index + 1) % config.global_attention_every == 0
        self.value_residual = config.value_residual != "none"
        if self.value_residual and layer_index >= 1:
            # ResFormer V1 skip: V' = lambda[0] * V_1 + lambda[1] * V_n, free scalars.
            self.value_lambda = nn.Parameter(torch.tensor([0.5, 0.5]))
        if config.fuse_projections:
            self.qkv_proj = make_linear(config, config.dim, config.dim + 2 * config.n_kv_heads * config.head_dim)
        else:
            self.q_proj = make_linear(config, config.dim, config.dim)
            self.k_proj = make_linear(config, config.dim, config.n_kv_heads * config.head_dim)
            self.v_proj = make_linear(config, config.dim, config.n_kv_heads * config.head_dim)
        self.o_proj = make_linear(config, config.dim, config.dim, residual=True)
        norm_gain = "channel" if config.qk_norm_mode == "learned_rms" else "none"
        self.q_norm = RMSNorm(config.head_dim, config.rms_norm_eps, gain=norm_gain, fused=config.fused_pointwise) if config.qk_norm_mode != "none" else nn.Identity()
        self.k_norm = RMSNorm(config.head_dim, config.rms_norm_eps, gain=norm_gain, fused=config.fused_pointwise) if config.qk_norm_mode != "none" else nn.Identity()
        self.attn_sub_norm = RMSNorm(config.dim, config.rms_norm_eps, gain="scalar", fused=config.fused_pointwise) if config.attention_subln_enabled else nn.Identity()

    def forward(self, hidden, cos, sin, attention_mask=None, cache=None, *, value_source=None, hidden_fp8=None, document_layout=None):
        batch, length, _ = hidden.shape
        if self.config.fused_qkv:
            from .pointwise import packed_qkv_rope

            learned_gains = self.config.qk_norm_mode == "learned_rms"
            query, key, value = packed_qkv_rope(self.qkv_proj(hidden, activation_rows=hidden_fp8), cos, sin,
                self.config.n_heads, self.config.n_kv_heads, self.config.rms_norm_eps,
                normalize_qk=self.config.qk_norm_mode != "none",
                q_gain=self.q_norm.weight if learned_gains else None,
                k_gain=self.k_norm.weight if learned_gains else None)
        else:
            if self.config.fuse_projections:
                kv_width = self.config.n_kv_heads * self.config.head_dim
                query, key, value = self.qkv_proj(hidden, activation_rows=hidden_fp8).split((self.config.dim, kv_width, kv_width), dim=-1)
            else:
                query, key, value = self.q_proj(hidden), self.k_proj(hidden), self.v_proj(hidden)
            query = query.view(batch, length, self.config.n_heads, self.config.head_dim).transpose(1, 2)
            key = key.view(batch, length, self.config.n_kv_heads, self.config.head_dim).transpose(1, 2)
            value = value.view(batch, length, self.config.n_kv_heads, self.config.head_dim).transpose(1, 2)
            if self.config.fused_pointwise and self.config.qk_norm_mode == "unit_rms" and document_layout is None:
                from .pointwise import qk_rope

                query, key = (qk_rope(values, cos, sin, self.config.rms_norm_eps) for values in (query, key))
            else:
                query, key = apply_rotary(self.q_norm(query), cos, sin), apply_rotary(self.k_norm(key), cos, sin)
        if value_source is not None:
            # Mix only the new positions' values, before the cache window below.
            if self.config.fused_pointwise and value.is_cuda:
                from .pointwise import value_mix

                value = value_mix(value_source, value, self.value_lambda)
            else:
                value = self.value_lambda[0] * value_source + self.value_lambda[1] * value
        if self.value_residual and value_source is None:
            # Exposed for BitNetLlama's cross-layer V1 plumbing; forward must keep
            # returning a plain tensor because the protected stability monitor
            # hooks module outputs.
            # Only V1 is handed to the model. Retaining every later layer's
            # mixed values here keeps large activation storage alive between
            # optimizer updates, including under activation checkpointing.
            self.values_used = value
        offset = 0
        if cache is not None:
            key, value, offset = cache.attention_inputs(key, value)
        probe = getattr(self, "stability_probe", None)
        if probe is not None and probe.active and cache is None:
            probe.record_attention(self.stability_layer, query, key, self.is_global_layer,
                                   document_layout=document_layout)
        backend = self.config.attention_backend
        if not self.is_global_layer and self.config.local_attention_backend:
            backend = self.config.local_attention_backend
        output = attention(query, key, value, backend=backend,
                           local_window=None if self.is_global_layer else self.config.local_attention_window,
                           query_position_offset=offset, attention_mask=attention_mask,
                           dropout_p=self.config.dropout if self.training else 0.0, document_layout=document_layout)
        if cache is not None:
            cache.commit(key, value)
        output = output.transpose(1, 2).reshape(batch, length, self.config.dim)
        return self.o_proj(self.attn_sub_norm(output))


class BitNetFeedForward(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ffn_activation = config.ffn_activation
        self.fused_pointwise = config.fused_pointwise
        self.fused_mlp = config.fused_mlp
        self.emit_fp8 = config.fused_fp8_producers
        self.amd_fp8 = config.linear_backend.startswith("rocm_fp8")
        self.fuse_projections = config.fuse_projections and self.ffn_activation == "swiglu"
        if self.fuse_projections:
            self.gate_up_proj = make_linear(config, config.dim, 2 * config.ffn_dim)
        elif self.ffn_activation == "swiglu":
            self.gate_proj = make_linear(config, config.dim, config.ffn_dim)
        if not self.fuse_projections:
            self.up_proj = make_linear(config, config.dim, config.ffn_dim)
        self.down_proj = make_linear(config, config.ffn_dim, config.dim, residual=True)
        self.ffn_sub_norm = RMSNorm(config.ffn_dim, config.rms_norm_eps, gain="scalar", fused=config.fused_pointwise) if config.ffn_subln_enabled else nn.Identity()

    def forward(self, hidden, hidden_fp8=None):
        if self.fused_mlp:
            weight = self.ffn_sub_norm.weight if isinstance(self.ffn_sub_norm, RMSNorm) else None
            eps = self.ffn_sub_norm.eps if weight is not None else 0.
            gate_input = self.gate_up_proj(hidden, activation_rows=hidden_fp8)
            if self.emit_fp8:
                if self.amd_fp8:
                    from production.amd.producers import packed_swiglu_norm_fp8
                else:
                    from .pointwise import packed_swiglu_norm_fp8

                out, codes, scales = packed_swiglu_norm_fp8(gate_input, weight, eps)
                return self.down_proj(out, activation_rows=(codes, scales))
            from .pointwise import packed_swiglu_norm

            return self.down_proj(packed_swiglu_norm(gate_input, weight, eps))
        if self.ffn_activation == "swiglu":
            gate, up = (self.gate_up_proj(hidden).chunk(2, dim=-1) if self.fuse_projections
                        else (self.gate_proj(hidden), self.up_proj(hidden)))
            if self.fused_pointwise:
                from .pointwise import swiglu

                activations = swiglu(gate, up)
            else:
                activations = functional.silu(gate) * up
        else:
            activations = functional.relu(self.up_proj(hidden)).square()
        return self.down_proj(self.ffn_sub_norm(activations))


class BitNetBlock(nn.Module):
    def __init__(self, config, *, layer_index):
        super().__init__()
        self.config = config
        self.attn_norm = RMSNorm(config.dim, config.rms_norm_eps, fused=config.fused_pointwise)
        self.ffn_norm = RMSNorm(config.dim, config.rms_norm_eps, fused=config.fused_pointwise)
        peri = config.branch_norm == "peri"
        self.attn_out_norm = (RMSNorm(config.dim, config.rms_norm_eps, fused=config.fused_pointwise)
                              if peri else nn.Identity())
        self.ffn_out_norm = (RMSNorm(config.dim, config.rms_norm_eps, fused=config.fused_pointwise)
                             if peri else nn.Identity())
        self.attn = BitNetAttention(config, layer_index=layer_index)
        self.ffn = BitNetFeedForward(config)

    def forward(self, hidden, cos, sin, attention_mask=None, cache=None, *, value_source=None, document_layout=None):
        fuse_fp8 = (self.config.fused_fp8_producers and hidden.is_cuda and cache is None
                    and (self.attn.qkv_proj.linear_backend == "deepgemm"
                         or self.attn.qkv_proj.linear_backend.startswith("rocm_fp8")))
        if fuse_fp8:
            if self.config.linear_backend.startswith("rocm_fp8"):
                from production.amd.producers import rms_norm_fp8
            else:
                from .pointwise import rms_norm_fp8

            normed, codes, scales = rms_norm_fp8(hidden, self.attn_norm.weight, self.attn_norm.eps)
            hidden = hidden + self.attn_out_norm(self.attn(normed, cos, sin, attention_mask, cache,
                                                           value_source=value_source, hidden_fp8=(codes, scales), document_layout=document_layout))
            normed, codes, scales = rms_norm_fp8(hidden, self.ffn_norm.weight, self.ffn_norm.eps)
            return hidden + self.ffn_out_norm(self.ffn(normed, hidden_fp8=(codes, scales)))
        hidden = hidden + self.attn_out_norm(self.attn(self.attn_norm(hidden), cos, sin, attention_mask, cache,
                                                       value_source=value_source, document_layout=document_layout))
        return hidden + self.ffn_out_norm(self.ffn(self.ffn_norm(hidden)))


def linear_cross_entropy_sum(hidden, weight, targets):
    return functional.cross_entropy(functional.linear(hidden, weight).float(), targets, ignore_index=-100, reduction="sum")


def chunked_cross_entropy_sum(hidden, weight, targets, chunk_size):
    hidden, targets = hidden.reshape(-1, hidden.shape[-1]), targets.reshape(-1)
    total = hidden.new_zeros((), dtype=torch.float32)
    for start in range(0, targets.numel(), chunk_size):
        arguments = (hidden[start:start + chunk_size], weight, targets[start:start + chunk_size])
        if torch.is_grad_enabled():
            total = total + checkpoint(linear_cross_entropy_sum, *arguments, use_reentrant=False, preserve_rng_state=False)
        else:
            total = total + linear_cross_entropy_sum(*arguments)
    return total


class BitNetLlama(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        self.config = config or BitNetLlamaConfig()
        config = self.config
        embedding_dim = config.embedding_dim or config.dim
        projected = config.use_embedding_projection or embedding_dim != config.dim
        self.tok_embeddings = nn.Embedding(config.vocab_size, embedding_dim, padding_idx=config.pad_token_id)
        self.embed_rot_in = nn.Linear(embedding_dim, config.dim, bias=False) if projected else nn.Identity()
        self.embed_rot_out = nn.Linear(config.dim, embedding_dim, bias=False) if projected else nn.Identity()
        self.dropout = nn.Dropout(config.dropout)
        self.rotary = RotaryEmbedding(config.head_dim, config.max_seq_len, config.rope_theta)
        self.layers = nn.ModuleList(BitNetBlock(config, layer_index=index) for index in range(config.n_layers))
        self.norm = RMSNorm(config.dim, config.rms_norm_eps, fused=config.fused_pointwise)
        nn.init.normal_(self.tok_embeddings.weight, std=1 / math.sqrt(embedding_dim))
        if embedding_dim != config.dim:
            nn.init.normal_(self.embed_rot_in.weight, std=1 / math.sqrt(embedding_dim))
            nn.init.normal_(self.embed_rot_out.weight, std=1 / math.sqrt(config.dim))
        elif config.use_embedding_projection:
            nn.init.orthogonal_(self.embed_rot_in.weight)
            nn.init.orthogonal_(self.embed_rot_out.weight)
        if config.pad_token_id is not None:
            with torch.no_grad():
                self.tok_embeddings.weight[config.pad_token_id].zero_()

    @property
    def output_weight(self):
        """The embedding/head projection; Spark may explicitly untie these."""
        return self.tok_embeddings.weight

    def forward(self, input_ids, targets=None, attention_mask=None, *, return_logits=True, document_layout=None):
        if input_ids.ndim != 2 or min(input_ids.shape) <= 0 or input_ids.dtype != torch.long:
            raise ValueError("input_ids must be nonempty int64 [batch, sequence]")
        if targets is not None and (targets.shape != input_ids.shape or targets.dtype != torch.long):
            raise ValueError("targets must be pre-shifted int64 with input shape; use -100 to ignore")
        if document_layout is not None:
            document_layout.validate_for(input_ids.shape, input_ids.device)
            if attention_mask is not None:
                raise ValueError("document layout already defines the attention mask")
        if attention_mask is not None:
            if attention_mask.shape != input_ids.shape or attention_mask.dtype != torch.bool:
                raise ValueError("attention_mask must be boolean [batch, sequence]")
            if self.config.attention_backend != "sdpa_reference":
                raise ValueError("padded attention requires the explicit reference backend; production uses packed streams")
        hidden = self.embed_rot_in(self.dropout(self.tok_embeddings(input_ids)))
        hidden = hidden.to(torch.bfloat16 if self.config.residual_dtype == "bf16" else torch.float32)
        cos, sin = self.rotary(input_ids.shape[1], device=hidden.device, dtype=hidden.dtype)
        if document_layout is not None:
            positions = document_layout.positions
            cos = cos[0, 0][positions].unsqueeze(1).contiguous()
            sin = sin[0, 0][positions].unsqueeze(1).contiguous()
        value_source = None
        for index, layer in enumerate(self.layers):
            # With value_residual, layer 0 stays uncheckpointed so its stashed V1
            # carries gradients (a checkpointed stash would be a no-grad tensor
            # and v_proj_0 would silently stop learning). V1 then enters later
            # checkpointed regions as a grad-carrying input, which non-reentrant
            # checkpoint tracks correctly.
            use_checkpoint = (self.config.gradient_checkpointing and self.training and torch.is_grad_enabled()
                              and not (self.config.value_residual != "none" and index == 0))
            if use_checkpoint and self.config.value_residual != "none":
                hidden = checkpoint(layer, hidden, cos, sin, attention_mask,
                                    use_reentrant=False, value_source=value_source, document_layout=document_layout)
            elif use_checkpoint:
                hidden = checkpoint(layer, hidden, cos, sin, attention_mask, use_reentrant=False, document_layout=document_layout)
            elif self.config.value_residual != "none":
                hidden = layer(hidden, cos, sin, attention_mask, value_source=value_source, document_layout=document_layout)
                if value_source is None:
                    # Every fused value-mix saves a contiguous V1 for backward.
                    # Make that copy once, so the later layers share its storage
                    # and its gradient-carrying layout conversion.
                    value_source = layer.attn.values_used.contiguous()
                    layer.attn.values_used = None
            else:
                hidden = layer(hidden, cos, sin, attention_mask, document_layout=document_layout)
        hidden = self.embed_rot_out(self.norm(hidden))
        output_weight = self.output_weight
        logits = functional.linear(hidden, output_weight) if return_logits else None
        loss = loss_sum = loss_tokens = None
        if targets is not None:
            loss_tokens = targets.ne(-100).sum()
            if logits is None:
                if self.config.loss_backend == "checkpoint":
                    loss_sum = chunked_cross_entropy_sum(hidden, output_weight, targets, self.config.loss_chunk_size)
                else:
                    from .loss import streaming_cross_entropy_sum

                    loss_sum = streaming_cross_entropy_sum(hidden, output_weight, targets,
                        self.config.loss_chunk_size,
                        backend=self.config.loss_backend if self.config.loss_backend.startswith("triton") else "torch",
                        wgrad_recipe=self.config.fp8_wgrad_recipe)
            else:
                loss_sum = functional.cross_entropy(logits.reshape(-1, self.config.vocab_size).float(), targets.reshape(-1), ignore_index=-100, reduction="sum")
            loss = loss_sum / loss_tokens.clamp_min(1)
        return {"logits": logits, "loss": loss, "loss_sum": loss_sum, "loss_tokens": loss_tokens}

    @torch.inference_mode()
    def forward_cached(self, input_ids, *, cache=None, return_logits=True, last_logits_only=False):
        if self.training:
            raise RuntimeError("cached inference requires model.eval()")
        if input_ids.ndim != 2 or min(input_ids.shape) <= 0 or input_ids.dtype != torch.long:
            raise ValueError("input_ids must be nonempty int64 [batch, sequence]")
        cache = cache or InferenceKVCache(self.config)
        if cache.config != self.config:
            raise ValueError("cache belongs to a different model configuration")
        hidden = self.embed_rot_in(self.tok_embeddings(input_ids))
        hidden = hidden.to(torch.bfloat16 if self.config.residual_dtype == "bf16" else torch.float32)
        cos, sin = self.rotary(input_ids.shape[1], device=hidden.device, dtype=hidden.dtype, offset=cache.position)
        if self.config.value_residual != "none":
            new_tokens = input_ids.shape[1]
            for index, (layer, layer_cache) in enumerate(zip(self.layers, cache.layers)):
                if index == 0:
                    hidden = layer(hidden, cos, sin, cache=layer_cache, value_source=None)
                    values = layer.attn.values_used.contiguous()
                    layer.attn.values_used = None
                    buffer = values if cache.value_residual_buffer is None else torch.cat(
                        (cache.value_residual_buffer, values), dim=2)
                    cache.value_residual_buffer = buffer[:, :, -self.config.max_seq_len:]
                else:
                    # Tail of the rolling V_1 buffer aligned to the new positions.
                    value_source = cache.value_residual_buffer[:, :, -new_tokens:]
                    hidden = layer(hidden, cos, sin, cache=layer_cache, value_source=value_source)
        else:
            for layer, layer_cache in zip(self.layers, cache.layers):
                hidden = layer(hidden, cos, sin, cache=layer_cache)
        cache.position += input_ids.shape[1]
        if last_logits_only:
            hidden = hidden[:, -1:]
        hidden = self.embed_rot_out(self.norm(hidden))
        logits = functional.linear(hidden, self.output_weight) if return_logits else None
        return {"logits": logits, "loss": None, "loss_tokens": None}, cache

    def clear_fp8_weight_cache(self):
        from .loss import clear_head_fp8_cache

        clear_head_fp8_cache()
        for _, module in self.bitlinear_named_modules():
            module.clear_fp8_weight_cache()

    def bitlinear_named_modules(self):
        return ((name, module) for name, module in self.named_modules() if isinstance(module, BitLinear))

    def alpha_parameters(self):
        return []

    def named_alpha_parameters(self):
        return []

    @torch.no_grad()
    def set_quantization_strength_(self, strength):
        native_fp8 = self.config.linear_backend == "deepgemm" or self.config.linear_backend.startswith("rocm_fp8")
        if not 0 <= strength <= 1 or (native_fp8 and strength != 1):
            raise ValueError("invalid quantization strength for the selected backend")
        for _, module in self.bitlinear_named_modules():
            module.quantization_strength.fill_(strength)

    def count_parameters(self):
        projected = sum(module.weight.numel() for _, module in self.bitlinear_named_modules())
        total = sum(parameter.numel() for parameter in self.parameters())
        return {"total": total, "ternary": projected, "unquantized": total - projected,
                "weight_mode": self.config.weight_mode}
