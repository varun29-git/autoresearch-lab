from __future__ import annotations

import json
import math
import os
from pathlib import Path

import torch
import torch.nn.functional as functional
from torch import nn

from .model import (
    BitNetAttention,
    BitNetBlock,
    BitNetFeedForward,
    BitNetLlama,
    BitNetLlamaConfig,
    RMSNorm,
    RotaryEmbedding,
    apply_rotary,
    attention,
    make_linear,
)


SPARK_X26_1_7B_PARAMETER_COUNT = 1_707_657_216


def spark_x26_1_7b_config(**overrides) -> BitNetLlamaConfig:
    values = dict(
        vocab_size=131_072,
        dim=2_048,
        n_layers=28,
        n_heads=8,
        n_kv_heads=2,
        ffn_dim=6_656,
        max_seq_len=1_048_576,
        rms_norm_eps=1e-6,
        rope_theta=10_000.0,
        pad_token_id=2,
        weight_mode="dense",
        use_subln=False,
        attention_backend="sdpa_reference",
        local_attention_window=512,
        global_attention_every=4,
        qk_norm_mode="none",
        branch_norm="none",
        value_residual="none",
        residual_dtype="bf16",
        loss_backend="triton",
        loss_chunk_size=4_096,
        quantize_activations=True,
        weight_scale_layout="blockwise",
        linear_backend="deepgemm",
        fp8_backward="full",
        fp8_quantizer="triton_split",
        fp8_cache_weights=True,
        # The config has no GELU enum; SparkFeedForward replaces this sentinel.
        ffn_activation="swiglu",
        fused_pointwise=True,
        fuse_projections=True,
        fused_mlp=False,
        fused_qkv=True,
    )
    values.update(overrides)
    return BitNetLlamaConfig(**values)


class _SparkRotaryValues:
    def __init__(self, local, full):
        self.local, self.full = local, full

    def _map(self, operation):
        return _SparkRotaryValues(operation(self.local), operation(self.full))

    def __getitem__(self, index):
        return self._map(lambda value: value[index])

    def unsqueeze(self, dim):
        return self._map(lambda value: value.unsqueeze(dim))

    def contiguous(self):
        return self._map(lambda value: value.contiguous())


class SparkRotaryEmbedding(nn.Module):
    def __init__(self, config: BitNetLlamaConfig):
        super().__init__()
        full_rotary_dim = config.head_dim // 4
        if full_rotary_dim <= 0 or full_rotary_dim % 2:
            raise ValueError("Spark full-attention RoPE dimension must be positive and even")
        self.local = RotaryEmbedding(config.head_dim, config.max_seq_len, 10_000.0)
        self.full = RotaryEmbedding(full_rotary_dim, config.max_seq_len, 5_000_000.0)

    def forward(self, seq_len, *, device, dtype, offset=0):
        local_cos, local_sin = self.local(seq_len, device=device, dtype=torch.float32, offset=offset)
        full_cos, full_sin = self.full(seq_len, device=device, dtype=torch.float32, offset=offset)
        return (_SparkRotaryValues(local_cos, full_cos),
                _SparkRotaryValues(local_sin, full_sin))


def _apply_spark_rotary(values, cos, sin):
    rotary_dim = cos.shape[-1] * 2
    values_fp32 = values.float()
    rotated = apply_rotary(values_fp32[..., :rotary_dim], cos, sin)
    return torch.cat((rotated, values_fp32[..., rotary_dim:]), dim=-1).to(values.dtype)


class SparkAttention(BitNetAttention):
    def __init__(self, config, *, layer_index):
        super().__init__(config, layer_index=layer_index)
        self.g_proj = nn.Linear(config.dim, config.n_heads, bias=False)
        q_width = config.n_heads * config.head_dim
        if q_width != config.dim:
            if not config.fuse_projections or config.attention_subln_enabled:
                raise ValueError("a query width other than dim needs fused projections and no attention sub-norm")
            kv_width = config.n_kv_heads * config.head_dim
            self.qkv_proj = make_linear(config, config.dim, q_width + 2 * kv_width)
            self.o_proj = make_linear(config, q_width, config.dim, residual=True)

    def forward(self, hidden, cos, sin, attention_mask=None, cache=None, *, value_source=None,
                hidden_fp8=None, document_layout=None):
        batch, length, _ = hidden.shape
        q_width = self.config.n_heads * self.config.head_dim
        kv_width = self.config.n_kv_heads * self.config.head_dim
        if self.config.fuse_projections:
            hidden = hidden.to(self.qkv_proj.weight.dtype)
            qkv = self.qkv_proj(hidden, activation_rows=hidden_fp8)
            query, key, value = qkv.split((q_width, kv_width, kv_width), dim=-1)
        else:
            hidden = hidden.to(self.q_proj.weight.dtype)
            query, key, value = self.q_proj(hidden), self.k_proj(hidden), self.v_proj(hidden)
        gate_score = self.g_proj(hidden)
        query = query.view(batch, length, self.config.n_heads, self.config.head_dim).transpose(1, 2)
        key = key.view(batch, length, self.config.n_kv_heads, self.config.head_dim).transpose(1, 2)
        value = value.view(batch, length, self.config.n_kv_heads, self.config.head_dim).transpose(1, 2)
        gate_score = gate_score.view(batch, length, self.config.n_heads, 1).transpose(1, 2)
        layer_cos = cos.full if self.is_global_layer else cos.local
        layer_sin = sin.full if self.is_global_layer else sin.local
        query = _apply_spark_rotary(query, layer_cos, layer_sin)
        key = _apply_spark_rotary(key, layer_cos, layer_sin)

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
                           dropout_p=self.config.dropout if self.training else 0.0,
                           document_layout=document_layout)
        if cache is not None:
            cache.commit(key, value)
        gate = torch.sigmoid(gate_score.float()).to(output.dtype)
        output = (output * gate).transpose(1, 2).reshape(batch, length, q_width)
        return self.o_proj(self.attn_sub_norm(output))


class SparkFeedForward(BitNetFeedForward):
    def __init__(self, config):
        if config.fused_mlp:
            raise ValueError("Spark GELU MLP does not support the SwiGLU-only fused_mlp path")
        super().__init__(config)

    def forward(self, hidden, hidden_fp8=None):
        if self.fuse_projections:
            hidden = hidden.to(self.gate_up_proj.weight.dtype)
            gate, up = self.gate_up_proj(hidden, activation_rows=hidden_fp8).chunk(2, dim=-1)
        else:
            hidden = hidden.to(self.up_proj.weight.dtype)
            gate = self.gate_proj(hidden, activation_rows=hidden_fp8)
            up = self.up_proj(hidden, activation_rows=hidden_fp8)
        activations = functional.gelu(gate) * up
        return self.down_proj(self.ffn_sub_norm(activations))


class SparkBlock(BitNetBlock):
    def __init__(self, config, *, layer_index):
        super().__init__(config, layer_index=layer_index)
        self.attn = SparkAttention(config, layer_index=layer_index)
        self.ffn = SparkFeedForward(config)
        if config.linear_backend == "torch":
            self.attn_norm.fused = False
            self.ffn_norm.fused = False


class SparkBitNetLlama(BitNetLlama):
    def __init__(self, config=None):
        nn.Module.__init__(self)
        self.config = config or spark_x26_1_7b_config()
        config = self.config
        embedding_dim = config.embedding_dim or config.dim
        projected = config.use_embedding_projection or embedding_dim != config.dim
        self.tok_embeddings = nn.Embedding(config.vocab_size, embedding_dim, padding_idx=config.pad_token_id)
        self.lm_head = None
        self.embed_rot_in = nn.Linear(embedding_dim, config.dim, bias=False) if projected else nn.Identity()
        self.embed_rot_out = nn.Linear(config.dim, embedding_dim, bias=False) if projected else nn.Identity()
        self.dropout = nn.Dropout(config.dropout)
        self.rotary = SparkRotaryEmbedding(config)
        self.layers = nn.ModuleList(SparkBlock(config, layer_index=index) for index in range(config.n_layers))
        self.norm = RMSNorm(config.dim, config.rms_norm_eps,
                            fused=config.fused_pointwise and config.linear_backend != "torch")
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
        return self.lm_head.weight if self.lm_head is not None else self.tok_embeddings.weight


def _map_spark_state_dict(state, config: BitNetLlamaConfig) -> dict[str, torch.Tensor]:
    source = dict(state)
    embedding = source.pop("model.embedding.weight")
    lm_head = source.pop("lm_head.weight", None)
    mapped = {"tok_embeddings.weight": embedding}
    if lm_head is not None and lm_head is not embedding and not torch.equal(lm_head, embedding):
        mapped["lm_head.weight"] = lm_head
    q_width = config.n_heads * config.head_dim
    kv_width = config.n_kv_heads * config.head_dim
    for index in range(config.n_layers):
        source_prefix = f"model.layers.{index}"
        target_prefix = f"layers.{index}"
        qkv = source.pop(f"{source_prefix}.self_attn.q_k_v_proj.weight")
        if config.fuse_projections:
            mapped[f"{target_prefix}.attn.qkv_proj.weight"] = qkv
        else:
            query, key, value = qkv.split((q_width, kv_width, kv_width), dim=0)
            mapped[f"{target_prefix}.attn.q_proj.weight"] = query
            mapped[f"{target_prefix}.attn.k_proj.weight"] = key
            mapped[f"{target_prefix}.attn.v_proj.weight"] = value
        mapped[f"{target_prefix}.attn.g_proj.weight"] = source.pop(f"{source_prefix}.self_attn.g_proj.weight")
        mapped[f"{target_prefix}.attn.o_proj.weight"] = source.pop(f"{source_prefix}.self_attn.out_proj.weight")

        gate = source.pop(f"{source_prefix}.mlp.gate_proj.weight")
        up = source.pop(f"{source_prefix}.mlp.up_proj.weight")
        if config.fuse_projections:
            mapped[f"{target_prefix}.ffn.gate_up_proj.weight"] = torch.cat((gate, up), dim=0)
        else:
            mapped[f"{target_prefix}.ffn.gate_proj.weight"] = gate
            mapped[f"{target_prefix}.ffn.up_proj.weight"] = up
        mapped[f"{target_prefix}.ffn.down_proj.weight"] = source.pop(f"{source_prefix}.mlp.down_proj.weight")
        mapped[f"{target_prefix}.attn_norm.weight"] = source.pop(f"{source_prefix}.input_layernorm.weight")
        mapped[f"{target_prefix}.ffn_norm.weight"] = source.pop(f"{source_prefix}.post_attention_layernorm.weight")
    mapped["norm.weight"] = source.pop("model.norm.weight")
    if source:
        names = ", ".join(sorted(source)[:8])
        suffix = ", ..." if len(source) > 8 else ""
        raise ValueError(f"unmapped Spark checkpoint tensors: {names}{suffix}")
    return mapped


def _checkpoint_files_from_index(index_path: Path) -> list[Path]:
    index = json.loads(index_path.read_text())
    names = sorted(set(index["weight_map"].values()))
    files = [index_path.parent / name for name in names]
    missing = [str(path) for path in files if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Spark checkpoint shards not found: {missing}")
    return files


def _resolve_checkpoints(path: str | os.PathLike[str]) -> list[Path]:
    candidate = Path(path).expanduser()
    if candidate.is_file():
        return [candidate]
    if candidate.is_dir():
        checkpoint = candidate / "model.safetensors"
        if checkpoint.is_file():
            return [checkpoint]
        index = candidate / "model.safetensors.index.json"
        if index.is_file():
            return _checkpoint_files_from_index(index)
        raise FileNotFoundError(f"Spark checkpoint or safetensors index not found in {candidate}")
    if isinstance(path, os.PathLike) or candidate.suffix == ".safetensors":
        raise FileNotFoundError(f"Spark checkpoint not found: {candidate}")
    try:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.utils import EntryNotFoundError
    except ImportError as exc:
        raise ImportError("loading a Hub repo id requires huggingface_hub") from exc
    try:
        index = Path(hf_hub_download(repo_id=str(path), filename="model.safetensors.index.json"))
    except EntryNotFoundError:
        return [Path(hf_hub_download(repo_id=str(path), filename="model.safetensors"))]
    return _checkpoint_files_from_index(index)


def load_spark_x26(path, *, device="cpu", dtype=torch.bfloat16, **overrides) -> BitNetLlama:
    try:
        from safetensors.torch import load_file
    except ImportError as exc:
        raise ImportError("loading Spark weights requires safetensors") from exc

    config = spark_x26_1_7b_config(**overrides)
    device = torch.device(device)
    state = {}
    for checkpoint in _resolve_checkpoints(path):
        shard = load_file(str(checkpoint), device=str(device))
        overlap = state.keys() & shard.keys()
        if overlap:
            raise ValueError(f"duplicate Spark checkpoint tensors: {sorted(overlap)}")
        state.update(shard)
    mapped = _map_spark_state_dict(state, config)
    with torch.device("meta"):
        model = SparkBitNetLlama(config)
        if "lm_head.weight" in mapped:
            model.lm_head = nn.Linear(config.dim, config.vocab_size, bias=False)
    expected = set(model.state_dict())
    unexpected = set(mapped) - expected
    missing = expected - set(mapped)
    missing_buffers = {name for name in missing if name.endswith(".quantization_strength")}
    if unexpected or missing != missing_buffers:
        details = []
        if unexpected:
            details.append(f"unexpected={sorted(unexpected)}")
        if missing != missing_buffers:
            details.append(f"missing={sorted(missing - missing_buffers)}")
        raise ValueError("Spark state does not match SparkBitNetLlama: " + "; ".join(details))
    mapped = {name: tensor.to(device=device, dtype=dtype) for name, tensor in mapped.items()}
    for name in missing_buffers:
        mapped[name] = torch.tensor(config.quantization_strength, dtype=torch.float32, device=device)
    model.load_state_dict(mapped, strict=True, assign=True)
    return model
