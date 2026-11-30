from __future__ import annotations

import os
from pathlib import Path

import torch

from .model import BitNetLlama, BitNetLlamaConfig


QWEN3_1_7B_PARAMETER_COUNT = 1_720_574_976


def qwen3_1_7b_config(**overrides) -> BitNetLlamaConfig:
    values = dict(
        vocab_size=151_936,
        dim=2_048,
        n_layers=28,
        n_heads=16,
        n_kv_heads=8,
        ffn_dim=6_144,
        max_seq_len=4_096,
        rms_norm_eps=1e-6,
        rope_theta=1_000_000.0,
        pad_token_id=151_643,
        weight_mode="dense",
        use_subln=False,
        attention_backend="sdpa_reference",
        local_attention_window=4_096,
        global_attention_every=1,
        qk_norm_mode="learned_rms",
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
        fused_pointwise=True,
        fuse_projections=True,
        fused_mlp=True,
        fused_qkv=True,
    )
    values.update(overrides)
    return BitNetLlamaConfig(**values)


def _map_qwen3_state_dict(state, config: BitNetLlamaConfig) -> dict[str, torch.Tensor]:
    source = dict(state)
    embedding = source.get("model.embed_tokens.weight")
    if embedding is None:
        raise ValueError("Qwen3 checkpoint is missing model.embed_tokens.weight")
    lm_head = source.pop("lm_head.weight", None)
    if lm_head is not None and lm_head is not embedding and not torch.equal(lm_head, embedding):
        raise ValueError("Qwen3-1.7B-Base requires a tied lm_head.weight")

    mapped = {"tok_embeddings.weight": source.pop("model.embed_tokens.weight")}
    for index in range(config.n_layers):
        source_prefix = f"model.layers.{index}"
        target_prefix = f"layers.{index}"
        query = source.pop(f"{source_prefix}.self_attn.q_proj.weight")
        key = source.pop(f"{source_prefix}.self_attn.k_proj.weight")
        value = source.pop(f"{source_prefix}.self_attn.v_proj.weight")
        if config.fuse_projections:
            mapped[f"{target_prefix}.attn.qkv_proj.weight"] = torch.cat((query, key, value), dim=0)
        else:
            mapped[f"{target_prefix}.attn.q_proj.weight"] = query
            mapped[f"{target_prefix}.attn.k_proj.weight"] = key
            mapped[f"{target_prefix}.attn.v_proj.weight"] = value
        mapped[f"{target_prefix}.attn.o_proj.weight"] = source.pop(f"{source_prefix}.self_attn.o_proj.weight")
        mapped[f"{target_prefix}.attn.q_norm.weight"] = source.pop(f"{source_prefix}.self_attn.q_norm.weight")
        mapped[f"{target_prefix}.attn.k_norm.weight"] = source.pop(f"{source_prefix}.self_attn.k_norm.weight")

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
        raise ValueError(f"unmapped Qwen3 checkpoint tensors: {names}{suffix}")
    return mapped


def _resolve_checkpoint(path: str | os.PathLike[str]) -> Path:
    candidate = Path(path).expanduser()
    if candidate.is_dir():
        checkpoint = candidate / "model.safetensors"
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Qwen3 checkpoint not found: {checkpoint}")
        return checkpoint
    if candidate.is_file():
        return candidate
    if isinstance(path, os.PathLike) or candidate.suffix == ".safetensors":
        raise FileNotFoundError(f"Qwen3 checkpoint not found: {candidate}")
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise ImportError("loading a Hub repo id requires huggingface_hub") from exc
    return Path(hf_hub_download(repo_id=str(path), filename="model.safetensors"))


def load_qwen3_1_7b(path, *, device="cpu", dtype=torch.bfloat16, **overrides) -> BitNetLlama:
    try:
        from safetensors.torch import load_file
    except ImportError as exc:
        raise ImportError("loading Qwen3 weights requires safetensors") from exc

    config = qwen3_1_7b_config(**overrides)
    device = torch.device(device)
    checkpoint = _resolve_checkpoint(path)
    state = load_file(str(checkpoint), device=str(device))
    mapped = _map_qwen3_state_dict(state, config)
    with torch.device("meta"):
        model = BitNetLlama(config)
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
        raise ValueError("Qwen3 state does not match BitNetLlama: " + "; ".join(details))
    mapped = {name: tensor.to(device=device, dtype=dtype) for name, tensor in mapped.items()}
    for name in missing_buffers:
        mapped[name] = torch.tensor(config.quantization_strength, dtype=torch.float32, device=device)
    model.load_state_dict(mapped, strict=True, assign=True)
    return model
