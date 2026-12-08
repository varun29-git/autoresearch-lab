"""Atomic checkpoint save/prune and HuggingFace Spark2_5 safetensors export."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil

import torch


def unmap_spark_state_dict(state: dict[str, torch.Tensor], config) -> dict[str, torch.Tensor]:
    """Invert ``terminus.spark._map_spark_state_dict`` cleanly for Spark2_5 HF export."""
    out: dict[str, torch.Tensor] = {}
    out["model.embedding.weight"] = state["tok_embeddings.weight"].detach().cpu().to(torch.bfloat16)
    if "lm_head.weight" in state:
        out["lm_head.weight"] = state["lm_head.weight"].detach().cpu().to(torch.bfloat16)

    q_width = config.n_heads * config.head_dim
    kv_width = config.n_kv_heads * config.head_dim
    for idx in range(config.n_layers):
        sp = f"layers.{idx}"
        tp = f"model.layers.{idx}"
        if f"{sp}.attn.qkv_proj.weight" in state:
            qkv = state[f"{sp}.attn.qkv_proj.weight"]
        else:
            qkv = torch.cat(
                (state[f"{sp}.attn.q_proj.weight"], state[f"{sp}.attn.k_proj.weight"], state[f"{sp}.attn.v_proj.weight"]),
                dim=0,
            )
        if qkv.shape[0] != q_width + 2 * kv_width:
            raise ValueError(f"Unexpected qkv row width at layer {idx}: {qkv.shape}")
        out[f"{tp}.self_attn.q_k_v_proj.weight"] = qkv.detach().cpu().to(torch.bfloat16)
        out[f"{tp}.self_attn.g_proj.weight"] = state[f"{sp}.attn.g_proj.weight"].detach().cpu().to(torch.bfloat16)
        out[f"{tp}.self_attn.out_proj.weight"] = state[f"{sp}.attn.o_proj.weight"].detach().cpu().to(torch.bfloat16)

        if f"{sp}.ffn.gate_up_proj.weight" in state:
            gate, up = state[f"{sp}.ffn.gate_up_proj.weight"].chunk(2, dim=0)
        else:
            gate, up = state[f"{sp}.ffn.gate_proj.weight"], state[f"{sp}.ffn.up_proj.weight"]
        out[f"{tp}.mlp.gate_proj.weight"] = gate.detach().cpu().to(torch.bfloat16)
        out[f"{tp}.mlp.up_proj.weight"] = up.detach().cpu().to(torch.bfloat16)
        out[f"{tp}.mlp.down_proj.weight"] = state[f"{sp}.ffn.down_proj.weight"].detach().cpu().to(torch.bfloat16)
        out[f"{tp}.input_layernorm.weight"] = state[f"{sp}.attn_norm.weight"].detach().cpu().to(torch.bfloat16)
        out[f"{tp}.post_attention_layernorm.weight"] = state[f"{sp}.ffn_norm.weight"].detach().cpu().to(torch.bfloat16)

    out["model.norm.weight"] = state["norm.weight"].detach().cpu().to(torch.bfloat16)
    return out


def atomic_save(path: str | Path, payload: dict) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    with open(tmp, "wb") as stream:
        torch.save(payload, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, target)
    return target


def compact_optimizer_state(state_dict: dict) -> dict:
    """Store Adam floating moments in BF16 (~50% smaller checkpoints) matching rl_train.py."""
    def _shrink(name, val):
        return val.to(torch.bfloat16) if torch.is_tensor(val) and val.is_floating_point() and name != "step" else val

    return {
        "state": {k: {n: _shrink(n, v) for n, v in s.items()} for k, s in state_dict["state"].items()},
        "param_groups": state_dict["param_groups"],
    }


def restore_optimizer_state(optimizer, state_dict: dict) -> None:
    optimizer.load_state_dict(state_dict)
    for group in optimizer.param_groups:
        for p in group["params"]:
            for name, value in optimizer.state.get(p, {}).items():
                if torch.is_tensor(value) and value.is_floating_point() and name != "step" and value.dtype != p.dtype:
                    optimizer.state[p][name] = value.to(p.dtype)


def prune_checkpoints(directory: str | Path, *, pattern: str = "ckpt-*.pt", keep_last: int = 3, pinned=()) -> list[Path]:
    """Delete older rolling step checkpoints while preserving pinned/best checkpoints."""
    out_dir = Path(directory)
    pinned_resolved = {Path(p).resolve() for p in pinned if p}
    candidates = sorted(
        (p for p in out_dir.glob(pattern) if p.resolve() not in pinned_resolved),
        key=lambda p: p.stat().st_mtime,
    )
    removed: list[Path] = []
    if keep_last >= 0 and len(candidates) > keep_last:
        for stale in candidates[:len(candidates) - keep_last]:
            stale.unlink(missing_ok=True)
            removed.append(stale)
    return removed


def export_hf_safetensors(model, init_dir: str | Path, export_dir: str | Path, *, metadata: dict | None = None) -> Path:
    """Export trained SparkBitNetLlama weights back into HF `Spark2_5ForCausalLM` directory."""
    from safetensors.torch import save_file

    src = Path(init_dir)
    dst = Path(export_dir)
    dst.mkdir(parents=True, exist_ok=True)
    for fname in (
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "chat_template.jinja",
        "configuration_spark.py",
        "modeling_spark.py",
        "generation_config.json",
    ):
        fp = src / fname
        if fp.is_file():
            shutil.copy2(fp, dst / fname)

    mapped = unmap_spark_state_dict(model.state_dict(), model.config)
    save_file(mapped, str(dst / "model.safetensors"))
    if metadata is not None:
        (dst / "EXPORT_METADATA.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return dst
