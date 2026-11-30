from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as functional
from torch import nn

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from terminus.model import BitNetLlama
from terminus.qwen3 import (
    QWEN3_1_7B_PARAMETER_COUNT,
    load_qwen3_1_7b,
    qwen3_1_7b_config,
)


def _check_full_geometry() -> None:
    config = qwen3_1_7b_config()
    with torch.device("meta"):
        model = BitNetLlama(config)
    parameters = dict(model.named_parameters())
    assert sum(parameter.numel() for parameter in parameters.values()) == QWEN3_1_7B_PARAMETER_COUNT
    assert config.head_dim == 128
    assert not any(name.startswith("lm_head.") for name in parameters)
    assert parameters["tok_embeddings.weight"].shape == (151_936, 2_048)
    assert parameters["norm.weight"].shape == (2_048,)
    for index, layer in enumerate(model.layers):
        prefix = f"layers.{index}"
        expected = {
            f"{prefix}.attn.qkv_proj.weight": (4_096, 2_048),
            f"{prefix}.attn.o_proj.weight": (2_048, 2_048),
            f"{prefix}.attn.q_norm.weight": (128,),
            f"{prefix}.attn.k_norm.weight": (128,),
            f"{prefix}.ffn.gate_up_proj.weight": (12_288, 2_048),
            f"{prefix}.ffn.down_proj.weight": (2_048, 6_144),
            f"{prefix}.attn_norm.weight": (2_048,),
            f"{prefix}.ffn_norm.weight": (2_048,),
        }
        for name, shape in expected.items():
            assert parameters[name].shape == shape, (name, parameters[name].shape, shape)
        assert layer.attn.is_global_layer
        assert isinstance(layer.attn_out_norm, nn.Identity)
        assert isinstance(layer.ffn_out_norm, nn.Identity)
    print(f"full geometry passed: {QWEN3_1_7B_PARAMETER_COUNT:,} parameters, 28 layers, tied head")


def _tiny_overrides() -> dict:
    return dict(
        vocab_size=97,
        dim=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        ffn_dim=128,
        max_seq_len=32,
        local_attention_window=32,
        pad_token_id=0,
        attention_backend="sdpa_reference",
        residual_dtype="fp32",
        loss_backend="checkpoint",
        loss_chunk_size=16,
        quantize_activations=False,
        weight_scale_layout="rowwise",
        linear_backend="torch",
        fp8_backward="bf16",
        fp8_quantizer="torch",
        fp8_cache_weights=False,
        fused_pointwise=False,
        fuse_projections=True,
        fused_mlp=False,
        fused_qkv=False,
    )


def _check_outputs(model, input_ids, targets) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    with torch.no_grad():
        output = model(input_ids, targets=targets)
    logits, loss = output["logits"], output["loss"]
    assert logits.shape == (*input_ids.shape, model.config.vocab_size)
    assert torch.isfinite(logits).all()
    assert torch.isfinite(loss)
    expected = functional.cross_entropy(
        logits.reshape(-1, model.config.vocab_size).float(),
        targets.reshape(-1),
        ignore_index=-100,
    )
    torch.testing.assert_close(loss, expected, rtol=1e-6, atol=1e-6)
    return logits, loss


def _hf_comparison(input_ids, targets) -> bool:
    try:
        from safetensors.torch import save_file
        from transformers import Qwen3Config, Qwen3ForCausalLM
    except (ImportError, AttributeError):
        return False

    hf_config = Qwen3Config(
        vocab_size=97,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=32,
        rope_theta=1_000_000.0,
        rms_norm_eps=1e-6,
        tie_word_embeddings=True,
        attention_dropout=0.0,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    try:
        hf_model = Qwen3ForCausalLM(hf_config).float().eval()
    except (ImportError, RuntimeError) as exc:
        if "torch" not in str(exc).lower():
            raise
        print(f"HuggingFace comparison skipped: {exc}")
        return False

    state = dict(hf_model.state_dict())
    state.pop("lm_head.weight", None)
    with tempfile.TemporaryDirectory() as directory:
        checkpoint = Path(directory) / "model.safetensors"
        save_file(state, str(checkpoint))
        model = load_qwen3_1_7b(checkpoint, dtype=torch.float32, **_tiny_overrides())
    logits, loss = _check_outputs(model, input_ids, targets)
    with torch.no_grad():
        hf_output = hf_model(input_ids, labels=input_ids)
    torch.testing.assert_close(logits, hf_output.logits, rtol=1e-4, atol=1e-3)
    torch.testing.assert_close(loss, hf_output.loss, rtol=1e-4, atol=1e-3)
    print(
        "HuggingFace comparison passed: "
        f"max logits diff={(logits - hf_output.logits).abs().max().item():.3g}, "
        f"loss diff={abs(loss.item() - hf_output.loss.item()):.3g}"
    )
    return True


def main() -> None:
    torch.manual_seed(1234)
    _check_full_geometry()
    input_ids = torch.randint(1, 97, (2, 7), dtype=torch.long)
    targets = torch.full_like(input_ids, -100)
    targets[:, :-1] = input_ids[:, 1:]
    if not _hf_comparison(input_ids, targets):
        print("HuggingFace comparison skipped; running standalone smoke test")
        model = BitNetLlama(qwen3_1_7b_config(**_tiny_overrides())).float()
        _check_outputs(model, input_ids, targets)
    print("standalone forward and independent cross-entropy passed")


if __name__ == "__main__":
    main()
