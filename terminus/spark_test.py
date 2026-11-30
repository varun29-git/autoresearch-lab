from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as functional
from torch import nn

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from terminus.spark import (
    SPARK_X26_1_7B_PARAMETER_COUNT,
    SparkBitNetLlama,
    load_spark_x26,
    spark_x26_1_7b_config,
)


def _check_full_geometry() -> None:
    config = spark_x26_1_7b_config()
    with torch.device("meta"):
        model = SparkBitNetLlama(config)
    parameters = dict(model.named_parameters())
    assert sum(parameter.numel() for parameter in parameters.values()) == SPARK_X26_1_7B_PARAMETER_COUNT
    assert config.head_dim == 256
    assert config.fused_qkv
    assert not any(name.startswith("lm_head.") for name in parameters)
    assert parameters["tok_embeddings.weight"].shape == (131_072, 2_048)
    assert parameters["norm.weight"].shape == (2_048,)
    assert model.rotary.local.dim == 256
    assert model.rotary.local.theta == 10_000.0
    assert model.rotary.full.dim == 64
    assert model.rotary.full.theta == 5_000_000.0
    for index, layer in enumerate(model.layers):
        prefix = f"layers.{index}"
        expected = {
            f"{prefix}.attn.qkv_proj.weight": (3_072, 2_048),
            f"{prefix}.attn.g_proj.weight": (8, 2_048),
            f"{prefix}.attn.o_proj.weight": (2_048, 2_048),
            f"{prefix}.ffn.gate_up_proj.weight": (13_312, 2_048),
            f"{prefix}.ffn.down_proj.weight": (2_048, 6_656),
            f"{prefix}.attn_norm.weight": (2_048,),
            f"{prefix}.ffn_norm.weight": (2_048,),
        }
        for name, shape in expected.items():
            assert parameters[name].shape == shape, (name, parameters[name].shape, shape)
        assert layer.attn.is_global_layer == (index % 4 == 3)
        assert isinstance(layer.attn.q_norm, nn.Identity)
        assert isinstance(layer.attn.k_norm, nn.Identity)
        assert isinstance(layer.attn_out_norm, nn.Identity)
        assert isinstance(layer.ffn_out_norm, nn.Identity)
    print(f"full geometry passed: {SPARK_X26_1_7B_PARAMETER_COUNT:,} parameters, 28 layers, tied head")


def _tiny_overrides() -> dict:
    return dict(
        vocab_size=97,
        dim=64,
        n_layers=4,
        n_heads=4,
        n_kv_heads=2,
        ffn_dim=128,
        max_seq_len=32,
        local_attention_window=4,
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
        fused_pointwise=True,
        fuse_projections=True,
        fused_mlp=False,
        fused_qkv=True,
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


def _save_sharded_checkpoint(state, directory: str) -> None:
    from safetensors.torch import save_file

    weight_map = {}
    items = sorted(state.items())
    shards = (items[: len(items) // 2], items[len(items) // 2 :])
    for index, shard in enumerate(shards, 1):
        filename = f"model-{index:05d}-of-00002.safetensors"
        save_file(dict(shard), str(Path(directory) / filename))
        weight_map.update({name: filename for name, _ in shard})
    (Path(directory) / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))


def _hf_comparison(input_ids, targets, head_dim=16, reference=None) -> bool:
    try:
        import transformers
        from transformers import AutoConfig
        from transformers.dynamic_module_utils import get_class_from_dynamic_module
    except (ImportError, AttributeError) as exc:
        print(f"HuggingFace comparison skipped: {exc}")
        return False

    reference = reference or os.environ.get("SPARK_REFERENCE_PATH", "XHToken/Spark-X2.6-1.7B-Base")
    local_only = os.environ.get("SPARK_REFERENCE_LOCAL_ONLY", "0").lower() in {"1", "true", "yes"}
    overrides = dict(
        vocab_size=97,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=head_dim,
        max_position_embeddings=32,
        rms_norm_eps=1e-6,
        tie_word_embeddings=True,
        attention_bias=False,
        attention_dropout=0.0,
        mlp_bias=False,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        hidden_act="gelu",
        headwise_attn_output_gate=True,
        gate_attn_act_mode="sigmoid",
        sliding_window=4,
        layer_types=["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
        rope_parameters={
            "sliding_attention": {"partial_rotary_factor": 1.0, "rope_theta": 10_000},
            "full_attention": {"partial_rotary_factor": 0.25, "rope_theta": 5_000_000},
        },
    )
    try:
        hf_config = AutoConfig.from_pretrained(
            reference, trust_remote_code=True, local_files_only=local_only, **overrides
        )
        model_class = get_class_from_dynamic_module(
            "modeling_spark.Spark2_5ForCausalLM", reference, local_files_only=local_only
        )
        if int(transformers.__version__.split(".")[0]) >= 5:
            class CompatibleSpark(model_class):
                _tied_weights_keys = {"lm_head.weight": "model.embedding.weight"}

            model_class = CompatibleSpark
        hf_model = model_class(hf_config).float().eval()
    except Exception as exc:
        print(f"HuggingFace comparison skipped: {type(exc).__name__}: {exc}")
        return False

    state = dict(hf_model.state_dict())
    state.pop("lm_head.weight", None)
    state = {name: tensor.contiguous() for name, tensor in state.items()}
    with tempfile.TemporaryDirectory() as directory:
        _save_sharded_checkpoint(state, directory)
        wide = {} if head_dim * 4 == 64 else {"attention_head_dim": head_dim}
        model = load_spark_x26(directory, dtype=torch.float32, **_tiny_overrides(), **wide)
    logits, loss = _check_outputs(model, input_ids, targets)
    with torch.no_grad():
        hf_output = hf_model(input_ids, labels=input_ids, use_cache=False)
    torch.testing.assert_close(logits, hf_output.logits, rtol=1e-4, atol=1e-3)
    torch.testing.assert_close(loss, hf_output.loss, rtol=1e-4, atol=1e-3)
    print(
        "HuggingFace comparison passed: "
        f"max logits diff={(logits - hf_output.logits).abs().max().item():.3g}, "
        f"loss diff={abs(loss.item() - hf_output.loss.item()):.3g} (head_dim {head_dim})"
    )
    return True


def main() -> None:
    torch.manual_seed(1234)
    _check_full_geometry()
    input_ids = torch.randint(1, 97, (2, 7), dtype=torch.long)
    targets = torch.full_like(input_ids, -100)
    targets[:, :-1] = input_ids[:, 1:]
    if not _hf_comparison(input_ids, targets):
        print("running standalone smoke test")
        model = SparkBitNetLlama(spark_x26_1_7b_config(**_tiny_overrides())).float()
        _check_outputs(model, input_ids, targets)
    # Spark-X2.6-4B shape: query width (heads x head_dim) wider than the residual width.
    reference = os.environ.get("SPARK_WIDE_REFERENCE_PATH", "XHToken/Spark-X2.6-4B")
    if not _hf_comparison(input_ids, targets, head_dim=32, reference=reference):
        model = SparkBitNetLlama(spark_x26_1_7b_config(**_tiny_overrides(), attention_head_dim=32)).float()
        _check_outputs(model, input_ids, targets)
    print("standalone forward and independent cross-entropy passed")


if __name__ == "__main__":
    main()
