import torch

from spark_cpt import chat_vector
from terminus.spark import _map_spark_state_dict, spark_x26_1_7b_config

SMALL = dict(vocab_size=16, dim=8, n_layers=4, n_heads=2, n_kv_heads=1, ffn_dim=6, linear_backend="torch",
             quantize_activations=False, fp8_backward="bf16", fp8_quantizer="torch", fp8_cache_weights=False)


def spark_names(seed):
    g = torch.Generator().manual_seed(seed)
    r = lambda *shape: torch.randn(*shape, generator=g)
    state = {"model.embedding.weight": r(16, 8), "model.norm.weight": r(8)}
    for i in range(4):
        s = f"model.layers.{i}"
        state |= {f"{s}.self_attn.q_k_v_proj.weight": r(16, 8), f"{s}.self_attn.g_proj.weight": r(8, 8),
                  f"{s}.self_attn.out_proj.weight": r(8, 8), f"{s}.mlp.gate_proj.weight": r(6, 8),
                  f"{s}.mlp.up_proj.weight": r(6, 8), f"{s}.mlp.down_proj.weight": r(8, 6),
                  f"{s}.input_layernorm.weight": r(8), f"{s}.post_attention_layernorm.weight": r(8)}
    return state


def test_round_trip_to_spark_names():
    config = spark_x26_1_7b_config(**SMALL)
    original = spark_names(0)
    back = chat_vector.to_spark(_map_spark_state_dict(original, config), config)
    assert back.keys() == original.keys()
    for name, tensor in original.items():
        assert torch.equal(back[name], tensor.to(torch.bfloat16)), name


def test_merge_adds_scaled_delta_and_keeps_other_tensors():
    config = spark_x26_1_7b_config(**SMALL)
    base, post, cpt = (_map_spark_state_dict(spark_names(s), config) for s in (1, 2, 3))
    cpt["layers.0.attn.quantization_strength"] = torch.tensor(1.0)
    merged = chat_vector.merge(cpt, base, post, 0.5)
    name = "layers.1.ffn.gate_up_proj.weight"
    assert torch.allclose(merged[name], cpt[name] + 0.5 * (post[name] - base[name]))
    assert torch.equal(merged["layers.0.attn.quantization_strength"], torch.tensor(1.0))
    kept = chat_vector.merge(cpt, base, post, 1.0, skip=("tok_embeddings",))
    assert torch.equal(kept["tok_embeddings.weight"], cpt["tok_embeddings.weight"])
    rows = chat_vector.merge(cpt, base, post, 1.0, spark_rows=10)["tok_embeddings.weight"]
    delta = post["tok_embeddings.weight"] - base["tok_embeddings.weight"]
    assert torch.allclose(rows[:10], cpt["tok_embeddings.weight"][:10] + delta[:10])
    assert torch.equal(rows[10:], cpt["tok_embeddings.weight"][10:])


def test_report_cosine_signs():
    config = spark_x26_1_7b_config(**SMALL)
    base, post = (_map_spark_state_dict(spark_names(s), config) for s in (1, 2))
    undo = {k: base[k] - 0.3 * (post[k] - base[k]) for k in base}
    groups = chat_vector.report(undo, base, post)
    assert all(abs(g["cosine_drift_vs_chat_vector"] + 1) < 1e-4 for g in groups.values())
