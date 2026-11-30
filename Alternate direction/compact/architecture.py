"""Exact physical-tensor inventories derived from the pinned candidate registry."""

from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Dict, List, Mapping, Optional, Tuple

from .candidates import Candidate
from .checkpoints import SafetensorsFile, TensorInfo


class ArchitectureAuditError(ValueError):
    pass


@dataclass(frozen=True)
class ExpectedTensor:
    shape: Tuple[int, ...]
    group: str
    role: str
    layer: Optional[int] = None


def expected_tensors(candidate: Candidate) -> Dict[str, ExpectedTensor]:
    hidden = candidate.hidden_size
    ffn = candidate.intermediate_size
    expected = {
        candidate.embedding_name: ExpectedTensor((candidate.vocab_size, hidden), "embedding", "input_embedding")
    }
    if not candidate.tie_word_embeddings:
        expected[candidate.output_head_name] = ExpectedTensor(
            (candidate.vocab_size, hidden), "output_head", "output_head"
        )
    for layer in range(candidate.num_hidden_layers):
        prefix = f"model.layers.{layer}"
        expected[f"{prefix}.input_layernorm.weight"] = ExpectedTensor((hidden,), "normalization", "input_rms_norm", layer)
        expected[f"{prefix}.post_attention_layernorm.weight"] = ExpectedTensor(
            (hidden,), "normalization", "post_attention_rms_norm", layer
        )
        attention = f"{prefix}.self_attn"
        if candidate.fused_qkv:
            expected[f"{attention}.q_k_v_proj.weight"] = ExpectedTensor(
                (candidate.fused_qkv_size, hidden), "attention", "fused_qkv_projection", layer
            )
            expected[f"{attention}.g_proj.weight"] = ExpectedTensor(
                (candidate.num_attention_heads, hidden), "attention", "headwise_output_gate", layer
            )
        else:
            for projection, size in (("q", candidate.q_size), ("k", candidate.kv_size), ("v", candidate.kv_size)):
                expected[f"{attention}.{projection}_proj.weight"] = ExpectedTensor(
                    (size, hidden), "attention", f"{projection}_projection", layer
                )
        expected[f"{attention}.{candidate.output_projection_name}"] = ExpectedTensor(
            (hidden, candidate.q_size), "attention", "attention_output_projection", layer
        )
        if candidate.qk_rms_norm:
            expected[f"{attention}.q_norm.weight"] = ExpectedTensor(
                (candidate.head_dim,), "normalization", "query_rms_norm", layer
            )
            expected[f"{attention}.k_norm.weight"] = ExpectedTensor(
                (candidate.head_dim,), "normalization", "key_rms_norm", layer
            )
        for projection, shape, role in (
            ("gate_proj", (ffn, hidden), "mlp_gate_projection"),
            ("up_proj", (ffn, hidden), "mlp_up_projection"),
            ("down_proj", (hidden, ffn), "mlp_down_projection"),
        ):
            expected[f"{prefix}.mlp.{projection}.weight"] = ExpectedTensor(shape, "mlp", role, layer)
    expected["model.norm.weight"] = ExpectedTensor((hidden,), "normalization", "final_rms_norm")
    return expected


def candidate_facts(candidate: Candidate) -> dict:
    facts = asdict(candidate)
    facts["checkpoint_filenames"] = list(candidate.checkpoint_filenames)
    facts["global_layer_indices"] = list(candidate.global_layer_indices)
    facts["q_size"] = candidate.q_size
    facts["kv_size"] = candidate.kv_size
    facts["fused_qkv_size"] = candidate.fused_qkv_size
    facts["activation_description"] = "GEGLU (GELU-gated MLP)" if candidate.hidden_act == "gelu" else "SwiGLU"
    return facts


def validate_config(candidate: Candidate, config: Mapping[str, object]) -> None:
    expected = {
        "architectures": [candidate.architecture],
        "num_hidden_layers": candidate.num_hidden_layers,
        "hidden_size": candidate.hidden_size,
        "num_attention_heads": candidate.num_attention_heads,
        "num_key_value_heads": candidate.num_key_value_heads,
        "head_dim": candidate.head_dim,
        "intermediate_size": candidate.intermediate_size,
        "vocab_size": candidate.vocab_size,
        "tie_word_embeddings": candidate.tie_word_embeddings,
        "hidden_act": candidate.hidden_act,
    }
    mismatches = [f"{key}: expected {value!r}, got {config.get(key)!r}" for key, value in expected.items() if config.get(key) != value]
    dtype = config.get("torch_dtype", config.get("dtype"))
    expected_config_dtype = "bfloat16" if candidate.dtype == "BF16" else candidate.dtype.lower()
    if dtype != expected_config_dtype:
        mismatches.append(f"dtype: expected {expected_config_dtype!r}, got {dtype!r}")
    if candidate.candidate_id == "B":
        layer_types = ["full_attention" if index in candidate.global_layer_indices else "sliding_attention" for index in range(candidate.num_hidden_layers)]
        if config.get("layer_types") != layer_types:
            mismatches.append("layer_types do not match the seven pinned global layers and 21 local layers")
        if config.get("sliding_window") != candidate.sliding_window:
            mismatches.append(f"sliding_window: expected {candidate.sliding_window}, got {config.get('sliding_window')!r}")
        if config.get("headwise_attn_output_gate") is not True:
            mismatches.append("headwise_attn_output_gate must be true")
    if mismatches:
        raise ArchitectureAuditError(f"{candidate.candidate_id} config mismatch: " + "; ".join(mismatches))


def architecture_inventory(candidate: Candidate, shards: Mapping[str, SafetensorsFile]) -> dict:
    expected = expected_tensors(candidate)
    expected_shards = set(candidate.checkpoint_filenames)
    actual_shards = set(shards)
    if actual_shards != expected_shards:
        raise ArchitectureAuditError(
            f"{candidate.candidate_id} shard mismatch: missing={sorted(expected_shards - actual_shards)}, "
            f"unexpected={sorted(actual_shards - expected_shards)}"
        )
    actual: Dict[str, Tuple[str, TensorInfo]] = {}
    duplicates = []
    for shard_name in candidate.checkpoint_filenames:
        for name, tensor in shards[shard_name].tensors.items():
            if name in actual:
                duplicates.append(name)
            actual[name] = (shard_name, tensor)
    missing = sorted(set(expected) - set(actual))
    unexpected = sorted(set(actual) - set(expected))
    if duplicates or missing or unexpected:
        raise ArchitectureAuditError(
            f"{candidate.candidate_id} tensor-set mismatch: duplicate={sorted(set(duplicates))}, "
            f"missing={missing}, unexpected={unexpected}"
        )
    mismatches = []
    for name, specification in expected.items():
        tensor = actual[name][1]
        if tensor.shape != specification.shape or tensor.dtype != candidate.dtype:
            mismatches.append(
                f"{name}: expected {candidate.dtype} {list(specification.shape)}, "
                f"got {tensor.dtype} {list(tensor.shape)}"
            )
    if mismatches:
        raise ArchitectureAuditError(f"{candidate.candidate_id} tensor metadata mismatch: " + "; ".join(mismatches))

    rows = []
    groups = defaultdict(lambda: {"tensor_count": 0, "parameters": 0, "storage_bytes": 0})
    for name, specification in expected.items():
        shard_name, tensor = actual[name]
        tied = candidate.tie_word_embeddings and name == candidate.embedding_name
        row = {
            "name": name,
            "shape": list(tensor.shape),
            "dtype": tensor.dtype,
            "parameter_count": tensor.param_count,
            "storage_bytes": tensor.storage_bytes,
            "shard": shard_name,
            "data_offsets": list(tensor.data_offsets),
            "file_offsets": list(tensor.file_offsets),
            "offset_semantics": "data_offsets are relative to the payload; file_offsets include the 8-byte length and JSON header",
            "group": specification.group,
            "role": specification.role,
            "layer": specification.layer,
            "tied": tied,
            "shared_with": [candidate.output_head_name] if tied else [],
            "pruning": _pruning(specification),
            "ternary": _ternary(specification),
            "sensitivity": _sensitivity(specification),
            "operations": _operations(candidate, specification),
        }
        rows.append(row)
        group = groups[specification.group]
        group["tensor_count"] += 1
        group["parameters"] += tensor.param_count
        group["storage_bytes"] += tensor.storage_bytes

    unique_total = sum(row["parameter_count"] for row in rows)
    unique_storage = sum(row["storage_bytes"] for row in rows)
    input_embedding = candidate.vocab_size * candidate.hidden_size
    output_head = input_embedding
    output_head_unique = 0 if candidate.tie_word_embeddings else output_head
    nonembedding = unique_total - input_embedding - output_head_unique
    counts = {
        "physical_tensor_count": len(rows),
        "unique_total_parameters": unique_total,
        "logical_total_parameters": unique_total + (output_head if candidate.tie_word_embeddings else 0),
        "input_embedding_parameters": input_embedding,
        "output_head_parameters": output_head,
        "output_head_unique_parameters": output_head_unique,
        "nonembedding_parameters": nonembedding,
        "unique_total_storage_bytes": unique_storage,
        "input_embedding_storage_bytes": input_embedding * 2,
        "output_head_storage_bytes": output_head_unique * 2,
        "nonembedding_storage_bytes": nonembedding * 2,
        "definitions": {
            "unique_total_parameters": "One count per physical checkpoint tensor; a tied output head adds zero unique parameters.",
            "logical_total_parameters": "Unique total plus the tied logical output head; equal to unique total for untied C.",
            "input_embedding_parameters": "vocab_size * hidden_size for the physical input embedding.",
            "output_head_parameters": "Logical output-head size, regardless of whether its storage is tied or independent.",
            "output_head_unique_parameters": "Zero for tied A/B; vocab_size * hidden_size for untied C.",
            "nonembedding_parameters": "Unique total minus input embedding and any physically independent output head; excludes both vocabulary matrices for C.",
        },
    }
    return {
        "candidate": candidate.candidate_id,
        "name": candidate.name,
        "repo_id": candidate.repo_id,
        "revision": candidate.revision,
        "architecture": candidate_facts(candidate),
        "tied_embeddings": candidate.tie_word_embeddings,
        "counts": counts,
        "groups": dict(sorted(groups.items())),
        "tensors": rows,
        "limitations": [
            "Tensor names, shapes, dtypes, offsets, and storage were audited; tensor values were not downloaded or inspected.",
            "Sensitivity is an architectural heuristic, not a measured quality, gradient, or quantization sensitivity result.",
            "Pruning and ternary eligibility describe structural feasibility only and require coupled-shape and kernel validation.",
        ],
    }


def _pruning(specification: ExpectedTensor) -> dict:
    if specification.group in {"embedding", "output_head"}:
        return {"eligible": False, "reason": "Vocabulary-axis pruning changes the tokenizer/logit contract; hidden-axis pruning must be model-wide."}
    if specification.group == "normalization":
        return {"eligible": False, "reason": "No independent matrix structure; dimensions are coupled to a pruned hidden size or head dimension."}
    return {
        "eligible": True,
        "reason": "Structured row/column pruning is possible only with matching consumer/producer and attention-head constraints.",
    }


def _ternary(specification: ExpectedTensor) -> dict:
    if specification.group == "normalization":
        return {"eligible": False, "reason": "Keep normalization scales in floating point; these are not ternary GEMM weights."}
    if specification.group == "embedding":
        return {"eligible": True, "reason": "Per-row ternary lookup is structurally possible but needs a specialized kernel and output-head coupling review."}
    return {"eligible": True, "reason": "Two-dimensional floating-point linear weights can use per-output-channel ternary quantization; quality is unmeasured."}


def _sensitivity(specification: ExpectedTensor) -> dict:
    if specification.group in {"embedding", "output_head", "normalization"}:
        level = "high"
        rationale = "Vocabulary/logit or normalization parameters often need conservative treatment."
    elif specification.role in {"fused_qkv_projection", "q_projection", "k_projection", "v_projection", "headwise_output_gate"}:
        level = "high"
        rationale = "Attention projections and gates can have coupled head/KV behavior; fused quantization errors may interact."
    elif specification.group == "mlp":
        level = "medium"
        rationale = "MLP matrices offer substantial redundancy but channel importance has not been measured."
    else:
        level = "medium"
        rationale = "Attention output compression is structurally feasible but requires measurement."
    return {"level": level, "basis": "architectural_heuristic", "measured": False, "rationale": rationale}


def _operations(candidate: Candidate, specification: ExpectedTensor) -> dict:
    role = specification.role
    if role == "input_embedding":
        forward = ["token-id embedding lookup"]
        backward = ["embedding gradient scatter-add"]
        if candidate.tie_word_embeddings:
            forward.append("tied embedding-to-logits matmul")
            backward.extend(["logits input gradient", "accumulated tied weight gradient"])
        return {"forward": forward, "backward": backward}
    if role == "output_head":
        return {"forward": ["hidden-state-to-logits matmul"], "backward": ["logits input gradient", "output weight gradient"]}
    if specification.group == "normalization":
        target = "head dimension" if candidate.head_dim and role in {"query_rms_norm", "key_rms_norm"} else "hidden states"
        return {"forward": [f"RMS normalization of {target}", "multiply by learned scale"], "backward": ["normalized input gradient", "scale reduction gradient"]}
    if role == "headwise_output_gate":
        return {
            "forward": ["hidden-state-to-head-gate linear projection", "sigmoid", "headwise attention-output gating"],
            "backward": ["gate and attention-output gradients", "sigmoid derivative", "gate weight gradient"],
        }
    if role.startswith("mlp_"):
        activation = "GELU(gate) * up" if candidate.hidden_act == "gelu" else "SiLU(gate) * up"
        return {
            "forward": [f"{role.replace('_', ' ')} matmul", activation, "MLP residual contribution"],
            "backward": ["MLP output gradient", "activation/gating derivatives", "input and weight matmul gradients"],
        }
    attention_type = "global" if specification.layer in candidate.global_layer_indices else "local" if candidate.sliding_window else "global"
    forward = ["linear projection", "RoPE", f"{attention_type} grouped-query attention"]
    if candidate.fused_qkv and role == "fused_qkv_projection":
        forward.insert(1, "split fused Q/K/V")
    if candidate.qk_rms_norm:
        forward.insert(1, "Q/K RMS normalization")
    return {
        "forward": forward,
        "backward": ["attention score/value gradients", "RoPE inverse gradient", "projection input and weight gradients"],
    }
