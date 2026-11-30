"""Exact tensor-payload arithmetic for llama.cpp TQ1_0/TQ2_0 and default exceptions."""

from __future__ import annotations

from .memory import ArchitectureSpec, architecture_tensors

TQ_FORMATS = {
    "TQ1_0": {"block_values": 256, "payload_bytes": 54, "bits_per_weight": 1.6875},
    "TQ2_0": {"block_values": 256, "payload_bytes": 66, "bits_per_weight": 2.0625},
}
Q4_K_BLOCK_BYTES = 144
Q6_K_BLOCK_BYTES = 210


def ternary_payload_bytes(parameters, columns, quantization):
    fmt = TQ_FORMATS[quantization]
    if columns % fmt["block_values"]:
        raise ValueError(f"input width {columns} requires a Q4_0/F16 fallback in llama.cpp")
    rows = parameters // columns
    return rows * (columns // fmt["block_values"]) * fmt["payload_bytes"]


def account_gguf_package(architecture: ArchitectureSpec, vocab_size, quantization,
                         *, pure=True, tokenizer_bytes=0, container_bytes=0):
    """Estimate tensor payloads; actual GGUF bytes must be measured after conversion."""
    if quantization not in TQ_FORMATS:
        raise ValueError("quantization must be TQ1_0 or TQ2_0")
    if min(tokenizer_bytes, container_bytes) < 0:
        raise ValueError("metadata sizes cannot be negative")
    rows = []
    fallback = []
    for tensor in architecture_tensors(architecture, vocab_size):
        shape = tensor.shape
        quantized = tensor.quantized
        if tensor.name.endswith(".unclassified_nonembedding"):
            shape = (architecture.q_heads, architecture.hidden)
            quantized = True
        entry = {"name": tensor.name, "kind": tensor.kind, "parameters": tensor.parameters}
        if not quantized:
            entry.update(type="F16", bytes=tensor.parameters * 2)
        elif shape[1] % 256:
            entry.update(type="Q4_0_fallback", bytes=tensor.parameters // 2 + tensor.parameters // 16)
            fallback.append(tensor.name)
        elif not pure and tensor.kind == "embedding":
            blocks = shape[0] * shape[1] // 256
            if architecture.tied_embeddings or tensor.name == "embedding.output_head":
                entry.update(type="Q6_K_default_output", bytes=blocks * Q6_K_BLOCK_BYTES)
            else:
                entry.update(type="Q4_K_default_untied_embedding", bytes=blocks * Q4_K_BLOCK_BYTES)
        else:
            entry.update(type=quantization,
                         bytes=ternary_payload_bytes(tensor.parameters, shape[1], quantization))
        rows.append(entry)
    tensor_bytes = sum(row["bytes"] for row in rows)
    total = tensor_bytes + tokenizer_bytes + container_bytes
    by_type = {}
    for row in rows:
        by_type[row["type"]] = by_type.get(row["type"], 0) + row["bytes"]
    return {
        "architecture": architecture.key,
        "vocab_size": vocab_size,
        "quantization": quantization,
        "pure": pure,
        "tensor_payload_bytes": tensor_bytes,
        "tokenizer_bytes": tokenizer_bytes,
        "container_bytes_estimate": container_bytes,
        "estimated_package_bytes": total,
        "estimated_package_MB_decimal": total / 1_000_000,
        "estimated_package_MiB": total / 1024 ** 2,
        "under_400MB_decimal_estimate": total < 400_000_000,
        "under_400MiB_estimate": total < 400 * 1024 ** 2,
        "fallback_tensors": fallback,
        "bytes_by_type": by_type,
        "tensors": rows,
        "evidence": "exact tensor-block arithmetic plus estimated container bytes; not a converted artifact measurement",
    }


def build_gguf_budget(architectures, tokenizer_bytes):
    scenarios = [("original", None), ("65536", 65536), ("98304", 98304), ("131072", 131072)]
    report = []
    for key in ("A", "B", "C"):
        architecture = architectures[key]
        for label, vocab in scenarios:
            actual_vocab = architecture.original_vocab if vocab is None else vocab
            for quantization in TQ_FORMATS:
                for pure in (False, True):
                    report.append(account_gguf_package(
                        architecture, actual_vocab, quantization, pure=pure,
                        tokenizer_bytes=tokenizer_bytes[key]))
    return {
        "format_facts": TQ_FORMATS,
        "default_exception_rules": {
            "tied_embedding_and_output": "Q6_K unless --pure or explicit output type",
            "untied_embedding": "Q4_K unless explicit token-embedding type",
            "untied_output_head": "Q6_K unless --pure or explicit output type",
            "one_dimensional_tensors": "F16",
            "incompatible_width": "Q4_0 or F16 fallback",
        },
        "limitations": [
            "GGUF metadata/container size is not included in these estimates.",
            "No artifact was converted and no numerical quality or device speed was measured.",
            "Default-mixture arithmetic assumes the pinned b10829 tensor-type policy.",
        ],
        "scenarios": report,
    }
