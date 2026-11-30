"""Exact parameter/KV formulas and configurable native 2-bit package accounting.

Serialized sizes are estimates for the format described in the report, not a
claim about an existing runtime. Resident RAM and peak workspace are separate
configurable estimates; weight size alone never establishes a memory-fit claim.
"""

from dataclasses import asdict, dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple


MIB = 1024 ** 2
GIB = 1024 ** 3
SCALE_DTYPE_SIZES = {"float16": 2, "bfloat16": 2, "float32": 4}
HIGH_PRECISION_DTYPE_SIZES = {"float16": 2, "bfloat16": 2, "float32": 4}


@dataclass(frozen=True)
class ArchitectureSpec:
    key: str
    name: str
    layers: int
    hidden: int
    q_heads: int
    kv_heads: int
    head_dim: int
    original_vocab: int
    tied_embeddings: bool
    original_total_parameters: int
    nonembedding_parameters: int
    intermediate: int
    local_layers: int = 0
    local_window: int = 512
    global_layers: int = 0
    qk_norm: bool = False
    unclassified_high_precision_per_layer: int = 0

    def __post_init__(self):
        if self.global_layers == 0:
            object.__setattr__(self, "global_layers", self.layers - self.local_layers)
        if self.local_layers + self.global_layers != self.layers:
            raise ValueError("local and global layer counts must sum to layers")

    @property
    def q_width(self) -> int:
        return self.q_heads * self.head_dim

    @property
    def kv_width(self) -> int:
        return self.kv_heads * self.head_dim

    @property
    def embedding_matrices(self) -> int:
        return 1 if self.tied_embeddings else 2


ARCHITECTURES = {
    "A": ArchitectureSpec(
        key="A",
        name="Qwen",
        layers=28,
        hidden=2048,
        q_heads=16,
        kv_heads=8,
        head_dim=128,
        original_vocab=151936,
        tied_embeddings=True,
        original_total_parameters=1720574976,
        nonembedding_parameters=1409410048,
        intermediate=6144,
        qk_norm=True,
    ),
    "B": ArchitectureSpec(
        key="B",
        name="Spark",
        layers=28,
        hidden=2048,
        q_heads=8,
        kv_heads=2,
        head_dim=256,
        original_vocab=131072,
        tied_embeddings=True,
        original_total_parameters=1707657216,
        nonembedding_parameters=1439221760,
        intermediate=6656,
        local_layers=21,
        local_window=512,
        global_layers=7,
        unclassified_high_precision_per_layer=16384,
    ),
    "C": ArchitectureSpec(
        key="C",
        name="MiniCPM",
        layers=42,
        hidden=2048,
        q_heads=16,
        kv_heads=2,
        head_dim=128,
        original_vocab=130560,
        tied_embeddings=False,
        original_total_parameters=2516756480,
        nonembedding_parameters=1981982720,
        intermediate=6144,
    ),
}


@dataclass(frozen=True)
class TensorSpec:
    name: str
    shape: Tuple[int, ...]
    kind: str
    quantized: bool = True

    @property
    def parameters(self) -> int:
        result = 1
        for dimension in self.shape:
            result *= dimension
        return result


def architecture_tensors(
    architecture: ArchitectureSpec, vocab_size: Optional[int] = None
) -> List[TensorSpec]:
    """Expand matrices and high-precision exceptions without double-counting ties."""

    vocab = architecture.original_vocab if vocab_size is None else int(vocab_size)
    if vocab <= 0:
        raise ValueError("vocab_size must be positive")
    h = architecture.hidden
    q = architecture.q_width
    kv = architecture.kv_width
    intermediate = architecture.intermediate
    tensors = [TensorSpec("embedding.input", (vocab, h), "embedding")]
    if not architecture.tied_embeddings:
        tensors.append(TensorSpec("embedding.output_head", (vocab, h), "embedding"))

    for layer in range(architecture.layers):
        prefix = "layer_{:02d}".format(layer)
        tensors.extend(
            [
                TensorSpec(prefix + ".attention.q_proj", (q, h), "attention"),
                TensorSpec(prefix + ".attention.k_proj", (kv, h), "attention"),
                TensorSpec(prefix + ".attention.v_proj", (kv, h), "attention"),
                TensorSpec(prefix + ".attention.o_proj", (h, q), "attention"),
                TensorSpec(prefix + ".mlp.gate_proj", (intermediate, h), "mlp"),
                TensorSpec(prefix + ".mlp.up_proj", (intermediate, h), "mlp"),
                TensorSpec(prefix + ".mlp.down_proj", (h, intermediate), "mlp"),
                TensorSpec(prefix + ".input_layernorm", (h,), "norm", False),
                TensorSpec(prefix + ".post_attention_layernorm", (h,), "norm", False),
            ]
        )
        if architecture.qk_norm:
            tensors.extend(
                [
                    TensorSpec(prefix + ".attention.q_norm", (architecture.head_dim,), "norm", False),
                    TensorSpec(prefix + ".attention.k_norm", (architecture.head_dim,), "norm", False),
                ]
            )
        if architecture.unclassified_high_precision_per_layer:
            tensors.append(
                TensorSpec(
                    prefix + ".unclassified_nonembedding",
                    (architecture.unclassified_high_precision_per_layer,),
                    "high_precision_exception",
                    False,
                )
            )
    tensors.append(TensorSpec("final_norm", (h,), "norm", False))

    expected = architecture.nonembedding_parameters + architecture.embedding_matrices * vocab * h
    actual = sum(tensor.parameters for tensor in tensors)
    if actual != expected:
        raise AssertionError("tensor expansion does not match fixed architecture count")
    return tensors


def _dtype_size(dtype: str, sizes: Mapping[str, int]) -> int:
    if dtype not in sizes:
        raise ValueError("unsupported dtype: " + dtype)
    return sizes[dtype]


def account_tensor(
    tensor: TensorSpec,
    block_size: int = 64,
    scale_dtype: str = "float32",
    high_precision_dtype: str = "bfloat16",
    tensor_header_bytes: int = 0,
) -> Dict[str, object]:
    """Account for one tensor, including final-block and header overhead."""

    if block_size <= 0 or block_size % 4:
        raise ValueError("block_size must be positive and divisible by four")
    if tensor_header_bytes < 0:
        raise ValueError("tensor_header_bytes cannot be negative")
    scale_size = _dtype_size(scale_dtype, SCALE_DTYPE_SIZES)
    high_precision_size = _dtype_size(high_precision_dtype, HIGH_PRECISION_DTYPE_SIZES)
    parameters = tensor.parameters
    raw_theoretical_bytes = (parameters + 3) // 4

    if tensor.quantized:
        if len(tensor.shape) != 2:
            raise ValueError("quantized tensors must be matrices")
        rows, columns = tensor.shape
        blocks_per_row = (columns + block_size - 1) // block_size
        scale_count = rows * blocks_per_row
        padded_values = scale_count * block_size
        packed_bytes = scale_count * (block_size // 4)
        scale_bytes = scale_count * scale_size
        high_precision_bytes = 0
    else:
        blocks_per_row = 0
        scale_count = 0
        padded_values = parameters
        packed_bytes = 0
        scale_bytes = 0
        high_precision_bytes = parameters * high_precision_size

    actual = packed_bytes + scale_bytes + high_precision_bytes + tensor_header_bytes
    return {
        "name": tensor.name,
        "kind": tensor.kind,
        "shape": list(tensor.shape),
        "quantized_2bit": tensor.quantized,
        "parameters": parameters,
        "block_size": block_size if tensor.quantized else None,
        "blocks_per_row": blocks_per_row,
        "scale_count": scale_count,
        "scale_dtype": scale_dtype if tensor.quantized else None,
        "scale_dtype_bytes": scale_size if tensor.quantized else None,
        "padded_values": padded_values,
        "padding_values": padded_values - parameters,
        "raw_theoretical_2bit_bytes": raw_theoretical_bytes,
        "packed_2bit_payload_bytes": packed_bytes,
        "scale_bytes": scale_bytes,
        "high_precision_dtype": None if tensor.quantized else high_precision_dtype,
        "high_precision_bytes": high_precision_bytes,
        "tensor_header_bytes": tensor_header_bytes,
        "actual_serialized_estimate_bytes": actual,
    }


def byte_threshold_check(
    weight_bytes: int, total_bytes: int, threshold_bytes: int
) -> Dict[str, object]:
    """Use a strict threshold and distinguish weights/package from total memory."""

    if min(weight_bytes, total_bytes, threshold_bytes) < 0:
        raise ValueError("byte counts cannot be negative")
    return {
        "threshold_bytes": int(threshold_bytes),
        "weight_or_package_bytes": int(weight_bytes),
        "total_bytes": int(total_bytes),
        "weight_or_package_under_threshold": bool(weight_bytes < threshold_bytes),
        "total_under_threshold": bool(total_bytes < threshold_bytes),
        "threshold_is_strict": True,
        "is_device_fit_claim": False,
    }


def account_package(
    architecture: ArchitectureSpec,
    vocab_size: Optional[int] = None,
    block_size: int = 64,
    scale_dtype: str = "float32",
    high_precision_dtype: str = "bfloat16",
    tokenizer_bytes: int = 0,
    tensor_header_bytes: int = 0,
    container_header_bytes: int = 0,
) -> Dict[str, object]:
    """Return raw theoretical and actual native-package estimates by component."""

    vocab = architecture.original_vocab if vocab_size is None else int(vocab_size)
    if min(tokenizer_bytes, container_header_bytes) < 0:
        raise ValueError("tokenizer and container byte counts cannot be negative")
    tensors = [
        account_tensor(
            tensor,
            block_size=block_size,
            scale_dtype=scale_dtype,
            high_precision_dtype=high_precision_dtype,
            tensor_header_bytes=tensor_header_bytes,
        )
        for tensor in architecture_tensors(architecture, vocab)
    ]
    total_parameters = sum(int(tensor["parameters"]) for tensor in tensors)
    quantized_parameters = sum(
        int(tensor["parameters"]) for tensor in tensors if tensor["quantized_2bit"]
    )
    high_precision_parameters = total_parameters - quantized_parameters
    packed_bytes = sum(int(tensor["packed_2bit_payload_bytes"]) for tensor in tensors)
    scale_bytes = sum(int(tensor["scale_bytes"]) for tensor in tensors)
    high_precision_bytes = sum(int(tensor["high_precision_bytes"]) for tensor in tensors)
    padding_values = sum(int(tensor["padding_values"]) for tensor in tensors)
    raw_theoretical_bytes = (total_parameters + 3) // 4
    actual_weights = (
        packed_bytes
        + scale_bytes
        + high_precision_bytes
        + tensor_header_bytes * len(tensors)
        + container_header_bytes
    )
    package_total = actual_weights + tokenizer_bytes
    expected_original = architecture.original_total_parameters
    if vocab_size is None and total_parameters != expected_original:
        raise AssertionError("original parameter count mismatch")

    return {
        "architecture": architecture.key,
        "vocab_size": vocab,
        "total_parameters": total_parameters,
        "quantized_2bit_parameters": quantized_parameters,
        "high_precision_exception_parameters": high_precision_parameters,
        "raw_theoretical_weights": {
            "bits_per_parameter": 2,
            "bytes": raw_theoretical_bytes,
            "mib": raw_theoretical_bytes / MIB,
            "includes_scales_exceptions_or_tokenizer": False,
        },
        "actual_serialized_weight_estimate_bytes": actual_weights,
        "actual_serialized_weight_estimate_mib": actual_weights / MIB,
        "total_serialized_package_bytes": package_total,
        "total_serialized_package_mib": package_total / MIB,
        "components": {
            "packed_2bit_payload_bytes": packed_bytes,
            "block_padding_values": padding_values,
            "block_padding_bits": padding_values * 2,
            "block_padding_byte_equivalent": padding_values / 4,
            "packed_payload_over_sum_tensor_raw_2bit_bytes": packed_bytes - sum(
                int(tensor["raw_theoretical_2bit_bytes"])
                for tensor in tensors
                if tensor["quantized_2bit"]
            ),
            "scale_dtype": scale_dtype,
            "scale_dtype_bytes": _dtype_size(scale_dtype, SCALE_DTYPE_SIZES),
            "scale_block_size": block_size,
            "scale_count": sum(int(tensor["scale_count"]) for tensor in tensors),
            "scale_bytes": scale_bytes,
            "high_precision_dtype": high_precision_dtype,
            "high_precision_bytes": high_precision_bytes,
            "tensor_header_bytes": tensor_header_bytes * len(tensors),
            "container_header_bytes": container_header_bytes,
            "tokenizer_bytes": tokenizer_bytes,
        },
        "package_thresholds": {
            "400MiB": byte_threshold_check(actual_weights, package_total, 400 * MIB),
            "4GiB": byte_threshold_check(actual_weights, package_total, 4 * GIB),
        },
        "tensors": tensors,
    }


def kv_cache_bytes(
    architecture: ArchitectureSpec, context_tokens: int, batch_size: int = 1
) -> int:
    """Exact BF16 K+V bytes, including Spark's 512-token local-layer cap."""

    if context_tokens < 0 or batch_size <= 0:
        raise ValueError("context must be nonnegative and batch_size positive")
    local_tokens = architecture.local_layers * min(context_tokens, architecture.local_window)
    global_tokens = architecture.global_layers * context_tokens
    bytes_per_layer_token = 2 * 2 * architecture.kv_heads * architecture.head_dim
    return batch_size * bytes_per_layer_token * (local_tokens + global_tokens)


def kv_growth(
    architecture: ArchitectureSpec,
    realistic_context: int = 2048,
    batch_size: int = 1,
) -> List[Dict[str, object]]:
    contexts = [(512, "512"), (4096, "4096"), (8192, "8192"), (realistic_context, "realistic")]
    growth = []
    for context, label in contexts:
        local_layer_tokens = architecture.local_layers * min(context, architecture.local_window)
        global_layer_tokens = architecture.global_layers * context
        growth.append(
            {
                "label": label,
                "context_tokens": context,
                "batch_size": batch_size,
                "kv_dtype": "bfloat16",
                "local_layer_tokens": local_layer_tokens,
                "global_layer_tokens": global_layer_tokens,
                "bytes_per_layer_token_per_sequence": 4 * architecture.kv_heads * architecture.head_dim,
                "kv_cache_bytes": kv_cache_bytes(architecture, context, batch_size),
                "kv_cache_mib": kv_cache_bytes(architecture, context, batch_size) / MIB,
                "all_layers_full_context_bytes_per_token": (
                    batch_size * 4 * architecture.layers * architecture.kv_heads * architecture.head_dim
                ),
            }
        )
    return growth


def build_memory_budget(
    block_size: int = 64,
    scale_dtype: str = "float32",
    high_precision_dtype: str = "bfloat16",
    tokenizer_bytes: Optional[Mapping[str, int]] = None,
    tensor_header_bytes: int = 0,
    container_header_bytes: int = 0,
    resident_runtime_overhead_bytes: int = 0,
    peak_workspace_bytes: int = 0,
    realistic_context: int = 2048,
    batch_size: int = 1,
) -> Dict[str, object]:
    """Build all architecture/vocabulary scenarios and separate memory estimates."""

    if min(resident_runtime_overhead_bytes, peak_workspace_bytes) < 0:
        raise ValueError("memory estimates cannot be negative")
    tokenizer = dict(tokenizer_bytes or {})
    scenarios = [("original", None), ("65536", 65536), ("98304", 98304), ("131072", 131072)]
    architecture_reports = []
    for key in ("A", "B", "C"):
        architecture = ARCHITECTURES[key]
        growth = kv_growth(architecture, realistic_context, batch_size)
        vocab_reports = []
        for label, vocab in scenarios:
            package = account_package(
                architecture,
                vocab_size=vocab,
                block_size=block_size,
                scale_dtype=scale_dtype,
                high_precision_dtype=high_precision_dtype,
                tokenizer_bytes=int(tokenizer.get(key, 0)),
                tensor_header_bytes=tensor_header_bytes,
                container_header_bytes=container_header_bytes,
            )
            resident = package["total_serialized_package_bytes"] + resident_runtime_overhead_bytes
            memory_by_context = []
            for kv in growth:
                peak_total = resident + int(kv["kv_cache_bytes"]) + peak_workspace_bytes
                memory_by_context.append(
                    {
                        "label": kv["label"],
                        "context_tokens": kv["context_tokens"],
                        "kv_cache_bytes": kv["kv_cache_bytes"],
                        "resident_ram_estimate_bytes": resident,
                        "peak_workspace_estimate_bytes": peak_workspace_bytes,
                        "peak_total_estimate_bytes": peak_total,
                        "planning_thresholds": {
                            "400MiB": byte_threshold_check(
                                package["total_serialized_package_bytes"], peak_total, 400 * MIB
                            ),
                            "4GiB": byte_threshold_check(
                                package["total_serialized_package_bytes"], peak_total, 4 * GIB
                            ),
                        },
                    }
                )
            vocab_reports.append(
                {
                    "vocab_label": label,
                    "vocab_size": package["vocab_size"],
                    "embedding_parameters": architecture.embedding_matrices * package["vocab_size"] * architecture.hidden,
                    "package": package,
                    "memory_by_context": memory_by_context,
                }
            )
        architecture_reports.append(
            {
                "facts": asdict(architecture),
                "kv_growth_original_vocab": growth,
                "vocabulary_scenarios": vocab_reports,
            }
        )

    report = {
        "scope": "architecture/package arithmetic only; no measured runtime fit or model-quality claim",
        "assumptions": {
            "quantization": "native 2-bit matrices, fixed per-row blocks, one scale per block",
            "block_size": block_size,
            "scale_dtype": scale_dtype,
            "high_precision_exception_dtype": high_precision_dtype,
            "tensor_header_bytes_each": tensor_header_bytes,
            "container_header_bytes": container_header_bytes,
            "tokenizer_bytes_by_architecture": {key: int(tokenizer.get(key, 0)) for key in ("A", "B", "C")},
            "resident_runtime_overhead_bytes": resident_runtime_overhead_bytes,
            "peak_workspace_bytes": peak_workspace_bytes,
            "batch_size": batch_size,
            "realistic_context_tokens": realistic_context,
            "vocab_comparison": [65536, 98304, 131072],
            "128K_means": 131072,
            "kv_rule": "2 (K,V) * 2 BF16 bytes * KV heads * head dim * stored layer tokens * batch",
            "spark_kv_rule": "21 local layers store min(context,512); 7 global layers store full context",
            "B_residual_rule": "16,384 supplied non-embedding parameters per layer remain unclassified and are conservatively BF16",
            "fit_rule": "thresholds are strict; package or estimated-total thresholds are not device-fit claims",
        },
        "warnings": [
            "Tokenizer bytes default to zero unless explicitly supplied.",
            "Resident overhead and peak workspace default to zero and are configurable estimates, not measurements.",
            "Do not infer <400MB or 4GB runtime/device fit from raw or serialized weights alone.",
        ],
        "architectures": architecture_reports,
    }
    report["summary"] = readable_summary(report)
    return report


def readable_summary(report: Mapping[str, object]) -> str:
    """Format the main numbers without turning them into runtime-fit claims."""

    lines = [
        "Compact Intelligence memory budget (arithmetic estimates, not measured runtime fit)",
        "Vocab   Arch  Params       Raw 2-bit MiB  Serialized package MiB  Package <400 MiB",
    ]
    for architecture in report["architectures"]:
        key = architecture["facts"]["key"]
        for scenario in architecture["vocabulary_scenarios"]:
            package = scenario["package"]
            lines.append(
                "{:<7} {:<5} {:<12} {:>14.2f} {:>23.2f}  {}".format(
                    scenario["vocab_label"],
                    key,
                    package["total_parameters"],
                    package["raw_theoretical_weights"]["mib"],
                    package["total_serialized_package_mib"],
                    package["package_thresholds"]["400MiB"]["total_under_threshold"],
                )
            )
    lines.append("Exact BF16 KV cache growth (original vocab; MiB):")
    for architecture in report["architectures"]:
        facts = architecture["facts"]
        values = ", ".join(
            "{}={} ({:.2f})".format(item["label"], item["kv_cache_bytes"], item["kv_cache_mib"])
            for item in architecture["kv_growth_original_vocab"]
        )
        lines.append("{} {}: {}".format(facts["key"], facts["name"], values))
    lines.extend(
        [
            "Resident RAM, KV cache, and peak workspace are reported separately.",
            "Tokenizer bytes and runtime/workspace overheads are configurable; zero defaults are not measurements.",
            "No <400MB or 4GB fit claim follows from weights alone.",
        ]
    )
    return "\n".join(lines)
