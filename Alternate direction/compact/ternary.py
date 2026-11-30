"""Deterministic, tensor-level ternary quantization implemented with NumPy.

The direct absmean rule uses each group's mean absolute magnitude as both its
scale and its sparsity threshold. A value strictly above that threshold maps to
its sign; values at or below it map to zero. No training is performed here.
"""

from dataclasses import dataclass, replace
from typing import Dict, Optional, Sequence, Tuple

import numpy as np


_CODE_TO_TERNARY = np.array([-1, 0, 1, 0], dtype=np.int8)


def _matrix(weight: np.ndarray) -> np.ndarray:
    array = np.asarray(weight)
    if array.ndim != 2:
        raise ValueError("weight must be a two-dimensional matrix")
    if not np.issubdtype(array.dtype, np.number):
        raise TypeError("weight must have a numeric dtype")
    if not np.all(np.isfinite(array)):
        raise ValueError("weight must contain only finite values")
    return array


def _validate_block_size(block_size: int) -> None:
    if not isinstance(block_size, (int, np.integer)) or block_size <= 0:
        raise ValueError("block_size must be a positive integer")
    if block_size % 4:
        raise ValueError("block_size must be divisible by four")


def _validate_multiplier(scale_multiplier: float) -> float:
    multiplier = float(scale_multiplier)
    if not np.isfinite(multiplier) or multiplier <= 0:
        raise ValueError("scale_multiplier must be finite and positive")
    return multiplier


@dataclass(frozen=True)
class TernaryTensor:
    """Ternary codes and one scale per row or per fixed-size row block."""

    codes: np.ndarray
    scales: np.ndarray
    mode: str
    block_size: Optional[int]
    original_shape: Tuple[int, int]
    padded_shape: Tuple[int, int]

    def dequantize(self) -> np.ndarray:
        return dequantize_ternary(self)

    def pack(self) -> "PackedTernary":
        return pack_quantized(self)


@dataclass(frozen=True)
class PackedTernary:
    """Two-bit codes, explicit shapes, and optional scales.

    Codes use 0=-1, 1=0, 2=+1, least-significant pair first. Code 3 is invalid.
    Unused values in a final byte or block are encoded as ternary zero and are
    removed on unpacking using ``original_shape``.
    """

    data: np.ndarray
    original_shape: Tuple[int, ...]
    padded_shape: Tuple[int, ...]
    scales: Optional[np.ndarray] = None
    mode: str = "codes"
    block_size: Optional[int] = None

    @property
    def padding_values(self) -> int:
        return int(np.prod(self.padded_shape) - np.prod(self.original_shape))

    def unpack(self) -> np.ndarray:
        return unpack_ternary(self)


def quantize_ternary(
    weight: np.ndarray,
    mode: str = "row",
    block_size: int = 64,
    scale_multiplier: float = 1.0,
) -> TernaryTensor:
    """Quantize a matrix with direct absmean thresholding.

    ``mode='row'`` uses one group per row. ``mode='block'`` splits each row into
    fixed blocks, zero-padding only the final block for scale calculation.
    Multipliers scale both the absmean threshold and the dequantization scale.
    """

    array = _matrix(weight)
    multiplier = _validate_multiplier(scale_multiplier)
    work = array.astype(np.float64, copy=False)
    rows, columns = work.shape

    if mode == "row":
        scales = np.mean(np.abs(work), axis=1, dtype=np.float64).reshape(rows, 1)
        scales = (scales * multiplier).astype(np.float32)
        codes = np.where(np.abs(work) > scales, np.sign(work), 0).astype(np.int8)
        padded_shape = (rows, columns)
        actual_block_size = None
    elif mode == "block":
        _validate_block_size(block_size)
        blocks = (columns + block_size - 1) // block_size
        padded_columns = blocks * block_size
        padded = np.zeros((rows, padded_columns), dtype=np.float64)
        padded[:, :columns] = work
        groups = padded.reshape(rows, blocks, block_size)
        scales = np.mean(np.abs(groups), axis=2, dtype=np.float64)
        scales = (scales * multiplier).astype(np.float32)
        padded_codes = np.where(
            np.abs(groups) > scales[:, :, None], np.sign(groups), 0
        ).astype(np.int8)
        codes = padded_codes.reshape(rows, padded_columns)[:, :columns].copy()
        padded_shape = (rows, padded_columns)
        actual_block_size = int(block_size)
    else:
        raise ValueError("mode must be 'row' or 'block'")

    return TernaryTensor(
        codes=codes,
        scales=scales,
        mode=mode,
        block_size=actual_block_size,
        original_shape=(rows, columns),
        padded_shape=padded_shape,
    )


def dequantize_ternary(tensor: TernaryTensor) -> np.ndarray:
    """Restore a float32 matrix from ternary codes and group scales."""

    rows, columns = tensor.original_shape
    if tensor.codes.shape != tensor.original_shape:
        raise ValueError("codes do not match original_shape")
    if tensor.mode == "row":
        if tensor.scales.shape != (rows, 1):
            raise ValueError("row scales must have shape (rows, 1)")
        return tensor.codes.astype(np.float32) * tensor.scales
    if tensor.mode != "block" or tensor.block_size is None:
        raise ValueError("unsupported ternary mode")
    _validate_block_size(tensor.block_size)
    blocks = (columns + tensor.block_size - 1) // tensor.block_size
    expected_scales = (rows, blocks)
    if tensor.scales.shape != expected_scales:
        raise ValueError("block scales do not match the matrix shape")
    padded_codes = np.zeros(tensor.padded_shape, dtype=np.int8)
    padded_codes[:, :columns] = tensor.codes
    groups = padded_codes.reshape(rows, blocks, tensor.block_size).astype(np.float32)
    restored = groups * tensor.scales[:, :, None]
    return restored.reshape(tensor.padded_shape)[:, :columns].copy()


def _validate_codes(codes: np.ndarray) -> np.ndarray:
    array = np.asarray(codes)
    if not np.issubdtype(array.dtype, np.integer):
        raise TypeError("ternary codes must have an integer dtype")
    if np.any((array < -1) | (array > 1)):
        raise ValueError("ternary codes must be in {-1, 0, +1}")
    return array.astype(np.int8, copy=False)


def _pack_valid_codes(codes: np.ndarray) -> np.ndarray:
    mapped = (codes.reshape(-1, 4) + 1).astype(np.uint8)
    shifts = np.array([0, 2, 4, 6], dtype=np.uint8)
    return np.sum(mapped << shifts, axis=1, dtype=np.uint8)


def pack_ternary(codes: np.ndarray, block_size: Optional[int] = None) -> PackedTernary:
    """Pack ternary values four per byte, with explicit padding metadata."""

    array = _validate_codes(codes)
    original_shape = tuple(int(dimension) for dimension in array.shape)
    if block_size is None:
        flat = array.reshape(-1)
        padded_size = ((flat.size + 3) // 4) * 4
        padded = np.zeros(padded_size, dtype=np.int8)
        padded[: flat.size] = flat
        padded_shape = (padded_size,)
    else:
        _validate_block_size(block_size)
        if array.ndim != 2:
            raise ValueError("block packing requires a two-dimensional code matrix")
        rows, columns = array.shape
        padded_columns = ((columns + block_size - 1) // block_size) * block_size
        padded = np.zeros((rows, padded_columns), dtype=np.int8)
        padded[:, :columns] = array
        padded_shape = (rows, padded_columns)
    return PackedTernary(
        data=_pack_valid_codes(padded),
        original_shape=original_shape,
        padded_shape=padded_shape,
    )


def pack_quantized(tensor: TernaryTensor) -> PackedTernary:
    """Pack codes while retaining the scales needed for dequantization."""

    packed = pack_ternary(tensor.codes, tensor.block_size)
    if tensor.mode == "block" and packed.padded_shape != tensor.padded_shape:
        raise ValueError("quantized tensor padding is inconsistent")
    return replace(
        packed,
        scales=np.asarray(tensor.scales, dtype=np.float32).copy(),
        mode=tensor.mode,
        block_size=tensor.block_size,
    )


def unpack_ternary(packed: PackedTernary) -> np.ndarray:
    """Unpack codes exactly, rejecting reserved code 3 even in padding slots."""

    data = np.asarray(packed.data)
    if data.dtype != np.uint8 or data.ndim != 1:
        raise ValueError("packed data must be a one-dimensional uint8 array")
    pairs = ((data[:, None] >> np.array([0, 2, 4, 6], dtype=np.uint8)) & 3).reshape(-1)
    if np.any(pairs == 3):
        raise ValueError("reserved two-bit code 3 is invalid")
    expected_values = int(np.prod(packed.padded_shape))
    if pairs.size != expected_values:
        raise ValueError("packed byte count does not match padded_shape")
    codes = _CODE_TO_TERNARY[pairs].reshape(packed.padded_shape)
    original_shape = tuple(packed.original_shape)
    if len(original_shape) == 2 and len(packed.padded_shape) == 2:
        rows, columns = original_shape
        if packed.padded_shape[0] != rows or packed.padded_shape[1] < columns:
            raise ValueError("original_shape is incompatible with padded_shape")
        return codes[:rows, :columns].copy()
    original_size = int(np.prod(original_shape))
    if original_size > codes.size:
        raise ValueError("original_shape exceeds the packed value count")
    return codes.reshape(-1)[:original_size].reshape(original_shape).copy()


def unpack_quantized(packed: PackedTernary) -> TernaryTensor:
    """Restore a quantized tensor from packed codes and stored scales."""

    if packed.mode not in ("row", "block") or packed.scales is None:
        raise ValueError("packed tensor does not contain quantized scales")
    codes = unpack_ternary(packed)
    if len(packed.original_shape) != 2:
        raise ValueError("quantized tensors must be matrices")
    padded_shape = (
        tuple(packed.padded_shape)
        if packed.mode == "block"
        else tuple(packed.original_shape)
    )
    return TernaryTensor(
        codes=codes,
        scales=np.asarray(packed.scales, dtype=np.float32).copy(),
        mode=packed.mode,
        block_size=packed.block_size,
        original_shape=tuple(packed.original_shape),
        padded_shape=padded_shape,
    )


def relative_frobenius_error(reference: np.ndarray, candidate: np.ndarray) -> float:
    """Return ||candidate-reference||_F / ||reference||_F in float64."""

    expected = np.asarray(reference, dtype=np.float64)
    actual = np.asarray(candidate, dtype=np.float64)
    if expected.shape != actual.shape:
        raise ValueError("reference and candidate shapes must match")
    denominator = np.linalg.norm(expected.reshape(-1))
    numerator = np.linalg.norm((actual - expected).reshape(-1))
    if denominator == 0:
        return 0.0 if numerator == 0 else float("inf")
    return float(numerator / denominator)


def _silu(value: np.ndarray) -> np.ndarray:
    return value / (1.0 + np.exp(-np.clip(value, -80.0, 80.0)))


@dataclass(frozen=True)
class CalibrationResult:
    """Deterministic grid results; selection uses the first minimum."""

    selected_multiplier: float
    objective: str
    candidates: Tuple[Dict[str, float], ...]

    @property
    def selected(self) -> Dict[str, float]:
        index = int(np.argmin([entry[self.objective] for entry in self.candidates]))
        return self.candidates[index]

    def to_dict(self) -> Dict[str, object]:
        return {
            "selected_multiplier": self.selected_multiplier,
            "objective": self.objective,
            "selected": self.selected,
            "candidates": list(self.candidates),
        }


def calibrate_activation_aware(
    weight: np.ndarray,
    representative_x: np.ndarray,
    multipliers: Optional[Sequence[float]] = None,
    mode: str = "row",
    block_size: int = 64,
    objective: str = "logit",
) -> CalibrationResult:
    """Select a scale multiplier using representative activations.

    The matrix is interpreted as ``(out_features, in_features)``. Logit error is
    measured on ``x @ weight.T`` and activation error after SiLU. This is a
    tensor-level calibration grid, not QAT or a full-model quality evaluation.
    """

    array = _matrix(weight)
    x = np.asarray(representative_x, dtype=np.float32)
    if x.ndim < 1 or x.shape[-1] != array.shape[1]:
        raise ValueError("representative_x's last dimension must match weight columns")
    if not np.all(np.isfinite(x)):
        raise ValueError("representative_x must contain only finite values")
    if objective not in ("weight", "activation", "logit"):
        raise ValueError("objective must be 'weight', 'activation', or 'logit'")
    grid = np.linspace(0.5, 1.5, 21) if multipliers is None else np.asarray(multipliers)
    if grid.ndim != 1 or grid.size == 0:
        raise ValueError("multipliers must be a non-empty one-dimensional grid")
    grid = [_validate_multiplier(value) for value in grid]

    flat_x = x.reshape(-1, x.shape[-1])
    reference_logits = flat_x @ array.astype(np.float32).T
    reference_activations = _silu(reference_logits)
    candidates = []
    for multiplier in grid:
        quantized = quantize_ternary(array, mode, block_size, multiplier)
        restored = quantized.dequantize()
        logits = flat_x @ restored.T
        activations = _silu(logits)
        candidates.append(
            {
                "multiplier": float(multiplier),
                "weight": relative_frobenius_error(array, restored),
                "activation": relative_frobenius_error(reference_activations, activations),
                "logit": relative_frobenius_error(reference_logits, logits),
            }
        )
    metric_names = {
        "weight": "weight",
        "activation": "activation",
        "logit": "logit",
    }
    metric = metric_names[objective]
    selected_index = min(range(len(candidates)), key=lambda index: candidates[index][metric])
    return CalibrationResult(
        selected_multiplier=float(candidates[selected_index]["multiplier"]),
        objective=metric,
        candidates=tuple(candidates),
    )
