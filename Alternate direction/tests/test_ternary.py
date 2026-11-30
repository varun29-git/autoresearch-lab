import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from compact.ternary import (  # noqa: E402
    PackedTernary,
    calibrate_activation_aware,
    dequantize_ternary,
    pack_quantized,
    pack_ternary,
    quantize_ternary,
    relative_frobenius_error,
    unpack_quantized,
    unpack_ternary,
)


class TernaryQuantizationTests(unittest.TestCase):
    def test_direct_absmean_per_row_and_zero_group(self):
        weight = np.array([[0.1, 0.2, 1.0, -1.0], [0.0, 0.0, 0.0, 0.0]])
        quantized = quantize_ternary(weight, mode="row")
        np.testing.assert_allclose(quantized.scales, [[0.575], [0.0]])
        np.testing.assert_array_equal(quantized.codes, [[0, 0, 1, -1], [0, 0, 0, 0]])
        np.testing.assert_allclose(
            quantized.dequantize(), [[0.0, 0.0, 0.575, -0.575], [0.0, 0.0, 0.0, 0.0]]
        )

    def test_threshold_equality_is_zero(self):
        quantized = quantize_ternary(np.full((1, 4), 0.5), mode="row")
        np.testing.assert_array_equal(quantized.codes, np.zeros((1, 4), dtype=np.int8))

    def test_fixed_block_scales_and_padding(self):
        weight = np.array([[1.0, 0.0, 0.0, 0.0, 3.0]])
        quantized = quantize_ternary(weight, mode="block", block_size=4)
        self.assertEqual(quantized.original_shape, (1, 5))
        self.assertEqual(quantized.padded_shape, (1, 8))
        np.testing.assert_allclose(quantized.scales, [[0.25, 0.75]])
        np.testing.assert_array_equal(quantized.codes, [[1, 0, 0, 0, 1]])
        np.testing.assert_allclose(dequantize_ternary(quantized), [[0.25, 0.0, 0.0, 0.0, 0.75]])

    def test_scale_multiplier_changes_threshold_and_dequantization(self):
        weight = np.array([[0.1, 0.2, 1.0, -1.0]])
        base = quantize_ternary(weight, mode="row")
        doubled = quantize_ternary(weight, mode="row", scale_multiplier=2.0)
        np.testing.assert_allclose(doubled.scales, base.scales * 2.0)
        np.testing.assert_array_equal(doubled.codes, np.zeros((1, 4), dtype=np.int8))

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            quantize_ternary(np.ones(3), mode="row")
        with self.assertRaises(ValueError):
            quantize_ternary(np.ones((1, 4)), mode="block", block_size=3)
        with self.assertRaises(ValueError):
            pack_ternary(np.array([2], dtype=np.int8))


class TernaryPackingTests(unittest.TestCase):
    def test_known_bytes_padding_and_roundtrip(self):
        codes = np.array([-1, 0, 1, 1, -1], dtype=np.int8)
        packed = pack_ternary(codes)
        self.assertEqual(packed.original_shape, (5,))
        self.assertEqual(packed.padded_shape, (8,))
        self.assertEqual(packed.padding_values, 3)
        np.testing.assert_array_equal(packed.data, [164, 84])
        np.testing.assert_array_equal(unpack_ternary(packed), codes)

    def test_fixed_block_packing_roundtrip(self):
        codes = np.array([[1, -1, 0, 1, -1]], dtype=np.int8)
        packed = pack_ternary(codes, block_size=4)
        self.assertEqual(packed.padded_shape, (1, 8))
        self.assertEqual(packed.data.size, 2)
        np.testing.assert_array_equal(unpack_ternary(packed), codes)

    def test_code_three_is_rejected(self):
        packed = PackedTernary(
            data=np.array([255], dtype=np.uint8), original_shape=(4,), padded_shape=(4,)
        )
        with self.assertRaisesRegex(ValueError, "code 3"):
            unpack_ternary(packed)

    def test_quantized_pack_roundtrip_both_modes(self):
        generator = np.random.default_rng(11)
        weight = generator.standard_normal((3, 5)).astype(np.float32)
        for mode in ("row", "block"):
            with self.subTest(mode=mode):
                quantized = quantize_ternary(weight, mode=mode, block_size=4)
                restored = unpack_quantized(pack_quantized(quantized))
                np.testing.assert_array_equal(restored.codes, quantized.codes)
                np.testing.assert_array_equal(restored.scales, quantized.scales)
                np.testing.assert_array_equal(restored.dequantize(), quantized.dequantize())


class TernaryCalibrationTests(unittest.TestCase):
    def test_relative_frobenius_error(self):
        reference = np.array([1.0, 0.0])
        self.assertEqual(relative_frobenius_error(reference, np.zeros(2)), 1.0)
        self.assertEqual(relative_frobenius_error(np.zeros(2), np.zeros(2)), 0.0)
        self.assertEqual(relative_frobenius_error(np.zeros(2), np.ones(2)), float("inf"))

    def test_activation_aware_grid_is_deterministic_and_complete(self):
        generator = np.random.default_rng(5)
        weight = generator.standard_normal((4, 6)).astype(np.float32)
        x = generator.standard_normal((3, 6)).astype(np.float32)
        grid = [0.75, 1.0, 1.25]
        first = calibrate_activation_aware(weight, x, grid, mode="block", block_size=4)
        second = calibrate_activation_aware(weight, x, grid, mode="block", block_size=4)
        self.assertEqual(first, second)
        self.assertEqual(len(first.candidates), 3)
        for candidate in first.candidates:
            self.assertTrue(np.isfinite(candidate["weight"]))
            self.assertTrue(np.isfinite(candidate["activation"]))
            self.assertTrue(np.isfinite(candidate["logit"]))
        self.assertEqual(first.selected_multiplier, min(first.candidates, key=lambda item: item["logit"])["multiplier"])


if __name__ == "__main__":
    unittest.main()
