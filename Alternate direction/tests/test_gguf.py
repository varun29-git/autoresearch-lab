import unittest

from compact.gguf import account_gguf_package, ternary_payload_bytes
from compact.memory import ARCHITECTURES


class GGUFPackageTests(unittest.TestCase):
    def test_exact_tq_block_sizes(self):
        self.assertEqual(ternary_payload_bytes(256, 256, "TQ1_0"), 54)
        self.assertEqual(ternary_payload_bytes(256, 256, "TQ2_0"), 66)
        with self.assertRaises(ValueError):
            ternary_payload_bytes(256, 100, "TQ2_0")

    def test_pure_tq2_65k_qwen_package_accounting(self):
        report = account_gguf_package(ARCHITECTURES["A"], 65536, "TQ2_0",
                                      pure=True, tokenizer_bytes=7_031_645)
        self.assertFalse(report["fallback_tensors"])
        self.assertEqual(report["estimated_package_bytes"],
                         report["tensor_payload_bytes"] + 7_031_645)
        self.assertEqual(report["bytes_by_type"]["TQ2_0"] + report["bytes_by_type"]["F16"],
                         report["tensor_payload_bytes"])
        self.assertLess(report["estimated_package_MiB"], 400)

    def test_default_tied_output_is_not_native_ternary(self):
        report = account_gguf_package(ARCHITECTURES["A"], 65536, "TQ2_0", pure=False)
        self.assertIn("Q6_K_default_output", report["bytes_by_type"])
        self.assertGreater(report["tensor_payload_bytes"],
                           account_gguf_package(ARCHITECTURES["A"], 65536, "TQ2_0",
                                                pure=True)["tensor_payload_bytes"])

    def test_minicpm_has_two_vocabulary_matrices(self):
        report = account_gguf_package(ARCHITECTURES["C"], 65536, "TQ1_0", pure=True)
        embedding = [row for row in report["tensors"] if row["kind"] == "embedding"]
        self.assertEqual(len(embedding), 2)
        self.assertGreater(report["estimated_package_MB_decimal"], 400)

    def test_minicpm_default_input_and_output_types_are_distinct(self):
        report = account_gguf_package(ARCHITECTURES["C"], 65536, "TQ1_0", pure=False)
        by_name = {row["name"]: row for row in report["tensors"]}
        self.assertEqual(by_name["embedding.input"]["type"], "Q4_K_default_untied_embedding")
        self.assertEqual(by_name["embedding.output_head"]["type"], "Q6_K_default_output")
        expected_output_bytes = 65536 * 2048 // 256 * 210
        self.assertEqual(by_name["embedding.output_head"]["bytes"], expected_output_bytes)
        self.assertAlmostEqual(report["estimated_package_MB_decimal"], 603.983872)
        report_with_tokenizer = account_gguf_package(
            ARCHITECTURES["C"], 65536, "TQ1_0", pure=False, tokenizer_bytes=9_894_271)
        self.assertAlmostEqual(report_with_tokenizer["estimated_package_MB_decimal"], 613.878143)


if __name__ == "__main__":
    unittest.main()
