import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from compact.memory import (  # noqa: E402
    ARCHITECTURES,
    GIB,
    MIB,
    TensorSpec,
    account_package,
    account_tensor,
    architecture_tensors,
    build_memory_budget,
    byte_threshold_check,
    kv_cache_bytes,
)


class ArchitectureCountTests(unittest.TestCase):
    def test_fixed_original_counts(self):
        expected = {
            "A": (1720574976, 1409410048, 151936, 1),
            "B": (1707657216, 1439221760, 131072, 1),
            "C": (2516756480, 1981982720, 130560, 2),
        }
        for key, (total, nonembedding, vocab, embedding_matrices) in expected.items():
            with self.subTest(architecture=key):
                spec = ARCHITECTURES[key]
                tensors = architecture_tensors(spec)
                self.assertEqual(sum(tensor.parameters for tensor in tensors), total)
                self.assertEqual(
                    sum(tensor.parameters for tensor in tensors if tensor.kind != "embedding"),
                    nonembedding,
                )
                embeddings = [tensor for tensor in tensors if tensor.kind == "embedding"]
                self.assertEqual(len(embeddings), embedding_matrices)
                self.assertEqual(sum(tensor.parameters for tensor in embeddings), embedding_matrices * vocab * 2048)

    def test_vocabulary_substitution_and_two_minicpm_matrices(self):
        for key, spec in ARCHITECTURES.items():
            for vocab in (65536, 98304, 131072):
                with self.subTest(architecture=key, vocab=vocab):
                    tensors = architecture_tensors(spec, vocab)
                    expected = spec.nonembedding_parameters + spec.embedding_matrices * vocab * spec.hidden
                    self.assertEqual(sum(tensor.parameters for tensor in tensors), expected)

    def test_a_qk_norms_reconcile_supplied_total(self):
        tensors = architecture_tensors(ARCHITECTURES["A"])
        qk_norm_parameters = sum(
            tensor.parameters for tensor in tensors if tensor.name.endswith(("q_norm", "k_norm"))
        )
        self.assertEqual(qk_norm_parameters, 28 * 2 * 128)


class KVCacheTests(unittest.TestCase):
    def test_full_context_architectures(self):
        a = ARCHITECTURES["A"]
        c = ARCHITECTURES["C"]
        self.assertEqual(kv_cache_bytes(a, 1), 4 * 28 * 8 * 128)
        self.assertEqual(kv_cache_bytes(a, 512), 58_720_256)
        self.assertEqual(kv_cache_bytes(c, 1), 4 * 42 * 2 * 128)
        self.assertEqual(kv_cache_bytes(c, 4096), 176_160_768)
        self.assertEqual(kv_cache_bytes(c, 4096, batch_size=2), 352_321_536)

    def test_spark_local_cap_and_global_growth(self):
        spark = ARCHITECTURES["B"]
        bytes_per_layer_token = 4 * 2 * 256
        self.assertEqual(kv_cache_bytes(spark, 512), 28 * 512 * bytes_per_layer_token)
        self.assertEqual(
            kv_cache_bytes(spark, 4096),
            (21 * 512 + 7 * 4096) * bytes_per_layer_token,
        )
        self.assertEqual(kv_cache_bytes(spark, 4096), 80_740_352)
        self.assertEqual(
            kv_cache_bytes(spark, 8192),
            (21 * 512 + 7 * 8192) * bytes_per_layer_token,
        )
        growth = kv_cache_bytes(spark, 8192) - kv_cache_bytes(spark, 4096)
        self.assertEqual(growth, 7 * 4096 * bytes_per_layer_token)


class PackageAccountingTests(unittest.TestCase):
    def test_block_padding_scale_and_raw_overhead(self):
        account = account_tensor(
            TensorSpec("matrix", (1, 5), "test"), block_size=4, scale_dtype="float32"
        )
        self.assertEqual(account["parameters"], 5)
        self.assertEqual(account["padded_values"], 8)
        self.assertEqual(account["padding_values"], 3)
        self.assertEqual(account["scale_count"], 2)
        self.assertEqual(account["packed_2bit_payload_bytes"], 2)
        self.assertEqual(account["scale_bytes"], 8)
        self.assertEqual(account["raw_theoretical_2bit_bytes"], 2)
        self.assertEqual(account["actual_serialized_estimate_bytes"], 10)

    def test_high_precision_exception_and_headers(self):
        account = account_tensor(
            TensorSpec("norm", (5,), "norm", False),
            high_precision_dtype="bfloat16",
            tensor_header_bytes=3,
        )
        self.assertEqual(account["packed_2bit_payload_bytes"], 0)
        self.assertEqual(account["scale_bytes"], 0)
        self.assertEqual(account["high_precision_bytes"], 10)
        self.assertEqual(account["actual_serialized_estimate_bytes"], 13)

    def test_tokenizer_and_serialization_headers_are_separate(self):
        package = account_package(
            ARCHITECTURES["A"],
            vocab_size=65536,
            tokenizer_bytes=123,
            tensor_header_bytes=2,
            container_header_bytes=7,
        )
        components = package["components"]
        self.assertEqual(components["tokenizer_bytes"], 123)
        self.assertEqual(components["container_header_bytes"], 7)
        self.assertEqual(components["tensor_header_bytes"], 2 * len(package["tensors"]))
        self.assertEqual(
            package["total_serialized_package_bytes"],
            package["actual_serialized_weight_estimate_bytes"] + 123,
        )
        self.assertNotEqual(
            package["raw_theoretical_weights"]["bytes"],
            package["actual_serialized_weight_estimate_bytes"],
        )

    def test_400mib_threshold_is_strict_and_total_is_distinct(self):
        check = byte_threshold_check(400 * MIB - 1, 400 * MIB + 1, 400 * MIB)
        self.assertTrue(check["weight_or_package_under_threshold"])
        self.assertFalse(check["total_under_threshold"])
        self.assertFalse(check["is_device_fit_claim"])
        equal = byte_threshold_check(400 * MIB, 400 * MIB, 400 * MIB)
        self.assertFalse(equal["weight_or_package_under_threshold"])
        self.assertFalse(equal["total_under_threshold"])
        four_gib = byte_threshold_check(4 * GIB - 1, 4 * GIB - 1, 4 * GIB)
        self.assertTrue(four_gib["total_under_threshold"])

    def test_resident_workspace_and_realistic_context_are_separate(self):
        report = build_memory_budget(
            tokenizer_bytes={"A": 11},
            resident_runtime_overhead_bytes=100,
            peak_workspace_bytes=200,
            realistic_context=1234,
        )
        scenario = report["architectures"][0]["vocabulary_scenarios"][0]
        package_bytes = scenario["package"]["total_serialized_package_bytes"]
        contexts = {entry["label"]: entry for entry in scenario["memory_by_context"]}
        self.assertEqual(set(contexts), {"512", "4096", "8192", "realistic"})
        self.assertEqual(contexts["realistic"]["context_tokens"], 1234)
        at_512 = contexts["512"]
        self.assertEqual(at_512["resident_ram_estimate_bytes"], package_bytes + 100)
        self.assertEqual(at_512["peak_workspace_estimate_bytes"], 200)
        self.assertEqual(
            at_512["peak_total_estimate_bytes"],
            package_bytes + 100 + at_512["kv_cache_bytes"] + 200,
        )


if __name__ == "__main__":
    unittest.main()
