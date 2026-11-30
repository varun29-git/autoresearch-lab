import json
import struct
import sys
import tempfile
import threading
import unittest
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import requests

ALTERNATE_DIRECTION = Path(__file__).resolve().parents[1]
if str(ALTERNATE_DIRECTION) not in sys.path:
    sys.path.insert(0, str(ALTERNATE_DIRECTION))

from compact.architecture import ArchitectureAuditError, architecture_inventory, expected_tensors
from compact.candidates import CANDIDATE_BY_ID
from compact.checkpoints import SafetensorsError, open_safetensors


def make_safetensors(tensors, metadata=None):
    header = {}
    payload = bytearray()
    for name, (dtype, shape, data) in sorted(tensors.items()):
        start = len(payload)
        payload.extend(data)
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [start, len(payload)]}
    if metadata is not None:
        header["__metadata__"] = metadata
    raw_header = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return struct.pack("<Q", len(raw_header)) + raw_header + bytes(payload)


def wrap_header(header, payload=b""):
    raw_header = header if isinstance(header, bytes) else json.dumps(header).encode("utf-8")
    return struct.pack("<Q", len(raw_header)) + raw_header + payload


class CheckpointTestCase(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)

    def tearDown(self):
        self.temporary_directory.cleanup()

    def write_checkpoint(self, data, name="model.safetensors"):
        path = self.root / name
        path.write_bytes(data)
        return path

    def small_candidate(self, candidate_id):
        return replace(
            CANDIDATE_BY_ID[candidate_id],
            num_hidden_layers=1,
            hidden_size=4,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=2,
            intermediate_size=8,
            vocab_size=5,
            global_layer_indices=() if candidate_id != "B" else (0,),
            local_layer_count=0 if candidate_id != "B" else 0,
        )

    def synthetic_inventory(self, candidate_id):
        candidate = self.small_candidate(candidate_id)
        tensors = {
            name: (candidate.dtype, specification.shape, b"\0" * (2 * np.prod(specification.shape, dtype=int)))
            for name, specification in expected_tensors(candidate).items()
        }
        filename = candidate.checkpoint_filenames[0]
        checkpoint = open_safetensors(self.write_checkpoint(make_safetensors(tensors), filename))
        return candidate, architecture_inventory(candidate, {filename: checkpoint})


class LocalSafetensorsTests(CheckpointTestCase):
    def test_header_offsets_and_arbitrary_tensor_range_reads(self):
        values = np.arange(12, dtype="<f4").reshape(3, 4)
        raw = values.tobytes()
        data = make_safetensors({"weight": ("F32", values.shape, raw)}, {"format": "pt"})
        checkpoint = open_safetensors(self.write_checkpoint(data), expected_size=len(data))

        self.assertEqual(checkpoint.metadata, {"format": "pt"})
        self.assertEqual(checkpoint.file_size, len(data))
        tensor = checkpoint.tensors["weight"]
        self.assertEqual(tensor.shape, (3, 4))
        self.assertEqual(tensor.param_count, 12)
        self.assertEqual(tensor.storage_bytes, 48)
        self.assertEqual(tensor.data_offsets, (0, 48))
        self.assertEqual(tensor.file_offsets, (checkpoint.data_start, checkpoint.data_start + 48))
        np.testing.assert_array_equal(checkpoint.read_tensor("weight"), values)
        self.assertEqual(checkpoint.read_tensor_range("weight", 4, 12), raw[4:12])
        self.assertEqual(checkpoint.read_tensor_bytes("weight"), raw)

    def test_bfloat16_read_converts_to_float32(self):
        bits = np.array([0x3F80, 0xBF80, 0x0000], dtype="<u2")
        checkpoint = open_safetensors(
            self.write_checkpoint(make_safetensors({"weight": ("BF16", (3,), bits.tobytes())}))
        )
        np.testing.assert_array_equal(checkpoint.read_tensor("weight"), np.array([1.0, -1.0, 0.0], dtype=np.float32))

    def test_expected_local_file_size_is_enforced(self):
        data = make_safetensors({"weight": ("U8", (1,), b"x")})
        with self.assertRaisesRegex(SafetensorsError, "does not match expected"):
            open_safetensors(self.write_checkpoint(data), expected_size=len(data) + 1)


class HTTPRangeTests(CheckpointTestCase):
    def serve(self, payload, ignore_ranges=False):
        ranges = []

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                range_header = self.headers.get("Range")
                if ignore_ranges or not range_header:
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    return
                start_text, end_text = range_header.removeprefix("bytes=").split("-", 1)
                start, inclusive_end = int(start_text), int(end_text)
                end = inclusive_end + 1
                ranges.append((start, end))
                body = payload[start:end]
                self.send_response(206)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Content-Range", f"bytes {start}-{inclusive_end}/{len(payload)}")
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)
        return f"http://127.0.0.1:{server.server_port}/model.safetensors", ranges

    def test_http_header_and_tensor_reads_use_only_requested_ranges(self):
        values = np.arange(6, dtype="<i2")
        raw = values.tobytes()
        data = make_safetensors({"weight": ("I16", values.shape, raw)})
        url, ranges = self.serve(data)
        with requests.Session() as session:
            session.trust_env = False
            checkpoint = open_safetensors(url, expected_size=len(data), session=session)
            np.testing.assert_array_equal(checkpoint.read_tensor("weight"), values)
            self.assertEqual(checkpoint.read_tensor_range("weight", 2, 6), raw[2:6])

        self.assertEqual(ranges[0], (0, 8))
        self.assertEqual(ranges[1], (8, checkpoint.data_start))
        self.assertEqual(ranges[2], (checkpoint.data_start, checkpoint.file_size))
        self.assertEqual(ranges[3], (checkpoint.data_start + 2, checkpoint.data_start + 6))
        self.assertLess(checkpoint.source.bytes_read, 8 + checkpoint.header_size + 2 * len(raw))

    def test_server_that_ignores_ranges_is_rejected(self):
        data = make_safetensors({"weight": ("U8", (1,), b"x")})
        url, ranges = self.serve(data, ignore_ranges=True)
        with requests.Session() as session:
            session.trust_env = False
            with self.assertRaisesRegex(SafetensorsError, "ignored"):
                open_safetensors(url, session=session)
        self.assertEqual(ranges, [])


class ArchitectureInventoryTests(CheckpointTestCase):
    def test_tied_inventory_counts_output_head_once(self):
        candidate, inventory = self.synthetic_inventory("A")
        counts = inventory["counts"]
        embedding = candidate.vocab_size * candidate.hidden_size
        self.assertTrue(inventory["tied_embeddings"])
        self.assertNotIn(candidate.output_head_name, {row["name"] for row in inventory["tensors"]})
        self.assertEqual(counts["input_embedding_parameters"], embedding)
        self.assertEqual(counts["output_head_parameters"], embedding)
        self.assertEqual(counts["output_head_unique_parameters"], 0)
        self.assertEqual(counts["unique_total_parameters"], sum(row["parameter_count"] for row in inventory["tensors"]))
        self.assertEqual(counts["logical_total_parameters"], counts["unique_total_parameters"] + embedding)
        self.assertEqual(counts["nonembedding_parameters"], counts["unique_total_parameters"] - embedding)
        embedding_row = next(row for row in inventory["tensors"] if row["name"] == candidate.embedding_name)
        self.assertTrue(embedding_row["tied"])
        self.assertEqual(embedding_row["shared_with"], [candidate.output_head_name])
        self.assertFalse(embedding_row["sensitivity"]["measured"])

    def test_untied_inventory_has_independent_output_head(self):
        candidate, inventory = self.synthetic_inventory("C")
        counts = inventory["counts"]
        embedding = candidate.vocab_size * candidate.hidden_size
        self.assertFalse(inventory["tied_embeddings"])
        self.assertIn(candidate.output_head_name, {row["name"] for row in inventory["tensors"]})
        self.assertEqual(counts["output_head_unique_parameters"], embedding)
        self.assertEqual(counts["logical_total_parameters"], counts["unique_total_parameters"])
        self.assertEqual(counts["nonembedding_parameters"], counts["unique_total_parameters"] - 2 * embedding)
        output_row = next(row for row in inventory["tensors"] if row["name"] == candidate.output_head_name)
        self.assertFalse(output_row["tied"])
        self.assertEqual(output_row["shared_with"], [])

    def test_missing_unexpected_and_wrong_shape_tensors_fail(self):
        candidate = self.small_candidate("A")
        expected = expected_tensors(candidate)
        filename = candidate.checkpoint_filenames[0]

        def audit_with(tensors):
            checkpoint = open_safetensors(self.write_checkpoint(make_safetensors(tensors), filename))
            return architecture_inventory(candidate, {filename: checkpoint})

        tensors = {
            name: (candidate.dtype, spec.shape, b"\0" * (2 * np.prod(spec.shape, dtype=int)))
            for name, spec in expected.items()
        }
        missing = dict(tensors)
        missing.pop("model.norm.weight")
        with self.assertRaisesRegex(ArchitectureAuditError, "missing=.*model.norm.weight"):
            audit_with(missing)

        unexpected = dict(tensors)
        unexpected["unexpected.weight"] = ("BF16", (1,), b"\0\0")
        with self.assertRaisesRegex(ArchitectureAuditError, "unexpected=.*unexpected.weight"):
            audit_with(unexpected)

        wrong_shape = dict(tensors)
        wrong_shape["model.norm.weight"] = ("BF16", (2, 2), b"\0" * 8)
        with self.assertRaisesRegex(ArchitectureAuditError, "tensor metadata mismatch"):
            audit_with(wrong_shape)


class MalformedHeaderTests(CheckpointTestCase):
    def assert_malformed(self, data, message=None):
        path = self.write_checkpoint(data)
        context = self.assertRaises(SafetensorsError) if message is None else self.assertRaisesRegex(SafetensorsError, message)
        with context:
            open_safetensors(path)

    def test_malformed_headers_and_payload_layouts(self):
        cases = {
            "invalid_json": (b"not json", b"", "malformed safetensors JSON"),
            "non_object": (b"[]", b"", "must be a JSON object"),
            "bad_dtype": (
                json.dumps({"x": {"dtype": "NOPE", "shape": [1], "data_offsets": [0, 1]}}).encode(),
                b"x",
                "unsupported dtype",
            ),
            "bad_shape": (
                json.dumps({"x": {"dtype": "U8", "shape": [-1], "data_offsets": [0, 1]}}).encode(),
                b"x",
                "shape must contain",
            ),
            "wrong_length": (
                json.dumps({"x": {"dtype": "F32", "shape": [2], "data_offsets": [0, 4]}}).encode(),
                b"1234",
                "does not match shape/dtype size",
            ),
            "gap": (
                json.dumps({
                    "x": {"dtype": "U8", "shape": [4], "data_offsets": [0, 4]},
                    "y": {"dtype": "U8", "shape": [4], "data_offsets": [8, 12]},
                }).encode(),
                b"123456789012",
                "non-contiguous payload",
            ),
            "overlap": (
                json.dumps({
                    "x": {"dtype": "U8", "shape": [4], "data_offsets": [0, 4]},
                    "y": {"dtype": "U8", "shape": [4], "data_offsets": [2, 6]},
                }).encode(),
                b"123456",
                "non-contiguous payload",
            ),
        }
        for name, (header, payload, message) in cases.items():
            with self.subTest(name=name):
                self.assert_malformed(wrap_header(header, payload), message)

    def test_trailing_payload_duplicate_keys_and_truncated_header_fail(self):
        valid = make_safetensors({"x": ("U8", (1,), b"x")})
        self.assert_malformed(valid + b"trailing", "unreferenced or trailing")
        duplicate = b'{"x":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},"x":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}'
        self.assert_malformed(wrap_header(duplicate, b"x"), "duplicate JSON key")
        self.assert_malformed(struct.pack("<Q", 100) + b"{}", "header extends beyond")


if __name__ == "__main__":
    unittest.main()
