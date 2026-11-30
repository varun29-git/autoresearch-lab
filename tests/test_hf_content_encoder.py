import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
except ImportError:
    Tokenizer = None

from production.hf_content_encoder import HFContentEncoder
from production.native_corpus import job_fingerprint

CORPUS = ["hello world, this is plain text.", "नमस्ते दुनिया, यह हिंदी है।",
          "def f(x):\n    return x * 2\n", "  leading spaces\r\nand CRLF\t tabs 😀"]
CONTROLS = ["<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>", "<｜▁pad▁｜>", "<think>", "</think>"]


@unittest.skipIf(Tokenizer is None, "tokenizers is not installed")
class HFContentEncoderTests(unittest.TestCase):
    def build(self, directory, normalizer=None):
        tokenizer = Tokenizer(models.BPE())
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tokenizer.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(vocab_size=400, special_tokens=CONTROLS[:3],
                                      initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
        tokenizer.train_from_iterator(CORPUS * 20, trainer)
        tokenizer.add_tokens(CONTROLS[3:])
        path = Path(directory) / "tokenizer.json"
        spec = json.loads(tokenizer.to_str())
        if normalizer:
            spec["normalizer"] = normalizer
        path.write_text(json.dumps(spec))
        return path, hashlib.sha256(path.read_bytes()).hexdigest(), tokenizer

    def test_literal_control_strings_are_content_and_round_trip(self):
        with tempfile.TemporaryDirectory() as temp:
            path, digest, reference = self.build(temp)
            encoder = HFContentEncoder(path, expected_sha256=digest)
            control = set(encoder.control_ids)
            self.assertEqual(len(control), len(CONTROLS))
            texts = CORPUS + ["reason <think>a</think> then <｜end▁of▁sentence｜> next"]
            for text, raw in zip(texts, encoder.encode_batch_bytes(texts)):
                ids = np.frombuffer(raw, dtype="<u2")
                self.assertFalse(control & set(ids.tolist()))
                self.assertEqual(reference.decode(ids.tolist(), skip_special_tokens=False), text)
            literal = reference.encode(texts[-1], add_special_tokens=False).ids
            self.assertTrue(control & set(literal))
            for text, raw in zip(CORPUS, encoder.encode_batch_bytes(CORPUS)):
                self.assertEqual(np.frombuffer(raw, dtype="<u2").tolist(),
                                 reference.encode(text, add_special_tokens=False).ids)
            identity = encoder.identity()
            self.assertTrue(identity["roundtrip_checked_per_document"])
            self.assertEqual(identity["tokenizer_sha256"], digest)

    def test_rejects_wrong_hash_normalizer_and_empty_text(self):
        with tempfile.TemporaryDirectory() as temp:
            path, digest, _ = self.build(temp)
            with self.assertRaises(ValueError):
                HFContentEncoder(path, expected_sha256="0" * 64)
            with self.assertRaises(ValueError):
                HFContentEncoder(path, expected_sha256=digest).encode_batch_bytes([""])
        with tempfile.TemporaryDirectory() as temp:
            path, digest, _ = self.build(temp, normalizer={"type": "NFC"})
            with self.assertRaises(ValueError):
                HFContentEncoder(path, expected_sha256=digest)

    def test_conversion_with_prefix_limit_and_validation_part(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        from unittest.mock import patch
        from production import native_corpus
        from tests.test_native_corpus import MemoryS3
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); path, digest, reference = self.build(root)
            client = MemoryS3(); texts = CORPUS + ["validation <think> row"]
            raw = root / "source.parquet"
            pq.write_table(pa.Table.from_pylist([{"text": t, "uuid": f"row{i}"} for i, t in enumerate(texts)]), raw)
            client.put_object(Bucket="b", Key="source.parquet", Body=raw.read_bytes())
            def snap(key):
                head = client.head_object("b", key)
                return {"etag": head["ETag"], "bytes": head["ContentLength"]}
            parts = []
            for number, (rows, validation) in enumerate([([0, 1, 2, 3], False), ([4], True)]):
                records = [{"doc_id": f"row{r}", "row_key": f"source.parquet:{r}", "token_start": 10 * i,
                            "n_tokens": 10} for i, r in enumerate(rows)]
                client.put_object(Bucket="b", Key=f"i{number}", Body="".join(json.dumps(r) + "\n" for r in records).encode())
                client.put_object(Bucket="b", Key=f"t{number}", Body=b"\0" * 20 * len(rows))
                parts.append({"validation": validation, "index_key": f"i{number}", "token_key": f"t{number}",
                              "index_snapshot": snap(f"i{number}"), "token_snapshot": snap(f"t{number}")})
            job = {"job_id": "prefix", "source_key": "source.parquet", "source_snapshot": snap("source.parquet"),
                   "parts": parts, "index_prefix_train_tokens": 15}
            plan = {"bucket": "b", "output_prefix": "out", "tokenizer_path": str(path),
                    "tokenizer_sha256": digest, "encoder": "hf_content"}
            with patch.object(native_corpus, "s3_client", lambda profile=None: client):
                result = native_corpus.convert_job(job, plan, root / "work")
            self.assertEqual(result["status"], "verified", result.get("error"))
            self.assertEqual(result["index_prefix_selected_old_tokens"], 20)
            self.assertEqual([o["documents"] for o in result["outputs"]], [2, 1])
            control = set(result["encoder_identity"]["control_token_ids"])
            for output, rows in zip(result["outputs"], ([0, 1], [4])):
                ids = np.frombuffer(client.objects[output["bin"]["uri"].removeprefix("s3://b/")], dtype="<u2")
                index = [json.loads(x) for x in client.objects[output["index"]["uri"].removeprefix("s3://b/")].splitlines()]
                self.assertEqual([r["doc_id"] for r in index], [f"row{r}" for r in rows])
                self.assertEqual(reference.decode(ids.tolist(), skip_special_tokens=False), "".join(texts[r] for r in rows))
                self.assertFalse(control & set(ids.tolist()))

    def test_terminus_job_fingerprints_are_unchanged(self):
        job = {"job_id": "j", "source_key": "k"}
        plan = {"tokenizer_sha256": "a" * 64}
        legacy = hashlib.sha256(json.dumps({"job": job, "tokenizer_sha256": "a" * 64,
            "runtime_files": {}, "comparison": None, "schema": 1}, sort_keys=True,
            separators=(",", ":")).encode()).hexdigest()
        self.assertEqual(job_fingerprint(job, plan), legacy)
        self.assertNotEqual(job_fingerprint(job, plan | {"encoder": "hf_content"}), legacy)


if __name__ == "__main__":
    unittest.main()
