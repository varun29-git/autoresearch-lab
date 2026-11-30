import tempfile
import unittest
from pathlib import Path

import numpy as np

from production.document_packing import (ShardWriter, best_fit, causal_mask,
    decode_pack, encode_pack, file_sha, fragments)


class DocumentPackingTests(unittest.TestCase):
    def test_every_intended_target_once_across_long_boundaries(self):
        for size in (1, 7, 8, 9, 15, 16, 17, 31, 511, 512, 513, 4095, 4096, 4097):
            with self.subTest(size=size):
                length = 8 if size < 32 else 4096
                source = np.arange(100, size + 100, dtype=np.uint16)
                fs = list(fragments(source, {"id": "a"}, length=length))
                observed = []
                recovered = []
                for f in fs:
                    x, d = encode_pack([f], length=length)
                    y, _, _ = decode_pack(x, d)
                    observed.extend(y[y >= 0].tolist())
                    recovered.extend(f.tokens[:f.content_tokens].tolist())
                self.assertEqual(recovered, source.tolist())
                self.assertEqual(observed, source[1:].tolist() + [4])
                self.assertEqual(sum(f.document_end for f in fs), 1)

    def test_short_documents_do_not_predict_each_other(self):
        fs = [next(fragments(np.array(x), {"id": str(i)}, length=8))
              for i, x in enumerate(([101, 102], [201, 202, 203]))]
        x, d = encode_pack(fs, length=8)
        y, positions, seg = decode_pack(x, d)
        self.assertEqual(x.tolist(), [101, 102, 4, 201, 202, 203, 4, 3])
        self.assertEqual(y.tolist(), [102, 4, -100, 202, 203, 4, -100, -100])
        mask = causal_mask(seg, positions)
        self.assertFalse(mask[3:, :3].any())
        self.assertFalse(mask[7].any())
        self.assertTrue(mask[6, 3:7].all())

    def test_local_window_boundary_and_global_prefix(self):
        source = np.full(1200, 100, dtype=np.uint16)
        x, d = encode_pack(list(fragments(source, {"id": "a"})), length=4096)
        _, positions, seg = decode_pack(x, d)
        local = causal_mask(seg[:1200], positions[:1200], window=512)
        glob = causal_mask(seg[:1200], positions[:1200])
        self.assertEqual(int(local[1000].sum()), 512)
        self.assertTrue(local[1000, 489])
        self.assertFalse(local[1000, 488])
        self.assertTrue(glob[1000, 0])
        self.assertFalse(glob[1000, 1001])

    def test_quota_boundary_is_not_document_end_or_future_target(self):
        source = np.arange(100, 117, dtype=np.uint16)
        fs = list(fragments(source, {"id": "a"}, length=8, document_end=False))
        labels = []
        for f in fs:
            x, d = encode_pack([f], length=8)
            y, _, _ = decode_pack(x, d)
            labels.extend(y[y >= 0].tolist())
        self.assertEqual(labels, source[1:].tolist())
        self.assertFalse(any(f.document_end or f.eod_input for f in fs))

    def test_bfd_preserves_all_fragments_and_packs_tightly(self):
        fs = [next(fragments(np.full(n - 1, i + 100, dtype=np.uint16),
                            {"id": str(i)}, length=16))
              for i, n in enumerate([10, 6, 9, 7, 8, 8])]
        packs = best_fit(fs, length=16, seed=18)
        self.assertEqual(len(packs), 3)
        self.assertEqual(sorted(id(x) for p in packs for x in p), sorted(map(id, fs)))
        self.assertTrue(all(sum(len(x.tokens) for x in p) == 16 for p in packs))
        self.assertEqual([[x.document for x in p] for p in packs],
            [[x.document for x in p] for p in best_fit(fs, length=16, seed=18)])

    def test_randomized_packing_conserves_content_and_targets(self):
        rng = np.random.default_rng(91)
        fs = []
        expected = 0
        for i, n in enumerate(rng.integers(1, 1000, size=400)):
            expected += int(n)
            fs.extend(fragments(np.full(n, 100 + i, dtype=np.uint16),
                                {"id": str(i)}, length=128))
        counts = [0, 0]
        for pack in best_fit(fs, length=128, seed=3):
            x, d = encode_pack(pack, length=128)
            y, _, _ = decode_pack(x, d)
            counts[0] += d['content_tokens']
            counts[1] += int((y >= 0).sum())
        self.assertEqual(counts, [expected, expected])

    def test_writer_payload_descriptor_identity(self):
        with tempfile.TemporaryDirectory() as temp:
            w = ShardWriter(temp, 'shard', length=8, audit_stride=1)
            fs = list(fragments(np.arange(100, 121, dtype=np.uint16),
                                {"id": "source-row"}, length=8))
            for p in best_fit(fs, length=8):
                w.add(p)
            receipt = w.close()
            self.assertEqual(receipt['content_tokens'], 21)
            self.assertEqual(receipt['valid_targets'], 21)
            self.assertEqual(receipt['payload']['bytes'], 3 * 8 * 2)
            self.assertEqual(file_sha(receipt['payload']['path']), receipt['payload']['sha256'])
            self.assertFalse(receipt['native_training_accepted'])
            self.assertEqual(len(Path(receipt['index']['path']).read_text().splitlines()), 3)

    def test_reject_control_tokens_and_corrupt_descriptors(self):
        for token in (3, 4, 5, 31, 65536, -1):
            with self.assertRaises(ValueError):
                list(fragments(np.array([100, token]), {}))
        x, d = encode_pack(list(fragments(np.array([100, 101]), {})), length=8)
        d['valid_targets'] += 1
        with self.assertRaises(ValueError):
            decode_pack(x, d)


SPARK = {"eod": 1, "pad": 2, "bos": 0, "forbidden": [0, 1, 2, 3, 4, 44124]}
SPARK_FRAGMENTS = {k: SPARK[k] for k in ("eod", "bos", "forbidden")}


class BosContractTests(unittest.TestCase):
    def test_every_content_token_scored_once_with_bos(self):
        for size in (1, 6, 7, 8, 13, 14, 15, 100, 4094, 4095, 4096, 8190, 8191):
            with self.subTest(size=size):
                length = 8 if size < 200 else 4096
                source = np.arange(100, size + 100, dtype=np.uint16)
                fs = list(fragments(source, {"id": "a"}, length=length, **SPARK_FRAGMENTS))
                observed, recovered = [], []
                for f in fs:
                    x, d = encode_pack([f], length=length, pad=2)
                    y, positions, _ = decode_pack(x, d, pad=2, eod=1, bos=0)
                    self.assertEqual(int(x[0]), 0)
                    self.assertEqual(int(positions[0]), 0)
                    self.assertEqual(f.synthetic_tokens, 1)
                    observed.extend(y[y >= 0].tolist())
                    recovered.extend(f.tokens[1:1 + f.content_tokens].tolist())
                self.assertEqual(recovered, source.tolist())
                self.assertEqual(observed, source.tolist() + [1])
                self.assertEqual(sum(f.document_end for f in fs), 1)

    def test_bos_short_documents_are_isolated(self):
        fs = [next(fragments(np.array(x), {"id": str(i)}, length=10, **SPARK_FRAGMENTS))
              for i, x in enumerate(([101, 102], [201, 202, 203]))]
        x, d = encode_pack(fs, length=10, pad=2)
        y, positions, seg = decode_pack(x, d, pad=2, eod=1, bos=0)
        self.assertEqual(x.tolist(), [0, 101, 102, 1, 0, 201, 202, 203, 1, 2])
        self.assertEqual(y.tolist(), [101, 102, 1, -100, 201, 202, 203, 1, -100, -100])
        self.assertEqual(positions.tolist()[:9], [0, 1, 2, 3, 0, 1, 2, 3, 4])
        self.assertFalse(causal_mask(seg, positions)[4:, :4].any())
        self.assertEqual(d['synthetic_tokens'], 2)
        self.assertEqual(d['content_tokens'], 5)

    def test_quota_cut_with_bos_masks_future_label(self):
        source = np.arange(100, 117, dtype=np.uint16)
        labels = []
        for f in fragments(source, {"id": "a"}, length=8, document_end=False, **SPARK_FRAGMENTS):
            x, d = encode_pack([f], length=8, pad=2)
            y, _, _ = decode_pack(x, d, pad=2, eod=1, bos=0)
            labels.extend(y[y >= 0].tolist())
        self.assertEqual(labels, source.tolist())

    def test_explicit_forbidden_ids_and_missing_bos(self):
        for token in (0, 1, 2, 3, 44124, 65536):
            with self.assertRaises(ValueError):
                list(fragments(np.array([100, token]), {}, **SPARK_FRAGMENTS))
        list(fragments(np.array([100, 31]), {}, **SPARK_FRAGMENTS))
        x, d = encode_pack(list(fragments(np.array([100, 101]), {}, length=8, **SPARK_FRAGMENTS)),
                           length=8, pad=2)
        x[0] = 7
        with self.assertRaises(ValueError):
            decode_pack(x, d, pad=2, eod=1, bos=0)

    def test_writer_records_contract_and_audits_bos(self):
        with tempfile.TemporaryDirectory() as temp:
            w = ShardWriter(temp, 'shard', length=8, audit_stride=1, contract=SPARK)
            fs = list(fragments(np.arange(100, 121, dtype=np.uint16), {"id": "row"},
                                length=8, **SPARK_FRAGMENTS))
            for p in best_fit(fs, length=8):
                w.add(p)
            receipt = w.close()
            self.assertEqual(receipt['token_contract'], {"eod": 1, "pad": 2, "bos": 0})
            self.assertEqual(receipt['content_tokens'], 21)
            self.assertEqual(receipt['synthetic_tokens'], 3)
            self.assertEqual(receipt['valid_targets'], 22)
        with tempfile.TemporaryDirectory() as temp:
            plain = ShardWriter(temp, 'shard', length=8).close()
            self.assertNotIn('token_contract', plain)


if __name__ == '__main__':
    unittest.main()
