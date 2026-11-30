"""Raw-text content encoder for a Hugging Face ``tokenizer.json`` artifact.

Added-token matching is removed from the pipeline: control strings that occur
literally in source text (``<think>``, end-of-sentence markers, chat roles)
encode as ordinary byte-level pieces, so document content never contains a
control ID. The model vocabulary, merges, pre-tokenizer and decoder are the
artifact's own. Every document is decoded and compared with its source text.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import platform

import numpy as np

EMPTY_NORMALIZERS = (None, {"type": "Sequence", "normalizers": []})


class HFContentEncoder:
    def __init__(self, path, *, expected_sha256):
        from tokenizers import Tokenizer, __version__
        raw = Path(path).read_bytes()
        self.sha256 = hashlib.sha256(raw).hexdigest()
        if self.sha256 != expected_sha256:
            raise ValueError("tokenizer artifact does not match the reviewed SHA-256")
        spec = json.loads(raw)
        if spec.get("normalizer") not in EMPTY_NORMALIZERS:
            raise ValueError("content encoder requires an identity normalizer for exact round trips")
        self.control_ids = sorted({int(t["id"]) for t in spec.get("added_tokens", [])})
        spec["added_tokens"] = []
        self._tokenizer = Tokenizer.from_str(json.dumps(spec))
        if self._tokenizer.get_vocab_size(with_added_tokens=False) > 65536:
            raise ValueError("uint16 content IDs require a vocabulary of at most 65,536")
        self._forbidden = np.asarray(self.control_ids, dtype=np.int64)
        self._version = __version__

    def encode_ids(self, texts):
        encodings = self._tokenizer.encode_batch(list(texts), add_special_tokens=False)
        ids = [e.ids for e in encodings]
        decoded = self._tokenizer.decode_batch(ids, skip_special_tokens=False)
        result = []
        for text, values, back in zip(texts, ids, decoded):
            if back != text:
                raise ValueError("content encoder round trip differs from source text")
            array = np.asarray(values, dtype=np.int64)
            if not len(array) or np.isin(array, self._forbidden).any():
                raise ValueError("content encoding is empty or contains a control ID")
            result.append(array.astype("<u2"))
        return result

    def encode_batch_bytes(self, texts):
        """One verified little-endian uint16 buffer per document, in order."""
        return [values.tobytes() for values in self.encode_ids(texts)]

    def identity(self):
        record = {
            "schema": 1, "encoder": "HFContentEncoder", "normalization": "none",
            "special_policy": "literal_text_no_automatic_special_ids",
            "tokenizer_sha256": self.sha256, "tokenizers_version": self._version,
            "python_version": platform.python_version(),
            "implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "control_token_ids": self.control_ids,
            "roundtrip_checked_per_document": True,
        }
        record["identity_sha256"] = hashlib.sha256(
            json.dumps(record, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        return record
