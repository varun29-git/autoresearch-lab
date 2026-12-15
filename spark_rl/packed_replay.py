"""Recover whole, provenance-bound conversations from existing scored packs.

This does not retokenize data or waive tokenizer checks. A narrow compatibility
check is required before a new pack can be written under the active tokenizer.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def tokenizer_compatibility(original, active):
    """Allow only the reviewed <unk>-special metadata change; preserve all IDs."""
    a, b = copy.deepcopy(original), copy.deepcopy(active)
    for obj in (a, b):
        tokens = [t for t in obj.get('added_tokens', [])
                  if t.get('id') == 5 and t.get('content') == '<unk>']
        if len(tokens) != 1:
            raise ValueError('missing or ambiguous reviewed unknown token')
        tokens[0]['special'] = True
    if a != b:
        raise ValueError('tokenizer differs beyond the reviewed unknown-token metadata')
    return dict(compatible=True, id_mapping_unchanged=True,
                allowed_difference='id 5 <unk> special metadata only',
                unknown_token_rows_must_be_excluded=True)


def recover_conversation(inputs, segment, *, receipt_sha256, payload_sha256):
    """Copy complete document tokens and original assistant spans, without slicing labels."""
    if segment.get('document_offset') != 0 or not segment.get('document_end'):
        raise ValueError('only whole conversations may be replayed')
    doc = segment.get('document') or {}
    if not all(doc.get(k) for k in ('id', 'family', 'source', 'lang', 'mode')):
        raise ValueError('document identity is incomplete')
    start, end = segment['start'], segment['end']
    ids = [int(v) for v in inputs[start:end]]
    if segment.get('last_label') is not None:
        ids.append(int(segment['last_label']))
    if not ids or ids[0] != 0 or ids[-1] != 1 or len(ids) > 32768:
        raise ValueError('conversation must fit the native BOS/EOD context contract')
    if 5 in ids:
        raise ValueError('unknown-token row excluded from metadata-only compatibility')
    spans = segment.get('loss_spans')
    if not spans or any(not 0 < lo < hi <= len(ids) for lo, hi in spans):
        raise ValueError('missing or invalid assistant loss spans')
    if any(a[1] > b[0] for a, b in zip(spans, spans[1:])) or spans[-1][1] != len(ids):
        raise ValueError('overlapping spans or unscored final conversation closure')
    row = copy.deepcopy(doc)
    row.update(ids=ids, loss_spans=copy.deepcopy(spans),
               provenance=dict(doc.get('provenance') or {},
                               packed_receipt_sha256=receipt_sha256,
                               packed_payload_sha256=payload_sha256))
    return row


def iter_receipt_conversations(receipt_path, payload_root, *, original_tokenizer_sha256):
    import numpy as np
    from spark_cpt.data import local_path, decode

    receipt_path = Path(receipt_path)
    receipt = json.loads(receipt_path.read_text())
    if (receipt['tokenizer_sha256'] != original_tokenizer_sha256
            or receipt.get('token_contract') != dict(eod=1, pad=2, bos=0)
            or receipt['index_offsets_bind_to_sha256'] != receipt['index']['sha256']):
        raise ValueError('source receipt contract mismatch')
    paths = {}
    for key in ('payload', 'index', 'index_offsets'):
        spec = receipt[key]
        p = local_path(payload_root, spec)
        if p.stat().st_size != spec['bytes'] or sha256(p) != spec['sha256']:
            raise ValueError('source artifact differs: ' + str(p))
        paths[key] = p
    matrix = np.memmap(paths['payload'], dtype='<u2', mode='r').reshape(
        receipt['sequences'], receipt['sequence_length'])
    receipt_sha = sha256(receipt_path)
    count = 0
    with paths['index'].open() as stream:
        for i, line in enumerate(stream):
            descriptor = json.loads(line)
            targets, _, _ = decode(matrix[i], descriptor)
            if int((targets != -100).sum()) != descriptor['valid_targets']:
                raise ValueError('source assistant mask count differs')
            count += 1
            for segment in descriptor['segments']:
                try:
                    row = recover_conversation(matrix[i], segment,
                        receipt_sha256=receipt_sha, payload_sha256=receipt['payload']['sha256'])
                except ValueError as exc:
                    yield None, str(exc)
                else:
                    yield row, None
    if count != receipt['sequences']:
        raise ValueError('source index row count differs')
