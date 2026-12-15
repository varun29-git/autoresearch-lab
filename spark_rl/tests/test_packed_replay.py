import copy
import pytest
from spark_rl.packed_replay import recover_conversation, tokenizer_compatibility


def test_tokenizer_exception_preserves_everything_except_reviewed_metadata():
    old = dict(model=dict(vocab={'a': 4}), added_tokens=[dict(id=5, content='<unk>', special=False)])
    new = copy.deepcopy(old)
    new['added_tokens'][0]['special'] = True
    assert tokenizer_compatibility(old, new)['id_mapping_unchanged']
    new['model']['vocab']['a'] = 6
    with pytest.raises(ValueError):
        tokenizer_compatibility(old, new)


def test_recovery_preserves_full_tokens_labels_and_provenance():
    seg = dict(start=0, end=4, document_offset=0, document_end=True, last_label=None,
               loss_spans=[[2, 4]], document=dict(id='a', family='origin', source='code',
                                               lang='en', mode='off', provenance=dict(revision='pinned')))
    row = recover_conversation([0, 4, 6, 1, 2, 2], seg,
                               receipt_sha256='receipt', payload_sha256='payload')
    assert row['ids'] == [0, 4, 6, 1] and row['loss_spans'] == [[2, 4]]
    assert row['provenance']['revision'] == 'pinned'
    assert row['provenance']['packed_payload_sha256'] == 'payload'
    assert 'ids' not in seg['document']
    for change in [dict(document_offset=2), dict(document_end=False), dict(loss_spans=[[2, 3]])]:
        with pytest.raises(ValueError):
            recover_conversation([0, 4, 6, 1], dict(seg, **change),
                                 receipt_sha256='r', payload_sha256='p')
    with pytest.raises(ValueError):
        recover_conversation([0, 4, 5, 1], seg, receipt_sha256='r', payload_sha256='p')
