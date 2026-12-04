"""Data admission counts actual assistant targets rather than input slots."""
import pytest

from spark_cpt.qad_data import audit
from spark_cpt.test_sft_pack import packed, read_stage


def test_admission_counts_exact_assistant_spans(packed):
    rows, root, tokenizer_sha = packed
    count = 0
    for cap in (64, 128, 256):
        data, segments = read_stage(root, cap, tokenizer_sha)
        report, families = audit(data, {'cmath': 'math', 'chat2': 'agents_and_instructions'})
        assert report['unique_views'] == len(segments) == len(families)
        assert sum(report['targets_by_bucket'].values()) == report['scored_targets']
        count += report['scored_targets']
    assert count == sum(hi-lo for r in rows for lo, hi in r['loss_spans'])


def test_admission_rejects_unknown_sources_and_repeated_views(packed):
    _, root, tokenizer_sha = packed
    data, _ = read_stage(root, 64, tokenizer_sha)
    with pytest.raises(ValueError, match='unclassified'): audit(data, {})
    data.shards *= 2
    with pytest.raises(ValueError, match='duplicate training view'):
        audit(data, {'cmath': 'math', 'chat2': 'agents_and_instructions'})


def test_live_training_accounting_uses_the_same_cursor_and_masks(packed):
    from spark_cpt.qad_data import QADPackedData
    _, root, tokenizer_sha = packed
    data = QADPackedData(root/'stage-64'/'receipts', root/'stage-64'/'shards', seed='t',
        block_sequences=8, microbatch=1, world_size=2, rank=0, tokenizer_sha256=tokenizer_sha,
        source_map={'cmath': 'math', 'chat2': 'agents_and_instructions'})
    batches, counts, _ = data.update(0, 4)
    actual = sum(int((b['targets'] != -100).sum()) for b in batches)
    for prefix in ('bucket/', 'mode/', 'language/'):
        assert sum(v for k, v in counts.items() if k.startswith(prefix)) == actual == counts['targets']
    assert data.qad_counts is None
