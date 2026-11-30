from copy import deepcopy

from compact.tokenization import (
    BYTE_DECODER,
    BYTE_ENCODER,
    audit_tokenizer,
    decode_byte_token,
    encode_byte_text,
    measure_samples,
    script_coverage,
    tokenizer_inventory,
)


def _add_merge(vocab, merges, left, right):
    output = left + right
    assert left in vocab and right in vocab
    if output not in vocab:
        vocab[output] = len(vocab)
    merges.append([left, right])
    return output


def _add_character(vocab, merges, char):
    parts = list(encode_byte_text(char))
    current = parts[0]
    for part in parts[1:]:
        current = _add_merge(vocab, merges, current, part)
    assert decode_byte_token(current) == (char, True)


def synthetic_tokenizer():
    vocab = {BYTE_ENCODER[value]: value for value in range(256)}
    merges = []
    ab = _add_merge(vocab, merges, "a", "b")
    assert ab == "ab"
    th = _add_merge(vocab, merges, "t", "h")
    the = _add_merge(vocab, merges, th, "e")
    _add_merge(vocab, merges, "Ġ", the)
    _add_merge(vocab, merges, "=", "=")
    for char in "ह中文λ∑":
        _add_character(vocab, merges, char)
    _add_merge(vocab, merges, encode_byte_text("中"), encode_byte_text("文"))
    added = [
        {
            "id": len(vocab),
            "content": "<s>",
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        },
        {
            "id": len(vocab) + 1,
            "content": "<pad>",
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        },
        {
            "id": len(vocab) + 2,
            "content": "<unused>",
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": False,
        },
    ]
    return {
        "version": "1.0",
        "normalizer": None,
        "pre_tokenizer": {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": False,
            "use_regex": False,
        },
        "post_processor": {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": False,
            "use_regex": False,
        },
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": False,
            "use_regex": False,
        },
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": True,
            "vocab": vocab,
            "merges": merges,
        },
        "added_tokens": added,
    }


def test_byte_mapping_and_inventory_cover_mixed_unicode():
    document = synthetic_tokenizer()
    text = "हस्तinax ∑ 中文"
    assert decode_byte_token(encode_byte_text(text)) == (text, True)
    assert all(BYTE_DECODER[BYTE_ENCODER[value]] == value for value in range(256))
    inventory = tokenizer_inventory(document)
    assert inventory["base_vocab_tokens"] == len(document["model"]["vocab"])
    assert inventory["added_token_records"] == 3
    assert inventory["special_added_tokens"] == 2
    assert inventory["total_unique_tokens"] == len(document["model"]["vocab"]) + 3


def test_metrics_have_explicit_byte_word_and_fragmentation_definitions():
    from compact.tokenization import load_tokenizer
    tokenizer = load_tokenizer(synthetic_tokenizer())
    samples = [{"language": "English", "categories": ["smoke"], "text": "ta a"}]
    report = measure_samples(tokenizer, samples)
    metrics = report["overall"]
    assert metrics["tokens"] == 4
    assert metrics["utf8_bytes"] == 4
    assert metrics["whitespace_words"] == 2
    assert metrics["fragmented_words"] == 1
    assert metrics["tokens_per_byte"] == 1.0
    assert metrics["tokens_per_word"] == 2.0
    assert metrics["bytes_per_token"] == 1.0
    assert metrics["fragmentation"] == 0.5
    assert report["by_language"]["English"] == metrics
    assert report["by_category"]["smoke"] == metrics


def test_script_coverage_distinguishes_exact_character_tokens_from_fallback():
    document = synthetic_tokenizer()
    report = script_coverage(
        document,
        [{"text": "ह 中"}],
        scripts=("devanagari", "cjk"),
    )
    assert report["devanagari"]["observed_character_coverage"] == 1.0
    assert report["cjk"]["observed_character_coverage"] == 1.0
    assert report["devanagari"]["uncovered_observed_characters"] == ""
    assert report["cjk"]["vocabulary_single_character_tokens"] == 2


def test_audit_aggregates_languages_and_categories_without_special_tokens():
    document = synthetic_tokenizer()
    corpus = {
        "samples": [
            {"language": "Hindi", "categories": ["language", "protected"], "text": "ह"},
            {"language": "English", "categories": ["code", "protected"], "text": "=="},
        ]
    }
    report = audit_tokenizer(document, corpus)
    assert report["metrics"]["overall"]["samples"] == 2
    assert report["metrics"]["overall"]["tokens"] == 2
    assert report["metrics"]["by_category"]["code"]["tokens"] == 1
    assert "fragmentation" in report["metric_definitions"]


def test_overlapping_added_and_base_token_is_counted_once():
    document = deepcopy(synthetic_tokenizer())
    special = document["added_tokens"][0]
    document["model"]["vocab"][special["content"]] = special["id"]
    inventory = tokenizer_inventory(document)
    assert inventory["total_unique_tokens"] == inventory["maximum_token_id"] + 1
    assert inventory["base_vocab_tokens"] == len(document["model"]["vocab"])
