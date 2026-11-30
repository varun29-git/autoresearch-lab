from copy import deepcopy
import json

import numpy as np
import pytest

from compact.tokenization import (
    encode_byte_text,
    load_tokenizer,
    tokenizer_tokens,
)
from compact.vocab import (
    SurgeryError,
    SurgeryPolicy,
    UnsafeTargetError,
    compare_target_sizes,
    model_mapping_for_checkpoint,
    perform_surgery,
    remap_model_config,
    remap_model_matrices,
    remap_tokenizer_config,
    restore_original_tokenizer,
    validate_model_compatibility,
    verify_bijectivity,
    verify_protected_equivalence,
)
from test_tokenization import synthetic_tokenizer


def _old_id(document, text):
    return document["model"]["vocab"][encode_byte_text(text)]


def test_pruning_cascades_merges_and_preserves_specials_and_protected_text(tmp_path):
    original = synthetic_tokenizer()
    result = perform_surgery(original, SurgeryPolicy(drop_scripts=("cjk",)))
    for text in ("中", "文", "中文"):
        assert result.old_to_new[_old_id(original, text)] is None
    assert result.manifest["counts"]["removed_tokens"] == 3
    assert result.manifest["counts"]["removed_merges"] == 3
    assert result.manifest["policy"]["frequency_pruning"] is False
    assert len(result.new_to_old) == len(result.old_to_new) - 3

    old_added = {item["content"]: item["id"] for item in original["added_tokens"]}
    new_added = {item["content"]: item["id"] for item in result.document["added_tokens"]}
    for content, old_id in old_added.items():
        assert new_added[content] == result.old_to_new[old_id]
    equivalence = verify_protected_equivalence(
        original,
        result.document,
        result.old_to_new,
        ["the ==", "ह λ ∑", "<s> the"],
    )
    assert equivalence["token_strings_equivalent"]
    assert equivalence["decode_equivalent"]
    assert verify_bijectivity(original, result.document, result.old_to_new)["new_vocab_size"] == len(
        result.new_to_old
    )

    config = {
        "vocab_size": len(result.old_to_new),
        "bos_token_id": old_added["<s>"],
        "eos_token_id": [old_added["<pad>"]],
        "pad_token_id": old_added["<pad>"],
        "hidden_size": 2,
    }
    remapped_config = remap_model_config(config, result.old_to_new, result.document)
    assert remapped_config["bos_token_id"] == new_added["<s>"]
    assert remapped_config["eos_token_id"] == [new_added["<pad>"]]
    assert remapped_config["hidden_size"] == 2

    tokenizer_path = tmp_path / "surgical_tokenizer.json"
    manifest_path = tmp_path / "surgery_manifest.json"
    result.save(tokenizer_path, manifest_path)
    manifest = json.loads(manifest_path.read_text())
    restored = restore_original_tokenizer(original, manifest)
    assert restored == original
    assert json.loads(tokenizer_path.read_text()) == result.document
    manifest["original"]["tokenizer_sha256"] = "0" * 64
    with pytest.raises(SurgeryError, match="hash mismatch"):
        restore_original_tokenizer(original, manifest)


def test_merge_ancestors_of_explicitly_protected_token_cannot_be_pruned():
    original = synthetic_tokenizer()
    result = perform_surgery(
        original,
        SurgeryPolicy(drop_scripts=("cjk",), protected_tokens=("中文",)),
    )
    assert result.manifest["counts"]["direct_deletion_candidates"] == 2
    assert result.manifest["counts"]["protected_candidates_retained_for_dependencies"] == 2
    assert result.manifest["counts"]["removed_tokens"] == 0
    assert all(result.old_to_new[_old_id(original, text)] is not None for text in ("中", "文", "中文"))


def test_addition_tied_initialization_and_model_compatibility():
    original = synthetic_tokenizer()
    result = perform_surgery(original, SurgeryPolicy(add_tokens=("λx", "λxq")))
    new_id = len(result.old_to_new)
    left_id = result.document["model"]["vocab"][encode_byte_text("λ")]
    right_id = result.document["model"]["vocab"][encode_byte_text("x")]
    q_id = result.document["model"]["vocab"]["q"]
    assert result.initializers == {new_id: (left_id, right_id), new_id + 1: (new_id, q_id)}
    surgical = load_tokenizer(result.document)
    assert surgical.encode("λx", add_special_tokens=False).tokens == [encode_byte_text("λx")]
    assert surgical.encode("λxq", add_special_tokens=False).tokens == [encode_byte_text("λxq")]

    rng = np.random.default_rng(41)
    embedding = rng.normal(size=(len(result.old_to_new), 3))
    matrices = remap_model_matrices(
        embedding,
        result.old_to_new,
        len(result.new_to_old),
        result.initializers,
        lm_head=embedding.copy(),
        tied=True,
    )
    assert matrices.embedding is matrices.lm_head
    expected = embedding[[_old_id(original, "λ"), _old_id(original, "x")]].mean(axis=0)
    np.testing.assert_allclose(matrices.embedding[new_id], expected)
    np.testing.assert_allclose(
        matrices.embedding[new_id + 1], (expected + embedding[_old_id(original, "q")]) / 2
    )
    for old_id, remapped_id in enumerate(result.old_to_new):
        np.testing.assert_array_equal(matrices.embedding[remapped_id], embedding[old_id])

    config = remap_model_config(
        {"vocab_size": len(result.old_to_new), "bos_token_id": original["added_tokens"][0]["id"]},
        result.old_to_new,
        result.document,
    )
    assert validate_model_compatibility(config, matrices, result.document)["compatible"]


def test_untied_embedding_and_lm_head_have_independent_subword_means():
    original = synthetic_tokenizer()
    result = perform_surgery(original, SurgeryPolicy(drop_scripts=("cjk",), add_tokens=("λx",)))
    old_size = len(result.old_to_new)
    new_id = len(result.new_to_old) - 1
    embedding = np.stack((np.arange(old_size), np.arange(old_size) + 0.25), axis=1)
    lm_head = np.stack((1000 + np.arange(old_size), 2000 + np.arange(old_size)), axis=1).astype(float)
    matrices = remap_model_matrices(
        embedding,
        result.old_to_new,
        len(result.new_to_old),
        result.initializers,
        lm_head=lm_head,
        tied=False,
    )
    left_old, right_old = _old_id(original, "λ"), _old_id(original, "x")
    np.testing.assert_allclose(matrices.embedding[new_id], embedding[[left_old, right_old]].mean(axis=0))
    np.testing.assert_allclose(matrices.lm_head[new_id], lm_head[[left_old, right_old]].mean(axis=0))
    assert matrices.embedding is not matrices.lm_head
    for old_id, remapped_id in enumerate(result.old_to_new):
        if remapped_id is not None:
            np.testing.assert_array_equal(matrices.embedding[remapped_id], embedding[old_id])
            np.testing.assert_array_equal(matrices.lm_head[remapped_id], lm_head[old_id])


def test_new_row_fallback_is_deterministic_and_zero_without_retained_rows():
    embedding = np.array([[0.0, 2.0], [2.0, 4.0], [100.0, 100.0]])
    lm_head = embedding + 10
    matrices = remap_model_matrices(
        embedding, [0, 1, None], 3, lm_head=lm_head, tied=False
    )
    np.testing.assert_array_equal(matrices.embedding[2], np.array([1.0, 3.0]))
    np.testing.assert_array_equal(matrices.lm_head[2], np.array([11.0, 13.0]))
    assert matrices.report["embedding"]["initializers"][0]["method"] == (
        "retained_vocabulary_mean_fallback"
    )
    zeros = remap_model_matrices(embedding[:2], [None, None], 2, tied=True)
    np.testing.assert_array_equal(zeros.embedding, np.zeros((2, 2)))
    assert all(
        item["method"] == "zeros_fallback" for item in zeros.report["embedding"]["initializers"]
    )


def test_target_comparison_never_forces_deletion_or_padding():
    original = synthetic_tokenizer()
    size = len(tokenizer_tokens(original))
    report = compare_target_sizes(original, SurgeryPolicy(), targets=(size, size - 1, size + 1))
    assert [entry["status"] for entry in report["targets"]] == [
        "exact",
        "needs_additional_evidenced_pruning",
        "needs_explicit_evidenced_additions",
    ]
    assert all(not entry["unsafe_deletion_performed"] for entry in report["targets"])
    with pytest.raises(UnsafeTargetError, match="no forced deletion or padding"):
        perform_surgery(original, SurgeryPolicy(target_size=1))
    with pytest.raises(SurgeryError, match="no safe two-subword split"):
        perform_surgery(original, SurgeryPolicy(add_tokens=("qλq",)))


def test_overlapping_base_and_added_tokens_keep_their_id_mapping():
    original = deepcopy(synthetic_tokenizer())
    special = original["added_tokens"][0]
    original["model"]["vocab"][special["content"]] = special["id"]
    result = perform_surgery(original, SurgeryPolicy(drop_scripts=("cjk",)))
    assert result.old_to_new[special["id"]] is not None
    assert tokenizer_tokens(result.document)[result.old_to_new[special["id"]]] == special["content"]
    verify_protected_equivalence(original, result.document, result.old_to_new, ["<s> ह == λ"])


def test_checkpoint_padding_rows_are_explicitly_removed_from_qwen_style_mapping():
    original = synthetic_tokenizer()
    result = perform_surgery(original, SurgeryPolicy())
    old_size = len(result.old_to_new)
    with pytest.raises(SurgeryError, match="unassigned rows remain"):
        model_mapping_for_checkpoint(result, old_size + 271)
    mapping = model_mapping_for_checkpoint(result, old_size + 271, allow_unassigned_padding=True)
    assert len(mapping) == old_size + 271
    assert mapping[old_size:] == [None] * 271
    assert result.manifest["checkpoint_remapping"]["padding_rows_removed"] == 271
    embedding = np.arange((old_size + 271) * 2).reshape(old_size + 271, 2)
    matrices = remap_model_matrices(embedding, mapping, len(result.new_to_old), tied=True)
    np.testing.assert_array_equal(matrices.embedding, embedding[:old_size])
    config = remap_model_config(
        {"vocab_size": old_size + 271, "bos_token_id": original["added_tokens"][0]["id"]},
        mapping,
        result.document,
    )
    assert validate_model_compatibility(config, matrices, result.document)["compatible"]


def test_qwen_config_declared_tokens_are_not_misclassified_as_padding():
    original = synthetic_tokenizer()
    result = perform_surgery(original, SurgeryPolicy())
    old_size = len(result.old_to_new)
    contents = ["<tool_response>", "</tool_response>", "<think>", "</think>"]
    declared = {old_size + index: {
        "content": content, "single_word": False, "lstrip": False, "rstrip": False,
        "normalized": False, "special": False,
    } for index, content in enumerate(contents)}
    mapping = model_mapping_for_checkpoint(
        result, old_size + 271, declared, allow_unassigned_padding=True)
    assert result.manifest["checkpoint_remapping"]["padding_rows_removed"] == 267
    assert result.manifest["counts"]["new_vocab_size"] == len(result.new_to_old)
    assert result.manifest["id_mapping"]["old_to_new"] == mapping
    assert result.manifest["counts"]["retained_old_ids"] == old_size + 4
    embedding = np.arange((old_size + 271) * 2).reshape(old_size + 271, 2)
    matrices = remap_model_matrices(embedding, mapping, len(result.new_to_old), tied=True)
    for index, content in enumerate(contents):
        old_id = old_size + index
        new_id = mapping[old_id]
        assert new_id is not None
        np.testing.assert_array_equal(matrices.embedding[new_id], embedding[old_id])
        assert result.document["added_tokens"][-4 + index]["content"] == content
        assert result.document["added_tokens"][-4 + index]["id"] == new_id
    tokenizer_config = remap_tokenizer_config(
        {"added_tokens_decoder": {str(old_size): declared[old_size]}}, mapping)
    assert tokenizer_config["added_tokens_decoder"][str(mapping[old_size])]["content"] == contents[0]
    config = remap_model_config({"vocab_size": old_size + 271}, mapping, result.document)
    assert validate_model_compatibility(config, matrices, result.document)["compatible"]
