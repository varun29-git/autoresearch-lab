"""Conservative, manifest-backed byte-level BPE vocabulary surgery.

The policy is structural, never frequency-based. Only tokens wholly inside explicitly
selected scripts are deletion candidates. Byte tokens, added tokens, ASCII, English,
target scripts, code, math, unknown scripts, and merge ancestors of retained tokens
are protected. Target sizes are checks, never instructions to force deletion.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import unicodedata
from typing import Any, Mapping, Sequence

from .tokenization import (
    TARGET_SCRIPTS,
    TokenizerSource,
    canonical_json_bytes,
    canonical_json_sha256,
    character_script,
    decode_byte_token,
    encode_byte_text,
    load_tokenizer,
    load_tokenizer_source,
    parse_merges,
    sha256_bytes,
    text_scripts,
    tokenizer_inventory,
    tokenizer_tokens,
)


class SurgeryError(ValueError):
    pass


class UnsafeTargetError(SurgeryError):
    pass


@dataclass(frozen=True)
class SurgeryPolicy:
    drop_scripts: tuple[str, ...] = ()
    protected_scripts: tuple[str, ...] = TARGET_SCRIPTS
    protected_tokens: tuple[str, ...] = ()
    add_tokens: tuple[str, ...] = ()
    target_size: int | None = None


@dataclass
class SurgeryResult:
    document: dict[str, Any]
    old_to_new: list[int | None]
    new_to_old: list[int | None]
    initializers: dict[int, tuple[int, ...]]
    manifest: dict[str, Any]

    def tokenizer_bytes(self) -> bytes:
        return canonical_json_bytes(self.document)

    def save(self, tokenizer_path: str | Path, manifest_path: str | Path,
             model_report: Mapping[str, Any] | None = None) -> None:
        if model_report is not None:
            self.manifest["model_remapping"] = deepcopy(dict(model_report))
        payload = self.tokenizer_bytes()
        tokenizer_path = Path(tokenizer_path)
        manifest_path = Path(manifest_path)
        tokenizer_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        tokenizer_path.write_bytes(payload)
        manifest_path.write_bytes(
            json.dumps(self.manifest, ensure_ascii=False, indent=2, sort_keys=True).encode("utf-8")
        )


@dataclass
class RemappedMatrices:
    embedding: Any
    lm_head: Any
    report: dict[str, Any]


def _validate_document(document: Mapping[str, Any]) -> dict[int, str]:
    if document.get("model", {}).get("type") != "BPE":
        raise SurgeryError("Only BPE tokenizer JSON is supported")
    serialized = json.dumps(document.get("pre_tokenizer", {}))
    if "ByteLevel" not in serialized:
        raise SurgeryError("A ByteLevel pre-tokenizer is required")
    tokens = tokenizer_tokens(document)
    if not tokens:
        raise SurgeryError("Tokenizer vocabulary is empty")
    if set(tokens) != set(range(max(tokens) + 1)):
        raise SurgeryError("Token IDs must be contiguous from zero for model remapping")
    outputs = {}
    for left, right in parse_merges(document):
        output = left + right
        if output in outputs and outputs[output] != (left, right):
            raise SurgeryError(f"Conflicting merges produce {output!r}")
        outputs[output] = (left, right)
    return tokens


def _math_or_symbol(decoded: str) -> bool:
    for char in decoded:
        if character_script(char) == "greek" or unicodedata.category(char) == "Sm":
            return True
    return False


def _deletion_candidates(document: Mapping[str, Any], tokens: Mapping[int, str],
                         policy: SurgeryPolicy) -> set[str]:
    drop_scripts = set(policy.drop_scripts)
    protected_scripts = set(policy.protected_scripts) | {"latin"}
    added_ids = {int(item["id"]) for item in document.get("added_tokens", [])}
    protected_strings = set(policy.protected_tokens)
    protected_strings.update(
        encode_byte_text(value) for value in policy.protected_tokens
    )
    candidates = set()
    for token_id, token in tokens.items():
        if token_id in added_ids or len(token) == 1 or token in protected_strings:
            continue
        decoded, valid = decode_byte_token(token)
        if not valid or decoded in policy.protected_tokens:
            continue
        scripts = text_scripts(decoded)
        if not scripts & drop_scripts:
            continue
        if scripts & (protected_scripts | {"ascii", "other"}):
            continue
        if _math_or_symbol(decoded):
            continue
        if scripts <= drop_scripts:
            candidates.add(token)
    return candidates


def _required_tokens(document: Mapping[str, Any], candidates: set[str]) -> set[str]:
    base_vocab = document["model"]["vocab"]
    merge_by_output = {
        left + right: (left, right) for left, right in parse_merges(document)
    }
    required = set(base_vocab) - candidates
    required.update(item["content"] for item in document.get("added_tokens", []))
    stack = list(required)
    while stack:
        token = stack.pop()
        for parent in merge_by_output.get(token, ()):
            if parent not in required:
                required.add(parent)
                stack.append(parent)
    return required


def _choose_addition_split(token: str, available: Mapping[str, int]) -> tuple[str, str]:
    choices = []
    for position in range(1, len(token)):
        left, right = token[:position], token[position:]
        if left not in available or right not in available:
            continue
        left_valid = decode_byte_token(left)[1]
        right_valid = decode_byte_token(right)[1]
        balance = min(len(left), len(right))
        choices.append((not (left_valid and right_valid), -balance, -len(left), position, left, right))
    if not choices:
        raise SurgeryError(
            f"Addition {decode_byte_token(token)[0]!r} has no safe two-subword split; "
            "add prerequisite tokens explicitly before it"
        )
    *_, left, right = min(choices)
    return left, right


def _manifest_policy(policy: SurgeryPolicy) -> dict[str, Any]:
    result = asdict(policy)
    result.update({
        "frequency_pruning": False,
        "ascii_english_code_protected": True,
        "greek_and_math_symbols_protected": True,
        "all_added_tokens_protected": True,
        "single_byte_tokens_protected": True,
        "unknown_scripts_protected": True,
        "merge_ancestors_of_retained_tokens_protected": True,
        "target_size_forces_deletion": False,
        "addition_rule": (
            "Explicit NFC Unicode strings, in policy order; each must have a safe "
            "two-subword split in the current vocabulary and is appended as one merge."
        ),
    })
    return result


def verify_bijectivity(original: Mapping[str, Any], surgical: Mapping[str, Any],
                       old_to_new: Sequence[int | None]) -> dict[str, int]:
    old_tokens = tokenizer_tokens(original)
    new_tokens = tokenizer_tokens(surgical)
    if len(old_to_new) != len(old_tokens):
        raise SurgeryError("Old-ID mapping length does not match original vocabulary")
    destinations = [new_id for new_id in old_to_new if new_id is not None]
    if len(destinations) != len(set(destinations)):
        raise SurgeryError("Old-ID mapping is not injective")
    retained_new_ids = set()
    for old_id, new_id in enumerate(old_to_new):
        if new_id is None:
            continue
        if new_id not in new_tokens or new_tokens[new_id] != old_tokens[old_id]:
            raise SurgeryError(f"Token mismatch for old ID {old_id}")
        retained_new_ids.add(new_id)
    added_new_ids = set(new_tokens) - retained_new_ids
    if set(new_tokens) != set(range(len(new_tokens))):
        raise SurgeryError("New token IDs are not contiguous")
    for added in surgical.get("added_tokens", []):
        old_id = next(
            (item["id"] for item in original.get("added_tokens", [])
             if item["content"] == added["content"]),
            None,
        )
        if old_id is not None and old_to_new[old_id] != added["id"]:
            raise SurgeryError(f"Added-token mapping mismatch for {added['content']!r}")
    return {
        "retained_old_ids": len(destinations),
        "new_or_unmapped_ids": len(added_new_ids),
        "new_vocab_size": len(new_tokens),
    }


def perform_surgery(source: str | Path | Mapping[str, Any], policy: SurgeryPolicy,
                    *, source_name: str | None = None) -> SurgeryResult:
    source_info: TokenizerSource = load_tokenizer_source(source)
    original = source_info.document
    tokens = _validate_document(original)
    candidates = _deletion_candidates(original, tokens, policy)
    required = _required_tokens(original, candidates)
    removed_tokens = candidates - required
    removed_ids = {token_id for token_id, token in tokens.items() if token in removed_tokens}
    kept_old_ids = [token_id for token_id in sorted(tokens) if token_id not in removed_ids]

    old_to_new: list[int | None] = [None] * len(tokens)
    new_to_old: list[int | None] = []
    new_tokens: dict[str, int] = {}
    for new_id, old_id in enumerate(kept_old_ids):
        old_to_new[old_id] = new_id
        new_to_old.append(old_id)
        new_tokens[tokens[old_id]] = new_id

    base_ids = {int(value) for value in original["model"]["vocab"].values()}
    document = deepcopy(original)
    document["model"]["vocab"] = {
        tokens[old_id]: old_to_new[old_id]
        for old_id in kept_old_ids if old_id in base_ids
    }
    original_merges = parse_merges(original)
    kept_merges = [
        (left, right) for left, right in original_merges
        if left not in removed_tokens and right not in removed_tokens
        and left + right not in removed_tokens
    ]
    additions = []
    initializers: dict[int, tuple[int, ...]] = {}
    merge_outputs = {left + right for left, right in kept_merges}
    for text in policy.add_tokens:
        if not text or text != unicodedata.normalize("NFC", text):
            raise SurgeryError(f"Added token must be nonempty NFC text: {text!r}")
        token = encode_byte_text(text)
        if token in new_tokens:
            additions.append({"text": text, "status": "already_present", "new_id": new_tokens[token]})
            continue
        left, right = _choose_addition_split(token, new_tokens)
        if token in merge_outputs:
            raise SurgeryError(f"A different merge already produces addition {text!r}")
        new_id = len(new_to_old)
        left_id, right_id = new_tokens[left], new_tokens[right]
        new_tokens[token] = new_id
        document["model"]["vocab"][token] = new_id
        new_to_old.append(None)
        initializers[new_id] = (left_id, right_id)
        kept_merges.append((left, right))
        merge_outputs.add(token)
        additions.append({
            "text": text,
            "status": "added",
            "new_id": new_id,
            "left_new_id": left_id,
            "right_new_id": right_id,
            "initialization": "subword_mean",
        })

    uses_string_merges = bool(original["model"].get("merges")) and isinstance(
        original["model"]["merges"][0], str
    )
    document["model"]["merges"] = [
        f"{left} {right}" if uses_string_merges else [left, right]
        for left, right in kept_merges
    ]
    document["added_tokens"] = sorted(
        [
            {**deepcopy(item), "id": old_to_new[int(item["id"])]}
            for item in original.get("added_tokens", [])
        ],
        key=lambda item: item["id"],
    )
    size = len(new_tokens)
    if policy.target_size is not None and size != policy.target_size:
        raise UnsafeTargetError(
            f"Policy yields {size} tokens, not requested {policy.target_size}; "
            "no forced deletion or padding was performed"
        )

    result = SurgeryResult(document, old_to_new, new_to_old, initializers, {})
    checks = verify_bijectivity(original, document, old_to_new)
    load_tokenizer(document)
    result.manifest = {
        "schema_version": 1,
        "operation": "reversible_byte_bpe_vocabulary_surgery",
        "source_name": source_name or source_info.name,
        "original": {
            "tokenizer_sha256": source_info.sha256,
            "tokenizer_canonical_json_sha256": source_info.canonical_sha256,
            **tokenizer_inventory(original),
        },
        "surgical": {
            "tokenizer_canonical_json_sha256": canonical_json_sha256(document),
            **tokenizer_inventory(document),
        },
        "policy": _manifest_policy(policy),
        "counts": {
            "direct_deletion_candidates": len(candidates),
            "protected_candidates_retained_for_dependencies": len(candidates & required),
            "removed_tokens": len(removed_tokens),
            "removed_merges": len(original_merges) - len(kept_merges) + len(additions) - sum(
                item["status"] == "already_present" for item in additions
            ),
            **checks,
        },
        "removed_old_ids": sorted(removed_ids),
        "id_mapping": {"old_to_new": old_to_new, "new_to_old": new_to_old},
        "added_token_ids": {
            item["content"]: item["id"] for item in document.get("added_tokens", [])
        },
        "additions": additions,
        "rollback": {
            "original_artifacts_required": True,
            "tokenizer_restore": "Verify original tokenizer SHA-256, then use original JSON.",
            "embedding_restore": (
                "Original checkpoint is required: removed embedding rows cannot be "
                "reconstructed from a pruned matrix or this mapping."
            ),
        },
    }
    return result


def compare_target_sizes(source: str | Path | Mapping[str, Any], policy: SurgeryPolicy,
                         targets: Sequence[int] = (65536, 96 * 1024, 128 * 1024)) -> dict[str, Any]:
    if policy.target_size is not None:
        raise SurgeryError("Target-size comparison requires policy.target_size=None")
    result = perform_surgery(source, policy)
    size = len(result.new_to_old)
    entries = []
    for target in targets:
        if size == target:
            status = "exact"
        elif size < target:
            status = "needs_explicit_evidenced_additions"
        else:
            status = "needs_additional_evidenced_pruning"
        entries.append({
            "target_size": target,
            "achieved_size_without_forcing": size,
            "status": status,
            "additional_deletions_needed": max(0, size - target),
            "additional_tokens_needed": max(0, target - size),
            "unsafe_deletion_performed": False,
        })
    return {
        "achieved_size": size,
        "targets": entries,
        "policy": _manifest_policy(policy),
        "tokenizer_sha256": result.manifest["original"]["tokenizer_sha256"],
    }


def verify_protected_equivalence(original: Mapping[str, Any], surgical: Mapping[str, Any],
                                 old_to_new: Sequence[int | None],
                                 texts: Sequence[str]) -> dict[str, Any]:
    old_tokenizer = load_tokenizer(original)
    new_tokenizer = load_tokenizer(surgical)
    checked_encodings = 0
    for text in texts:
        for add_special_tokens in (False, True):
            old = old_tokenizer.encode(text, add_special_tokens=add_special_tokens)
            new = new_tokenizer.encode(text, add_special_tokens=add_special_tokens)
            if old.tokens != new.tokens:
                raise SurgeryError(f"Protected token strings changed for {text!r}")
            expected = [old_to_new[token_id] for token_id in old.ids]
            if expected != new.ids:
                raise SurgeryError(f"Protected ID remapping changed for {text!r}")
            old_decoded = old_tokenizer.decode(old.ids, skip_special_tokens=False)
            new_decoded = new_tokenizer.decode(new.ids, skip_special_tokens=False)
            if old_decoded != new_decoded:
                raise SurgeryError(f"Protected decode changed for {text!r}")
            checked_encodings += 1
    return {
        "texts": len(texts),
        "encodings_checked": checked_encodings,
        "token_strings_equivalent": True,
        "decode_equivalent": True,
        "id_remapping_equivalent": True,
    }


def restore_original_tokenizer(source: str | Path | Mapping[str, Any],
                               manifest: Mapping[str, Any]) -> dict[str, Any]:
    source_info = load_tokenizer_source(source)
    expected = manifest["original"]["tokenizer_sha256"]
    if source_info.sha256 != expected:
        raise SurgeryError(
            f"Original tokenizer hash mismatch: expected {expected}, got {source_info.sha256}"
        )
    return deepcopy(source_info.document)


def model_mapping_for_checkpoint(
    result: SurgeryResult,
    original_model_vocab_size: int,
    declared_tokens: Mapping[int, Mapping[str, Any] | str] | None = None,
    *,
    allow_unassigned_padding: bool = False,
) -> list[int | None]:
    """Map model rows while preserving config-declared tokens and removing only true padding."""
    original_tokenizer_size = len(result.old_to_new)
    if original_model_vocab_size < original_tokenizer_size:
        raise SurgeryError("Checkpoint vocabulary is smaller than the tokenizer ID space")
    mapping = list(result.old_to_new) + [None] * (original_model_vocab_size - original_tokenizer_size)
    declarations = sorted((int(old_id), value) for old_id, value in (declared_tokens or {}).items())
    existing_contents = set(tokenizer_tokens(result.document).values())
    preserved = []
    for old_id, value in declarations:
        if not 0 <= old_id < original_model_vocab_size or old_id < original_tokenizer_size:
            raise SurgeryError(f"Declared checkpoint token ID {old_id} is outside the reserved tail")
        record = {"content": value} if isinstance(value, str) else deepcopy(dict(value))
        content = record.get("content")
        if not content or content in existing_contents:
            raise SurgeryError(f"Declared checkpoint token has missing/duplicate content: {content!r}")
        new_id = len(result.new_to_old)
        record["id"] = new_id
        mapping[old_id] = new_id
        result.new_to_old.append(old_id)
        result.document.setdefault("added_tokens", []).append(record)
        existing_contents.add(content)
        preserved.append({"old_id": old_id, "new_id": new_id, "content": content})
    padding_rows_removed = sum(item is None for item in mapping[original_tokenizer_size:])
    if padding_rows_removed and not allow_unassigned_padding:
        raise SurgeryError(
            f"{padding_rows_removed} unassigned rows remain; declare tokens or explicitly allow padding removal"
        )
    result.document["added_tokens"].sort(key=lambda item: item["id"])
    load_tokenizer(result.document)
    result.manifest["surgical"].update({
        "tokenizer_canonical_json_sha256": canonical_json_sha256(result.document),
        **tokenizer_inventory(result.document),
    })
    result.manifest["counts"]["new_vocab_size"] = len(result.new_to_old)
    result.manifest["counts"]["retained_old_ids"] = sum(item is not None for item in mapping)
    result.manifest["id_mapping"]["old_to_new"] = mapping
    result.manifest["added_token_ids"] = {
        item["content"]: item["id"] for item in result.document.get("added_tokens", [])
    }
    result.manifest["checkpoint_remapping"] = {
        "original_model_vocab_size": original_model_vocab_size,
        "new_model_vocab_size": len(result.new_to_old),
        "unmapped_tokenizer_or_padding_rows": sum(item is None for item in mapping),
        "declared_checkpoint_tokens_preserved": preserved,
        "padding_rows_removed": padding_rows_removed,
        "allow_unassigned_padding": allow_unassigned_padding,
    }
    return mapping


def remap_tokenizer_config(config: Mapping[str, Any], old_to_new: Sequence[int | None]) -> dict[str, Any]:
    """Remap added_tokens_decoder IDs without changing token strings or template semantics."""
    remapped = deepcopy(dict(config))
    decoder = config.get("added_tokens_decoder")
    if decoder is not None:
        updated = {}
        for raw_old_id, value in decoder.items():
            old_id = int(raw_old_id)
            if old_id >= len(old_to_new) or old_to_new[old_id] is None:
                raise SurgeryError(f"Tokenizer-config token {old_id} was removed")
            record = deepcopy(dict(value))
            record["id"] = old_to_new[old_id]
            updated[str(old_to_new[old_id])] = record
        remapped["added_tokens_decoder"] = updated
    return remapped


def _array_sha256(array: Any) -> str:
    import numpy as np
    return sha256_bytes(np.ascontiguousarray(array).tobytes())


def _remap_matrix(matrix: Any, old_to_new: Sequence[int | None], new_size: int,
                  new_row_sources: Mapping[int, Sequence[int]]) -> tuple[Any, list[dict[str, Any]]]:
    import numpy as np
    source = np.asarray(matrix)
    if source.ndim != 2 or source.shape[0] != len(old_to_new):
        raise SurgeryError(
            f"Expected matrix shape ({len(old_to_new)}, hidden), got {source.shape}"
        )
    output = np.empty((new_size, source.shape[1]), dtype=source.dtype)
    retained_sources = []
    for old_id, new_id in enumerate(old_to_new):
        if new_id is not None:
            output[new_id] = source[old_id]
            retained_sources.append(old_id)
    fallback = (
        np.asarray(source[retained_sources], dtype=np.float64).mean(axis=0)
        if retained_sources else np.zeros(source.shape[1], dtype=np.float64)
    )
    initialization = []
    pending = set(range(new_size)) - {new_id for new_id in old_to_new if new_id is not None}

    def initialize(new_id: int, active: set[int]) -> str:
        if new_id not in pending:
            return "copied"
        if new_id in active:
            raise SurgeryError("Cyclic new-row initialization dependencies")
        sources = tuple(new_row_sources.get(new_id, ()))
        if any(token_id < 0 or token_id >= new_size for token_id in sources):
            raise SurgeryError(f"Invalid source row for new ID {new_id}")
        for token_id in sources:
            if token_id in pending:
                initialize(token_id, active | {new_id})
        if sources:
            value = np.asarray(output[list(sources)], dtype=np.float64).mean(axis=0)
            method = "subword_mean"
        else:
            value = fallback
            method = "retained_vocabulary_mean_fallback" if retained_sources else "zeros_fallback"
        output[new_id] = value.astype(source.dtype)
        initialization.append({"new_id": new_id, "source_new_ids": list(sources), "method": method})
        pending.remove(new_id)
        return method

    for new_id in sorted(list(pending)):
        initialize(new_id, set())
    return output, sorted(initialization, key=lambda item: item["new_id"])


def remap_model_matrices(embedding: Any, old_to_new: Sequence[int | None], new_size: int,
                         new_row_sources: Mapping[int, Sequence[int]] | None = None,
                         *, lm_head: Any | None = None, tied: bool) -> RemappedMatrices:
    import numpy as np
    new_row_sources = new_row_sources or {}
    if tied:
        if lm_head is not None and not np.array_equal(embedding, lm_head):
            raise SurgeryError("Tied embedding and lm_head matrices must be identical")
        remapped = _remap_matrix(embedding, old_to_new, new_size, new_row_sources)
        output_embedding = output_lm_head = remapped[0]
        embedding_init = lm_head_init = remapped[1]
    else:
        if lm_head is None:
            raise SurgeryError("Untied remapping requires a separate lm_head matrix")
        remapped_embedding = _remap_matrix(embedding, old_to_new, new_size, new_row_sources)
        remapped_lm_head = _remap_matrix(lm_head, old_to_new, new_size, new_row_sources)
        output_embedding, embedding_init = remapped_embedding
        output_lm_head, lm_head_init = remapped_lm_head
    report = {
        "tied": tied,
        "old_rows": len(old_to_new),
        "new_rows": new_size,
        "hidden_size": int(output_embedding.shape[1]),
        "embedding": {
            "original_sha256": _array_sha256(embedding),
            "remapped_sha256": _array_sha256(output_embedding),
            "initializers": embedding_init,
        },
        "lm_head": {
            "original_sha256": _array_sha256(embedding if tied else lm_head),
            "remapped_sha256": _array_sha256(output_lm_head),
            "initializers": lm_head_init,
        },
        "rollback_requires_original_checkpoint": True,
    }
    return RemappedMatrices(output_embedding, output_lm_head, report)


def remap_model_config(config: Mapping[str, Any], old_to_new: Sequence[int | None],
                       surgical: Mapping[str, Any]) -> dict[str, Any]:
    remapped = deepcopy(dict(config))
    remapped["vocab_size"] = len(tokenizer_tokens(surgical))
    special_keys = ("bos_token_id", "eos_token_id", "pad_token_id", "unk_token_id")
    for key in special_keys:
        value = config.get(key)
        if isinstance(value, int):
            new_value = old_to_new[value]
            if new_value is None:
                raise SurgeryError(f"Model special token {key}={value} was removed")
            remapped[key] = new_value
        elif isinstance(value, list):
            new_values = [old_to_new[item] for item in value]
            if any(item is None for item in new_values):
                raise SurgeryError(f"A model special token in {key} was removed")
            remapped[key] = new_values
    return remapped


def validate_model_compatibility(config: Mapping[str, Any], matrices: RemappedMatrices,
                                 surgical: Mapping[str, Any]) -> dict[str, Any]:
    expected = len(tokenizer_tokens(surgical))
    if config.get("vocab_size") != expected:
        raise SurgeryError("Model config vocab_size does not match surgical tokenizer")
    if matrices.embedding.shape[0] != expected or matrices.lm_head.shape[0] != expected:
        raise SurgeryError("Model matrix rows do not match surgical tokenizer")
    if matrices.report["tied"] and matrices.embedding is not matrices.lm_head:
        raise SurgeryError("Tied model weights are not shared")
    return {
        "vocab_size": expected,
        "embedding_rows": int(matrices.embedding.shape[0]),
        "lm_head_rows": int(matrices.lm_head.shape[0]),
        "tied": matrices.report["tied"],
        "compatible": True,
    }
