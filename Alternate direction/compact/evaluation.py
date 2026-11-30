"""Revision-pinned, base-model likelihood evaluation with a CPU-only default."""

from __future__ import annotations

import hashlib
import json
import math
import platform
import resource
import time
from collections import defaultdict
from pathlib import Path

TARGET_LANGUAGES = ("hi", "bn", "mr", "ta", "te", "kn", "gu")
SUPPORTED_LANGUAGES = frozenset(TARGET_LANGUAGES + ("en",))
SUPPORTED_TASKS = frozenset(("mcq", "perplexity"))


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_evaluation_jsonl(path):
    records = []
    seen = set()
    with open(path, encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("task") not in SUPPORTED_TASKS:
                raise ValueError(f"line {line_number}: unsupported task {row.get('task')!r}")
            if row.get("language") not in SUPPORTED_LANGUAGES:
                raise ValueError(f"line {line_number}: unsupported language {row.get('language')!r}")
            if not row.get("id") or row["id"] in seen:
                raise ValueError(f"line {line_number}: missing or duplicate id")
            if not row.get("category"):
                raise ValueError(f"line {line_number}: category is required")
            seen.add(row["id"])
            if row["task"] == "mcq":
                choices = row.get("choices")
                answer = row.get("answer_index")
                if not row.get("prompt") or not isinstance(choices, list) or len(choices) < 2:
                    raise ValueError(f"line {line_number}: invalid MCQ prompt/choices")
                if not isinstance(answer, int) or not 0 <= answer < len(choices):
                    raise ValueError(f"line {line_number}: invalid answer_index")
                if any(not isinstance(choice, str) or not choice for choice in choices):
                    raise ValueError(f"line {line_number}: choices must be nonempty strings")
            elif not row.get("text"):
                raise ValueError(f"line {line_number}: perplexity text is required")
            records.append(row)
    if not records:
        raise ValueError("evaluation file contains no records")
    return records


def continuation_logprob(log_probs, token_ids, prompt_length):
    """Sum FP64 log-probabilities for target tokens after a prompt."""
    import numpy as np

    values = np.asarray(log_probs, dtype=np.float64)
    targets = np.asarray(token_ids, dtype=np.int64)
    if values.ndim != 2 or targets.ndim != 1 or values.shape[0] != len(targets):
        raise ValueError("expected aligned [sequence, vocabulary] probabilities and token IDs")
    if not 0 < prompt_length < len(targets):
        raise ValueError("continuation must be nonempty and prompt must precede it")
    positions = np.arange(prompt_length - 1, len(targets) - 1)
    return float(values[positions, targets[prompt_length:]].sum())


def conditional_logprob(model, tokenizer, prompt, continuation):
    import numpy as np
    import torch

    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    combined_ids = tokenizer.encode(prompt + continuation, add_special_tokens=False)
    if not prompt_ids or combined_ids[:len(prompt_ids)] != prompt_ids:
        raise ValueError("prompt is not an exact token prefix; add an explicit continuation boundary")
    if len(combined_ids) <= len(prompt_ids):
        raise ValueError("continuation produced no tokens")
    inputs = torch.tensor([combined_ids], dtype=torch.long, device="cpu")
    with torch.no_grad():
        logits = model(input_ids=inputs).logits[0].float()
    log_probs = torch.log_softmax(logits, dim=-1).cpu().numpy()
    targets = np.asarray(combined_ids[1:], dtype=np.int64)
    positions = np.arange(log_probs.shape[0] - 1)
    token_log_probs = log_probs[positions, targets]
    start = len(prompt_ids) - 1
    return float(token_log_probs[start:].sum(dtype=np.float64)), len(combined_ids) - len(prompt_ids)


def sequence_logprob(model, tokenizer, text):
    import numpy as np
    import torch

    token_ids = tokenizer.encode(text, add_special_tokens=False)
    if len(token_ids) < 2:
        raise ValueError("perplexity record needs at least two tokens")
    inputs = torch.tensor([token_ids], dtype=torch.long, device="cpu")
    with torch.no_grad():
        logits = model(input_ids=inputs).logits[0].float()
    log_probs = torch.log_softmax(logits, dim=-1).cpu().numpy()
    targets = np.asarray(token_ids[1:], dtype=np.int64)
    values = log_probs[np.arange(len(targets)), targets]
    return float(values.sum(dtype=np.float64)), len(targets)


def _peak_rss_bytes():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(rss if platform.system() == "Darwin" else rss * 1024)


def _empty_cell():
    return {"items": 0, "mcq_items": 0, "correct": 0, "logprob_sum": 0.0, "scored_tokens": 0}


def _finalize_cell(cell):
    result = dict(cell)
    if cell["scored_tokens"]:
        nll = -cell["logprob_sum"] / cell["scored_tokens"]
        result["nll_per_token"] = nll
        result["perplexity"] = math.exp(min(nll, 700.0))
    if cell["mcq_items"]:
        result["accuracy"] = cell["correct"] / cell["mcq_items"]
    result["logprob_sum"] = cell["logprob_sum"]
    return result


def evaluate_model(model, tokenizer, records, length_normalized_mcq=False):
    cells = defaultdict(_empty_cell)
    item_results = []
    for row in records:
        if row["task"] == "mcq":
            raw_scores = []
            token_counts = []
            for choice in row["choices"]:
                score, count = conditional_logprob(model, tokenizer, row["prompt"], choice)
                raw_scores.append(score)
                token_counts.append(count)
            scores = [score / count if length_normalized_mcq else score
                      for score, count in zip(raw_scores, token_counts)]
            prediction = max(range(len(scores)), key=scores.__getitem__)
            correct = int(prediction == row["answer_index"])
            for key in (("task", row["task"]), ("language", row["language"]),
                        ("category", row["category"]), ("language_category", row["language"], row["category"])):
                cell = cells[key]
                cell["items"] += 1
                cell["mcq_items"] += 1
                cell["correct"] += correct
                cell["logprob_sum"] += raw_scores[row["answer_index"]]
                cell["scored_tokens"] += token_counts[row["answer_index"]]
            item_results.append({"id": row["id"], "prediction": prediction, "correct": correct,
                                 "choice_logprobs": scores, "choice_tokens": token_counts})
        else:
            score, count = sequence_logprob(model, tokenizer, row["text"])
            for key in (("task", row["task"]), ("language", row["language"]),
                        ("category", row["category"]), ("language_category", row["language"], row["category"])):
                cell = cells[key]
                cell["items"] += 1
                cell["logprob_sum"] += score
                cell["scored_tokens"] += count
            item_results.append({"id": row["id"], "logprob": score, "scored_tokens": count})
    return {"items": item_results,
            "summary": {"|".join(key): _finalize_cell(value) for key, value in sorted(cells.items())},
            "mcq_score": "per_token" if length_normalized_mcq else "joint_continuation_logprob"}


def verify_local_snapshot(path, expected_sha256):
    """Hash every required file before attributing a local model to a pinned revision."""
    directory = Path(path)
    if not directory.is_dir() or not isinstance(expected_sha256, dict) or not expected_sha256:
        raise ValueError("local evaluation requires a snapshot directory and expected file hashes")
    actual = {}
    mismatches = []
    for name, expected in expected_sha256.items():
        file_path = directory / name
        if not file_path.is_file():
            mismatches.append(f"{name}: missing")
            continue
        digest = sha256_file(file_path)
        actual[name] = digest
        if digest != expected:
            mismatches.append(f"{name}: expected {expected}, got {digest}")
    if mismatches:
        raise ValueError("local snapshot does not match the pinned revision: " + "; ".join(mismatches))
    return actual


def run_hf_evaluation(repo_id, revision, dataset_path, output_path, *, allow_custom_code=False,
                      length_normalized_mcq=False, limit=None, local_files_only=False,
                      expected_snapshot_sha256=None):
    if len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
        raise ValueError("a full 40-character checkpoint revision is required")
    local_path = Path(repo_id)
    is_local_snapshot = local_path.exists()
    snapshot_hashes = (verify_local_snapshot(local_path, expected_snapshot_sha256)
                       if is_local_snapshot else None)
    revision_provenance = "local_snapshot_content_sha256_verified" if is_local_snapshot else "huggingface_full_commit"
    records = load_evaluation_jsonl(dataset_path)
    truncated = limit is not None and len(records) > limit
    if limit is not None:
        if limit < 1:
            raise ValueError("limit must be positive")
        records = records[:limit]
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as error:
        raise RuntimeError("Torch and Transformers are required for full-model evaluation") from error
    started = time.monotonic()
    tokenizer = AutoTokenizer.from_pretrained(repo_id, revision=revision,
                                              local_files_only=local_files_only)
    model = AutoModelForCausalLM.from_pretrained(
        repo_id, revision=revision, dtype=torch.bfloat16, device_map="cpu",
        trust_remote_code=allow_custom_code, local_files_only=local_files_only).eval()
    result = evaluate_model(model, tokenizer, records, length_normalized_mcq)
    result.update({
        "evidence": "measured_full_model_cpu_likelihood",
        "model": repo_id,
        "checkpoint_revision": revision,
        "revision_provenance": revision_provenance,
        "snapshot_sha256": snapshot_hashes,
        "device": "cpu",
        "dtype": "bfloat16",
        "trust_remote_code": allow_custom_code,
        "local_files_only": local_files_only,
        "dataset_path": str(dataset_path),
        "dataset_sha256": sha256_file(dataset_path),
        "item_count": len(records),
        "truncated": truncated,
        "wall_seconds": time.monotonic() - started,
        "peak_rss_bytes": _peak_rss_bytes(),
        "limitations": "Likelihood evaluation only; not generation, coding execution, QAT, or Android evidence.",
    })
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(output_path)
    return result
