#!/usr/bin/env python3
"""Run the pinned A→B→C tokenizer smoke audit on original handcrafted text."""

from __future__ import annotations

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import sys
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from compact.tokenization import (  # noqa: E402
    audit_tokenizer,
    canonical_json_sha256,
    load_tokenizer_source,
    sha256_bytes,
)
from compact.vocab import (  # noqa: E402
    SurgeryPolicy,
    perform_surgery,
    verify_protected_equivalence,
)
from compact.provenance import source_provenance  # noqa: E402


CANDIDATES = (
    {
        "label": "A",
        "repository": "Qwen/Qwen3-1.7B-Base",
        "revision": "ea980cb0a6c2ae4b936e82123acc929f1cec04c1",
        "path": ROOT / "models" / "Qwen_Qwen3-1.7B-Base_tokenizer.json",
        "origin": "local file supplied for the pinned candidate; not remotely revalidated",
    },
    {
        "label": "B",
        "repository": "XHToken/Spark-X2.6-1.7B-Base",
        "revision": "b6e9cbe6e41892f2e14bc0eeb5d49c10e951837d",
        "path": ROOT / "results" / "XHToken_Spark-X2.6-1.7B-Base_tokenizer.json",
        "origin": "tokenizer-only download from the full pinned revision",
    },
    {
        "label": "C",
        "repository": "openbmb/MiniCPM5-2B-Base",
        "revision": "e09861095569642c3cf632d80e3200ee1d30b547",
        "path": ROOT / "models" / "openbmb_MiniCPM5-2B-Base_tokenizer.json",
        "origin": "local file supplied for the pinned candidate; not remotely revalidated",
    },
)

PRIOR_DROP_SCRIPTS = (
    "cjk", "cjk_ext_a", "cyrillic", "hangul", "kana", "sinhala",
    "greek", "hebrew", "armenian", "georgian", "ethiopic", "khmer",
    "myanmar", "thai", "lao", "tibetan", "mongolian",
)
TARGETS = (65536, 96 * 1024, 128 * 1024)


def fetch_b_tokenizer(candidate: dict) -> None:
    url = (
        f"https://huggingface.co/{candidate['repository']}/resolve/"
        f"{candidate['revision']}/tokenizer.json"
    )
    destination = candidate["path"]
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".part")
    try:
        request = Request(url, headers={"User-Agent": "compact-tokenizer-audit/1"})
        with urlopen(request, timeout=90) as response, temporary.open("wb") as output:
            while chunk := response.read(1024 * 1024):
                output.write(chunk)
        document = json.loads(temporary.read_bytes())
        if document.get("model", {}).get("type") != "BPE":
            raise ValueError("Downloaded tokenizer is not BPE")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def target_report(size: int) -> list[dict]:
    entries = []
    for target in TARGETS:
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
    return entries


def b_surgery_smoke(source, samples: list[dict]) -> dict:
    policy = SurgeryPolicy(drop_scripts=PRIOR_DROP_SCRIPTS)
    result = perform_surgery(source, policy, source_name="B pinned tokenizer")
    protected = [sample["text"] for sample in samples if "protected" in sample.get("categories", [])]
    prior_path = ROOT / "results" / "probe8_prune_96k.json"
    prior = {
        "evidence_path": "results/probe8_prune_96k.json",
        "achieved_size": 82434,
        "policy_summary": "Earlier experiment removed all CJK and several small scripts.",
        "65K_conclusion": (
            "82434 is 16898 tokens above 65536; 65K requires another independently "
            "evidenced policy and must not be reached by forced deletion."
        ),
    }
    if prior_path.is_file():
        prior["evidence_sha256"] = sha256_bytes(prior_path.read_bytes())
    return {
        "current_conservative_policy": result.manifest["policy"],
        "achieved_size": len(result.new_to_old),
        "removed_tokens": result.manifest["counts"]["removed_tokens"],
        "target_feasibility": target_report(len(result.new_to_old)),
        "protected_smoke_equivalence": verify_protected_equivalence(
            source.document, result.document, result.old_to_new, protected
        ),
        "prior_experiment": prior,
        "note": (
            "The current policy additionally protects math/Greek and every merge ancestor "
            "of retained tokens, so its size need not equal the earlier experiment."
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=ROOT / "data" / "smoke_corpus.json")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "tokenizer_audit.json")
    parser.add_argument("--offline", action="store_true", help="Do not fetch B if its tokenizer is absent")
    parser.add_argument("--skip-surgery-smoke", action="store_true", help="Only run tokenizer measurements")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    corpus_bytes = args.corpus.read_bytes()
    corpus = json.loads(corpus_bytes)
    if corpus.get("provenance", {}).get("benchmark_data") is not False:
        raise ValueError("Smoke corpus must explicitly declare benchmark_data=false")
    if corpus.get("provenance", {}).get("origin", "").startswith("Original") is False:
        raise ValueError("Smoke corpus must declare original handcrafted provenance")

    candidate_reports = []
    b_source = None
    for candidate in CANDIDATES:
        if not candidate["path"].is_file():
            if candidate["label"] != "B" or args.offline:
                raise FileNotFoundError(f"Missing pinned tokenizer: {candidate['path']}")
            fetch_b_tokenizer(candidate)
        source = load_tokenizer_source(candidate["path"])
        if candidate["label"] == "B":
            b_source = source
        report = {
            "label": candidate["label"],
            "repository": candidate["repository"],
            "revision": candidate["revision"],
            "revision_origin": candidate["origin"],
            "tokenizer_source": str(candidate["path"].relative_to(ROOT)),
            "tokenizer_sha256": source.sha256,
            "tokenizer_canonical_json_sha256": source.canonical_sha256,
            **audit_tokenizer(source.document, corpus),
        }
        candidate_reports.append(report)
        inventory = report["inventory"]
        print(
            f"{candidate['label']} {candidate['repository']}: "
            f"base={inventory['base_vocab_tokens']} added={inventory['added_token_records']} "
            f"sha256={source.sha256}",
            flush=True,
        )

    output = {
        "schema_version": 1,
        **source_provenance([
            "Alternate direction/compact/tokenization.py",
            "Alternate direction/compact/vocab.py",
            "Alternate direction/compact/provenance.py",
            "Alternate direction/scripts/audit_tokenizers.py",
        ]),
        "candidate_order": ["A", "B", "C"],
        "corpus": {
            "path": str(args.corpus.relative_to(ROOT)),
            "sha256": sha256_bytes(corpus_bytes),
            "canonical_json_sha256": canonical_json_sha256(corpus),
            "samples": len(corpus["samples"]),
            "provenance": corpus["provenance"],
        },
        "caveat": (
            "This is a small handcrafted tokenizer mechanics smoke corpus, not a quality "
            "evaluation. Metrics are not benchmark scores and do not establish model quality, "
            "language proficiency, or a safe production vocabulary policy."
        ),
        "environment": {"tokenizers": version("tokenizers"), "python": sys.version.split()[0]},
        "candidates": candidate_reports,
    }
    if b_source is not None and not args.skip_surgery_smoke:
        output["B_vocabulary_surgery_smoke"] = b_surgery_smoke(b_source, corpus["samples"])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(json.dumps(output, ensure_ascii=False, indent=2).encode("utf-8") + b"\n")
    print(f"Wrote {args.output}", flush=True)
    print(output["caveat"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
