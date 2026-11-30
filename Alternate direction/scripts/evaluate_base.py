#!/usr/bin/env python3
"""Run pinned Base-model likelihood evaluation on CPU; never selects a GPU."""

import argparse
import json
import sys
from pathlib import Path

ALTERNATE_DIRECTION = Path(__file__).resolve().parents[1]
if str(ALTERNATE_DIRECTION) not in sys.path:
    sys.path.insert(0, str(ALTERNATE_DIRECTION))

from compact.candidates import CANDIDATES, get_candidate
from compact.evaluation import run_hf_evaluation

OFFICIAL_SNAPSHOT_SHA256 = {
    "A": {
        "model.safetensors": "6df85b39330e5a425ee36253d0f894e4387e4f0a15b9c53cb467d668e6b3a841",
        "config.json": "1bb33a92c3548fbc68b889b490e810440435253598835bd71dff0396060c12db",
        "tokenizer.json": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
        "tokenizer_config.json": "3c04ed3ca964ea2f6b2b5faf0dc4d31aec1cb1e8b4bcf63f402d295046b422b5",
    },
    "B": {
        "model-00001-of-00002.safetensors": "e0d22917a9c54ffc165c987cfdba930fcd43561af04974addb2e405b3aaee46b",
        "model-00002-of-00002.safetensors": "b01735f35277ac46f6ff4cb065fae362fc92b88e6a31a471cf3472a44b2f2a08",
        "config.json": "16aa5d3619d0d893e7157f2499675430844eb7b383c80ecc1b3e8e8928a75d52",
        "tokenizer.json": "710cce15cf3565674c499f9413997c6e8101f2bdd96245cff8f0311fb501248c",
        "tokenizer_config.json": "57b385dcc2ad031aef4a3786e97cd9a832ecb839cb27ed2cd829d627c90e1bfd",
    },
    "C": {
        "model.safetensors": "d80717e7b8eb21ef43070244ecebd85d6694e4a33602fdb817f366bdb04e1e5a",
        "config.json": "19dbdc2f9ba75b336f94975f598db920819045faddd77ca2b5a7260eda95bfbe",
        "tokenizer.json": "3e065a558a034185fe299917b398685c1facd0169a9eea1e629eb30c171fed81",
        "tokenizer_config.json": "daab558a87488612988d1700dc29b9989cc05b061e67d580cebb48cd81839112",
    },
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", choices=[candidate.candidate_id for candidate in CANDIDATES], required=True)
    parser.add_argument("--dataset", type=Path, required=True,
                        help="JSONL with mcq/perplexity records and immutable evaluation IDs")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-path", help="Local snapshot path; revision is still validated in the result")
    parser.add_argument("--allow-custom-code", action="store_true",
                        help="Required for B's publisher modeling code; inspect the pinned source first")
    parser.add_argument("--length-normalized-mcq", action="store_true")
    parser.add_argument("--limit", type=int, help="Explicitly truncated smoke run, not a full benchmark")
    parser.add_argument("--offline", action="store_true", help="Forbid network access and use only local HF snapshots")
    args = parser.parse_args()
    candidate = get_candidate(args.candidate)
    if candidate.candidate_id == "B" and not args.allow_custom_code:
        parser.error("B requires --allow-custom-code after reviewing the exact pinned modeling_spark.py")
    if args.limit is not None:
        print(f"WARNING: truncated smoke evaluation (limit={args.limit}); not a benchmark result", file=sys.stderr)
    result = run_hf_evaluation(
        args.model_path or candidate.repo_id,
        candidate.revision,
        args.dataset,
        args.output,
        allow_custom_code=args.allow_custom_code,
        length_normalized_mcq=args.length_normalized_mcq,
        limit=args.limit,
        local_files_only=args.offline,
        expected_snapshot_sha256=(OFFICIAL_SNAPSHOT_SHA256[candidate.candidate_id]
                                  if args.model_path else None),
    )
    result["candidate"] = candidate.candidate_id
    result["checkpoint_revision"] = candidate.revision
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    print(f"wrote {args.output}: {len(result['items'])} items on CPU")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
