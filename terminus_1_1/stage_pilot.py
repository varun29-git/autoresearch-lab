"""Stage a small admitted Terminus 1.1 pilot from rendered JSONL rows.

Reads the first ``per_source`` rows of selected rendered sources from S3 (or a
local mirror), writes them to ``rendered/``, builds a manifest, and runs the
CPU admission path. It never downloads a full corpus and never trains.

The default source set is the 500-example pilot shape from
``docs/TERMINUS_1_1_DATA_PLAN_20261207.md`` §6: math, repository, agent/tool,
Indic retention and English/general replay. The rendered rows already carry
``ids``, ``loss_spans``, ``lang`` and ``mode``; this tool only selects and
admits them.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .prepare_data import prepare

SCHEMA = "terminus_1_1_data_manifest_v1"
BUCKET = "nemotron-training-data-us-east-1"
EN = "spark-cpt/sft-render-20261127/rows/en/"
SWE3 = "spark-cpt/sft-render-20261127-swe3/rows/en/"
A4TC = "spark-cpt/sft-render-20261127-a4tc/rows/en/"
INDIC = "spark-cpt/sft-render-20261127-indic-rest/rows/indic/"

# name, domain, family, lang, mode, prefix, default rows
PILOT_SOURCES = (
    ("en_math2high", "math", "math2high", "en", "high", EN + "en_math2high-", 25),
    ("en_math2low", "math", "math2low", "en", "low", EN + "en_math2low-", 25),
    ("en_math2med", "math", "math2med", "en", "low", EN + "en_math2med-", 25),
    ("en_swe3", "repo", "swe3", "en", "high", SWE3 + "en_swe3-", 25),
    ("en_swe2", "repo", "swe2", "en", "high", EN + "en_swe2-", 25),
    ("en_openswe", "repo", "openswe", "en", "high", EN + "en_openswe-", 25),
    ("en_agent1", "agentic", "agent1", "en", "low", EN + "en_agent1-", 25),
    ("en_agent2cs", "agentic", "agent2cs", "en", "high", EN + "en_agent2cs-", 25),
    ("en_agent4tc", "agentic", "agent4tc", "en", "high", A4TC + "en_agent4tc-", 25),
    ("updesh_hi", "indic_retention", "updesh", "hi", "low", INDIC + "updesh-hi-", 20),
    ("updesh_bn", "indic_retention", "updesh", "bn", "low", INDIC + "updesh-bn-", 20),
    ("updesh_ta", "indic_retention", "updesh", "ta", "low", INDIC + "updesh-ta-", 20),
    ("updesh_te", "indic_retention", "updesh", "te", "low", INDIC + "updesh-te-", 20),
    ("updesh_kn", "indic_retention", "updesh", "kn", "low", INDIC + "updesh-kn-", 20),
    ("updesh_mr", "indic_retention", "updesh", "mr", "low", INDIC + "updesh-mr-", 20),
    ("updesh_gu", "indic_retention", "updesh", "gu", "low", INDIC + "updesh-gu-", 20),
    ("en_if1", "general_replay", "if1", "en", "low", EN + "en_if1-", 25),
    ("en_if2on", "general_replay", "if2on", "en", "high", EN + "en_if2on-", 25),
    ("en_sci1", "general_replay", "sci1", "en", "high", EN + "en_sci1-", 25),
)


def _local_lines(path, count):
    lines = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                lines.append(line.rstrip("\n"))
                if len(lines) >= count:
                    break
    return lines


def _s3_lines(bucket, prefix, count):
    import boto3
    s3 = boto3.client("s3")
    keys = []
    paginator = s3.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            if obj["Key"].endswith(".jsonl"):
                keys.append(obj["Key"])
    keys.sort()
    lines = []
    for key in keys:
        body = s3.get_object(Bucket=bucket, Key=key)["Body"]
        for raw in body.iter_lines():
            if raw.strip():
                lines.append(raw.decode("utf-8"))
                if len(lines) >= count:
                    return lines
    return lines


def stage(sources, output, per_source=0, *, scale=1.0, bucket=BUCKET, local_root=None):
    if isinstance(scale, bool) or not isinstance(scale, (int, float)) or scale <= 0:
        raise ValueError("scale must be a positive number")
    output = Path(output)
    rendered = output / "rendered"
    rendered.mkdir(parents=True, exist_ok=True)
    manifest_sources = []
    for name, domain, family, lang, mode, prefix, default_count in sources:
        count = per_source or max(1, int(round(default_count * scale)))
        path = rendered / f"{name}.jsonl"
        if local_root:
            try:
                lines = _local_lines(Path(local_root) / f"{name}.jsonl", count)
            except FileNotFoundError:
                lines = []
        else:
            lines = _s3_lines(bucket, prefix, count)
        if not lines:
            raise ValueError("no rendered rows for " + name)
        path.write_text("".join(line if line.endswith("\n") else line + "\n"
                                for line in lines), encoding="utf-8")
        manifest_sources.append(dict(name=name, path=str(path), domain=domain,
                                     family=family, lang=lang, mode=mode,
                                     limit=len(lines)))
    manifest = dict(schema=SCHEMA, context=32768, sources=manifest_sources,
                    heldout={"families": [], "texts": []},
                    require_modes=False, require_indic=False)
    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    receipt = prepare(manifest, output / "prepared", 32768)
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--output", required=True)
    parser.add_argument("--per-source", type=int, default=0,
                        help="rows per source; 0 uses the pilot defaults")
    parser.add_argument("--scale", type=float, default=1.0,
                        help="multiply the default per-source counts, preserving the mix")
    parser.add_argument("--bucket", default=BUCKET)
    parser.add_argument("--local-root", help="local mirror of rendered/<source>.jsonl")
    args = parser.parse_args(argv)
    receipt = stage(PILOT_SOURCES, args.output, args.per_source,
                    scale=args.scale, bucket=args.bucket, local_root=args.local_root)
    print(json.dumps(dict(admitted=receipt["admitted"],
                          record_count=receipt["record_count"],
                          domains=receipt["domains"],
                          receipt_sha256=receipt["receipt_sha256"])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
