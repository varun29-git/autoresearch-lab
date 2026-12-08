"""CPU-only preparation of admitted Terminus 1.1 records from rendered JSONL.

This module does not download, render, tokenize, or train. It consumes rows
already produced by the production renderer (``spark_cpt.sft_render``), maps
them to capability cells, validates exact assistant masks, enforces quotas and
held-out exclusions, and writes an admission receipt. Generated records stay
outside Git.

Manifest schema (``terminus_1_1_data_manifest_v1``)::

    {
      "schema": "terminus_1_1_data_manifest_v1",
      "context": 32768,
      "sources": [
        {"name": "deepmath", "path": "/external/rendered/deepmath.jsonl",
         "domain": "math", "family": "deepmath", "lang": "en", "mode": "high",
         "limit": 75}
      ],
      "heldout": {"families": ["swe-bench-verified"], "texts": ["..."]},
      "quotas": {"math": 1600, "repo": 1500, "agentic": 1150,
                 "indic_retention": 1050, "general_replay": 500},
      "require_modes": false,
      "require_indic": false
    }

Each rendered row must carry ``id``, ``ids`` and ``loss_spans``; ``lang``,
``source`` and ``mode`` are optional and are overridden by the source entry so
the manifest, not the row, owns the capability cell. A row may carry ``text``
for held-out near-duplicate checks.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from .admission import digest_path, ngrams, text_fingerprint
from .driver import validate_record
from .policy import DOMAINS, LANGS, MODES, identity

SCHEMA = "terminus_1_1_data_manifest_v1"
RECEIPT = "terminus_1_1_data_admission_v1"
INDIC = ("hi", "bn", "ta", "te", "kn", "mr", "gu")
CONTEXTS = (32768, 65536, 131072, 262144)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def load_manifest(path):
    value = json.loads(Path(path).read_text())
    _require(isinstance(value, dict), "manifest must be a mapping")
    _require(value.get("schema") == SCHEMA, "manifest schema mismatch")
    sources = value.get("sources")
    _require(isinstance(sources, list) and sources, "manifest needs a nonempty sources list")
    seen = set()
    for source in sources:
        _require(isinstance(source, dict), "source entry must be a mapping")
        for key in ("name", "path", "domain", "family", "lang", "mode"):
            _require(isinstance(source.get(key), str) and source[key].strip(),
                     "source lacks " + key)
        _require(source["domain"] in DOMAINS, "unknown domain: " + source["domain"])
        _require(source["lang"] in LANGS, "unknown language: " + source["lang"])
        _require(source["mode"] in MODES, "unknown mode: " + source["mode"])
        _require(source["name"] not in seen, "duplicate source name: " + source["name"])
        seen.add(source["name"])
        limit = source.get("limit")
        if limit is not None:
            _require(type(limit) is int and limit > 0,
                     "source limit must be a positive integer")
    quotas = value.get("quotas")
    if quotas is not None:
        _require(isinstance(quotas, dict) and set(quotas) == set(DOMAINS),
                 "quotas must cover every domain")
        for domain, count in quotas.items():
            _require(type(count) is int and count >= 0,
                     "quota must be a nonnegative integer: " + domain)
    heldout = value.get("heldout") or {}
    _require(isinstance(heldout, dict), "heldout must be a mapping")
    families = heldout.get("families") or []
    texts = heldout.get("texts") or []
    _require(isinstance(families, list) and all(isinstance(x, str) for x in families),
             "heldout families must be strings")
    _require(isinstance(texts, list) and all(isinstance(x, str) for x in texts),
             "heldout texts must be strings")
    for key in ("require_modes", "require_indic"):
        if key in value:
            _require(type(value[key]) is bool, key + " must be an exact boolean")
    context = value.get("context")
    if context is not None:
        _require(type(context) is int and context in CONTEXTS,
                 "manifest context must be a reviewed 32K/64K/128K/256K stage")
    return value


def read_rows(path):
    rows = []
    for line in Path(path).open(encoding="utf-8"):
        if line.strip():
            rows.append(json.loads(line))
    return rows


def build_record(row, source, context):
    _require(isinstance(row, dict), "rendered row must be a mapping")
    ids = row.get("ids")
    spans = row.get("loss_spans")
    _require(isinstance(ids, list) and len(ids) >= 2,
             "rendered row needs token IDs")
    _require(len(ids) <= context + 1,
             "rendered row exceeds the reviewed context")
    _require(isinstance(spans, list) and spans,
             "rendered row needs assistant loss spans")
    # The rendered row owns its actual language and effort; the manifest owns
    # the domain and family. A source name such as ``en_math2high`` may still
    # contain low-effort rows, so never overwrite a valid row mode.
    lang = row.get("lang") if row.get("lang") in LANGS else source["lang"]
    mode = row.get("mode") if row.get("mode") in MODES else source["mode"]
    record = dict(
        id=str(row.get("id") or ""),
        ids=[int(token) for token in ids],
        loss_spans=[[int(lo), int(hi)] for lo, hi in spans],
        capability_cell=[source["domain"], lang, mode, source["family"]],
        source=source["name"],
        family=source["family"],
        lang=lang,
        mode=mode,
        domain=source["domain"],
    )
    _require(record["id"], "rendered row needs a stable id")
    validate_record(record)
    return record


def check_heldout(record, row, heldout):
    family = record["family"].casefold().removesuffix(".git").rstrip("/")
    forbidden = {value.casefold().removesuffix(".git").rstrip("/")
                 for value in heldout.get("families", [])}
    if family in forbidden:
        raise ValueError("held-out family overlap: " + family)
    text = row.get("text") if isinstance(row, dict) else None
    if not isinstance(text, str) or not text.strip():
        return
    texts = heldout.get("texts", [])
    if any(text_fingerprint(text) == text_fingerprint(value) for value in texts):
        raise ValueError("held-out text overlap: " + record["id"])
    heldout_ngrams = set()
    for value in texts:
        heldout_ngrams |= ngrams(value)
    if ngrams(text) & heldout_ngrams:
        raise ValueError("near-duplicate held-out text overlap: " + record["id"])


def enforce_quotas(records, quotas):
    counts = Counter(record["domain"] for record in records)
    if quotas is not None:
        for domain in DOMAINS:
            if counts[domain] != quotas[domain]:
                raise ValueError(
                    f"domain quota mismatch: {domain} {counts[domain]} != {quotas[domain]}")
    return counts


def enforce_coverage(records, *, require_modes=False, require_indic=False):
    cells = Counter((record["domain"], record["lang"], record["mode"])
                    for record in records)
    if require_modes:
        for domain in DOMAINS:
            for mode in MODES:
                if not any(record["domain"] == domain and record["mode"] == mode
                           for record in records):
                    raise ValueError(f"missing mode coverage: {domain}/{mode}")
    if require_indic:
        for lang in INDIC:
            if not any(record["domain"] == "indic_retention" and record["lang"] == lang
                       for record in records):
                raise ValueError(f"missing Indic language: {lang}")
    return cells


def prepare(manifest, output, context):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    records = []
    source_manifest = []
    for source in manifest["sources"]:
        rows = read_rows(source["path"])
        limit = source.get("limit")
        if limit is not None:
            rows = rows[:limit]
        accepted = 0
        for row in rows:
            record = build_record(row, source, context)
            check_heldout(record, row, manifest.get("heldout") or {})
            records.append(record)
            accepted += 1
        source_manifest.append(dict(
            name=source["name"], path=str(Path(source["path"]).resolve()),
            sha256=digest_path(source["path"]), rows=len(rows), accepted=accepted,
            domain=source["domain"], lang=source["lang"], mode=source["mode"],
            family=source["family"]))
    identities = [record["id"] for record in records]
    if len(identities) != len(set(identities)):
        raise ValueError("duplicate record identity")
    counts = enforce_quotas(records, manifest.get("quotas"))
    cells = enforce_coverage(records,
                             require_modes=manifest.get("require_modes", False),
                             require_indic=manifest.get("require_indic", False))
    receipt = dict(
        schema=RECEIPT, admitted=True, record_count=len(records),
        domains=dict(counts),
        cells={"/".join(cell): count for cell, count in sorted(cells.items())},
        sources=source_manifest, contamination="global_overlap_unaudited",
        context=context)
    receipt["receipt_sha256"] = identity(receipt)
    with (output / "records.jsonl").open("w", encoding="utf-8") as target:
        for record in records:
            target.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    (output / "admission.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--context", type=int, default=32768)
    args = parser.parse_args(argv)
    if args.context not in CONTEXTS:
        raise ValueError("context must be a reviewed 32K/64K/128K/256K stage")
    manifest = load_manifest(args.manifest)
    if manifest.get("context") not in (None, args.context):
        raise ValueError("manifest context differs from the requested context")
    receipt = prepare(manifest, args.output, args.context)
    print(json.dumps(dict(admitted=receipt["admitted"],
                          record_count=receipt["record_count"],
                          domains=receipt["domains"],
                          receipt_sha256=receipt["receipt_sha256"])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
