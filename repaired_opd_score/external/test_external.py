"""Tests for the external comparison manifest.

Run from the repository root:

    python -m pytest repaired_opd_score/external/test_external.py -q
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "EXTERNAL_BENCHMARKS.json"
CARDS = HERE / "model_cards"

REQUIRED = {
    "model",
    "repo",
    "params",
    "family",
    "benchmark",
    "metric",
    "score",
    "protocol",
    "source_card",
    "source_url",
    "comparability",
    "notes",
}


def load() -> dict:
    return json.loads(MANIFEST.read_text())


def test_manifest_exists() -> None:
    assert MANIFEST.exists()


def test_every_row_has_required_fields() -> None:
    for row in load()["rows"]:
        missing = REQUIRED - set(row)
        assert not missing, f"{row.get('model')} {row.get('benchmark')} missing {missing}"


def test_every_source_card_exists() -> None:
    for row in load()["rows"]:
        assert (CARDS / row["source_card"]).exists(), row["source_card"]


def test_comparability_values_are_known() -> None:
    allowed = {"comparable", "protocol-mismatch", "published-only"}
    for row in load()["rows"]:
        assert row["comparability"] in allowed, row


def test_excluded_claims_are_not_in_rows() -> None:
    data = load()
    rows = {(r["model"], r["benchmark"], r["score"]) for r in data["rows"]}
    for item in data["excluded_unverified"]:
        key = (item["model"], item["benchmark"], item["claimed"])
        assert key not in rows, f"excluded claim leaked into rows: {key}"


def test_conflicts_have_at_least_two_values() -> None:
    for conflict in load()["conflicts"]:
        assert len(conflict["values"]) >= 2, conflict
        assert len(conflict["sources"]) == len(conflict["values"]), conflict


def test_ours_has_primary_endpoints() -> None:
    ours = load()["ours"]["results"]
    for task in ("math500", "gsm8k", "ifeval", "ifbench", "bfcl_v3_categories"):
        assert task in ours, task
        assert "raw" in ours[task] or "strict" in ours[task] or "loose" in ours[task], task
