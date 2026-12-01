"""Revised OPD teacher routing with fail-closed manifest and release checks."""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Mapping


ENGLISH_POOLS = (
    "math",
    "code",
    "science",
    "customer",
    "tools",
    "instructions",
    "knowledge",
    "translation",
)
INDIC_LANGS = ("hi", "bn", "ta", "te", "kn", "mr", "gu")
INDIC_TEACHERS = {
    "math": "indic_stem_1p7b",
    "science": "indic_stem_1p7b",
    "customer": "indic_agent_4b",
    "tools": "indic_agent_4b",
    "instructions": "indic_language_1p7b",
    "knowledge": "indic_language_1p7b",
    "translation": "indic_language_1p7b",
}
EXPECTED_BUCKETS = tuple(f"{pool}@en" for pool in ENGLISH_POOLS) + tuple(
    f"{pool}@indic" for pool in INDIC_TEACHERS
)
TEACHER_ROUTES = {
    **{f"{pool}@en": "stock_4b" for pool in ENGLISH_POOLS},
    **{f"{pool}@indic": teacher for pool, teacher in INDIC_TEACHERS.items()},
}
OPD_SHARES = {
    "math@en": 0.14,
    "code@en": 0.08,
    "science@en": 0.10,
    "customer@en": 0.09,
    "tools@en": 0.06,
    "instructions@en": 0.09,
    "knowledge@en": 0.035,
    "translation@en": 0.015,
    "math@indic": 0.06,
    "science@indic": 0.04,
    "customer@indic": 0.09,
    "tools@indic": 0.06,
    "instructions@indic": 0.09,
    "knowledge@indic": 0.035,
    "translation@indic": 0.015,
}
TEACHER_SPECS = {
    "stock_4b": {
        "rows": 44224,
        "weights_required": False,
        "directory_native_weights": True,
    },
    "indic_stem_1p7b": {
        "rows": 65536,
        "weights_required": True,
        "directory_native_weights": False,
    },
    "indic_agent_4b": {
        "rows": 65536,
        "weights_required": True,
        "directory_native_weights": False,
    },
    "indic_language_1p7b": {
        "rows": 65536,
        "weights_required": True,
        "directory_native_weights": False,
    },
}
BUCKET_MODES = {
    "math": {"high": 0.5, "low": 0.3, "off": 0.2},
    "code": {"high": 0.5, "low": 0.3, "off": 0.2},
    "science": {"high": 0.5, "low": 0.3, "off": 0.2},
    "customer": {"off": 0.6, "low": 0.4},
    "tools": {"low": 0.5, "off": 0.5},
    "instructions": {"off": 0.6, "low": 0.4},
    "knowledge": {"low": 0.6, "off": 0.4},
    "translation": {"off": 1.0},
}
_SHA256 = re.compile(r"[0-9a-fA-F]{64}\Z")


class ManifestError(ValueError):
    """The teacher manifest cannot safely produce the complete OPD mixture."""


def _keys_error(kind, keys):
    return "{}:{}".format(kind, ",".join(sorted(keys)))


def opd_mixture(shares=None, *, normalize=False):
    """Return all 15 OPD shares; never repair an incomplete mixture.

    Custom shares must sum to one unless ``normalize=True`` is explicitly
    requested. Explicit normalization is still rejected unless the exact
    expected bucket set is present with positive, finite shares.
    """

    raw = OPD_SHARES if shares is None else shares
    if not isinstance(raw, Mapping):
        raise ValueError("opd_shares_must_be_a_mapping")
    keys = set(raw)
    expected = set(EXPECTED_BUCKETS)
    missing = expected - keys
    if missing:
        raise ValueError(_keys_error("missing_opd_buckets", missing))
    unknown = keys - expected
    if unknown:
        raise ValueError(_keys_error("unknown_opd_buckets", unknown))

    cleaned = {}
    for bucket in EXPECTED_BUCKETS:
        share = raw[bucket]
        if (
            isinstance(share, bool)
            or not isinstance(share, (int, float))
            or not math.isfinite(share)
            or share <= 0
        ):
            raise ValueError(f"invalid_opd_share:{bucket}")
        cleaned[bucket] = float(share)

    total = math.fsum(cleaned.values())
    if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=1e-12):
        if not normalize:
            raise ValueError(f"opd_shares_must_sum_to_one:{total}")
        cleaned = {bucket: share / total for bucket, share in cleaned.items()}
    return cleaned


def teacher_routes(shares=None, *, normalize=False):
    """Return a fresh route config with bucket mix, modes, languages and teachers."""

    mix = opd_mixture(shares, normalize=normalize)
    buckets = {}
    for bucket in EXPECTED_BUCKETS:
        pool, language_group = bucket.split("@", 1)
        buckets[bucket] = {
            "pool": pool,
            "language_group": language_group,
            "languages": ["en"] if language_group == "en" else list(INDIC_LANGS),
            "modes": copy.deepcopy(BUCKET_MODES[pool]),
            "teacher": TEACHER_ROUTES[bucket],
            "share": mix[bucket],
        }
    return {
        "buckets": buckets,
        "routes": dict(TEACHER_ROUTES),
        "teachers": copy.deepcopy(TEACHER_SPECS),
    }


def _bucket_rows(bucket, value):
    if isinstance(value, Mapping):
        value = value.get("rows")
    elif isinstance(value, (list, tuple)):
        value = len(value)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ManifestError(f"invalid_bucket:{bucket}")
    if value <= 0:
        raise ManifestError(f"empty_bucket:{bucket}")
    return value


def _route_teacher(bucket, value):
    if isinstance(value, Mapping):
        value = value.get("teacher")
    if not isinstance(value, str) or not value:
        raise ManifestError(f"missing_route:{bucket}")
    return value


def _validated_teachers(manifest):
    supplied = manifest.get("teachers")
    if not isinstance(supplied, Mapping):
        raise ManifestError("missing_teachers")
    unknown = set(supplied) - set(TEACHER_SPECS)
    if unknown:
        raise ManifestError(_keys_error("unknown_teachers", unknown))
    missing = set(TEACHER_SPECS) - set(supplied)
    if missing:
        raise ManifestError(_keys_error("missing_teachers", missing))

    cleaned = copy.deepcopy(TEACHER_SPECS)
    for name, required in TEACHER_SPECS.items():
        spec = supplied[name]
        if not isinstance(spec, Mapping):
            raise ManifestError(f"invalid_teacher_spec:{name}")
        rows = spec.get("rows")
        if isinstance(rows, bool) or not isinstance(rows, int) or rows != required["rows"]:
            raise ManifestError(
                f"wrong_teacher_rows:{name}:expected={required['rows']},actual={rows}"
            )
        weights = spec.get("weights")
        if required["weights_required"] and (
            not isinstance(weights, str) or not weights.strip()
        ):
            raise ManifestError(f"missing_teacher_weights:{name}")
        if weights is not None and (not isinstance(weights, str) or not weights.strip()):
            raise ManifestError(f"invalid_teacher_weights:{name}")
        digest = spec.get("sha256")
        if digest is not None and (
            not isinstance(digest, str) or _SHA256.fullmatch(digest) is None
        ):
            raise ManifestError(f"malformed_sha256:{name}")
        cleaned[name].update(copy.deepcopy(dict(spec)))
        cleaned[name].setdefault("weights", None)
    return cleaned


def validate_teacher_manifest(manifest):
    """Validate a complete manifest and return its resolved route config.

    ``buckets`` maps every expected cell to a positive row count, a nonempty
    row list, or ``{"rows": positive_count}``. ``routes`` maps cells to teacher
    names (or objects containing ``teacher``). ``teachers`` contains exactly
    the four known teacher specs. Specialist ``weights`` must be nonempty paths;
    ``stock_4b`` may omit them. Optional SHA256 values must be 64 hex digits.
    """

    if not isinstance(manifest, Mapping):
        raise ManifestError("manifest_must_be_a_mapping")
    buckets = manifest.get("buckets")
    if not isinstance(buckets, Mapping):
        raise ManifestError("missing_buckets")
    unknown = set(buckets) - set(EXPECTED_BUCKETS)
    if unknown:
        raise ManifestError(_keys_error("unknown_buckets", unknown))
    missing = set(EXPECTED_BUCKETS) - set(buckets)
    if missing:
        raise ManifestError(_keys_error("missing_buckets", missing))
    bucket_rows = {
        bucket: _bucket_rows(bucket, buckets[bucket]) for bucket in EXPECTED_BUCKETS
    }

    routes = manifest.get("routes")
    if not isinstance(routes, Mapping) or not routes:
        raise ManifestError("missing_routes")
    unknown = set(routes) - set(EXPECTED_BUCKETS)
    if unknown:
        raise ManifestError(_keys_error("unknown_route_buckets", unknown))
    missing = set(EXPECTED_BUCKETS) - set(routes)
    if missing:
        raise ManifestError(_keys_error("missing_routes", missing))
    for bucket in EXPECTED_BUCKETS:
        teacher = _route_teacher(bucket, routes[bucket])
        if teacher not in TEACHER_SPECS:
            raise ManifestError(f"unknown_teacher:{bucket}:{teacher}")
        if teacher != TEACHER_ROUTES[bucket]:
            raise ManifestError(
                f"wrong_route:{bucket}:expected={TEACHER_ROUTES[bucket]},actual={teacher}"
            )

    teachers = _validated_teachers(manifest)
    try:
        config = teacher_routes(manifest.get("mix"))
    except ValueError as error:
        raise ManifestError(str(error)) from error
    config["teachers"] = teachers
    config["bucket_rows"] = bucket_rows
    return config


def _rate(value, label):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or not 0.0 <= value <= 1.0
    ):
        raise ValueError(f"invalid_rate:{label}")
    return float(value)


def release_gate(cells, floors):
    """Check absolute accuracy/EOS minima and loop maxima for every cell.

    Both arguments map cell names to ``accuracy``, ``eos`` and ``loop`` rates.
    No SFT baseline or relative improvement can substitute for these floors.
    The returned report contains each cell's checks and an overall ``passes``.
    """

    if not isinstance(cells, Mapping) or not cells:
        raise ValueError("release_cells_must_be_a_nonempty_mapping")
    if not isinstance(floors, Mapping):
        raise ValueError("release_floors_must_be_a_mapping")
    missing = set(cells) - set(floors)
    if missing:
        raise ValueError(_keys_error("missing_release_floors", missing))
    unknown = set(floors) - set(cells)
    if unknown:
        raise ValueError(_keys_error("unknown_release_floors", unknown))

    results = {}
    for cell in cells:
        metrics = cells[cell]
        limits = floors[cell]
        if not isinstance(metrics, Mapping) or not isinstance(limits, Mapping):
            raise ValueError(f"invalid_release_cell:{cell}")
        values = {
            metric: _rate(metrics.get(metric), f"{cell}.{metric}")
            for metric in ("accuracy", "eos", "loop")
        }
        thresholds = {
            metric: _rate(limits.get(metric), f"{cell}.floor.{metric}")
            for metric in ("accuracy", "eos", "loop")
        }
        checks = {
            "accuracy": values["accuracy"] >= thresholds["accuracy"],
            "eos": values["eos"] >= thresholds["eos"],
            "loop": values["loop"] <= thresholds["loop"],
        }
        results[cell] = {
            "passes": all(checks.values()),
            "checks": checks,
            "metrics": values,
            "floors": thresholds,
        }
    return {
        "passes": all(result["passes"] for result in results.values()),
        "cells": results,
    }


__all__ = [
    "BUCKET_MODES",
    "ENGLISH_POOLS",
    "EXPECTED_BUCKETS",
    "INDIC_LANGS",
    "ManifestError",
    "OPD_SHARES",
    "TEACHER_ROUTES",
    "TEACHER_SPECS",
    "opd_mixture",
    "release_gate",
    "teacher_routes",
    "validate_teacher_manifest",
]
