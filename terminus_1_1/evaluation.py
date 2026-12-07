"""Paired evidence, support dynamics, and protected candidate selection."""
from __future__ import annotations

from collections import defaultdict
import math

from .policy import (DOMAINS, LANGS, MODES, protected_selection,
                     support_dynamics)
from .schemas import (CHEAT, INVALID_ENV, INVALID_VERIFIER, MODEL_FAIL,
                      OUTCOMES, VERIFIED_PASS)

MISSING = "MISSING_EVIDENCE"
MEASURED = "MEASURED"


def pass_at_k(correct, n, k):
    if type(correct) is not int or type(n) is not int or type(k) is not int:
        raise ValueError("pass@k inputs must be integers")
    if n < 1 or correct < 0 or correct > n or k < 1 or k > n:
        raise ValueError("invalid pass@k counts")
    return 1 - math.comb(n - correct, k) / math.comb(n, k)


def _flag(value, name, default=None):
    if value is None and default is not None:
        return default
    if type(value) is not bool:
        raise ValueError("exact boolean required: " + name)
    return value


def _metric(row, key, *, default=None, minimum=0., maximum=1.):
    value = row.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not minimum <= value <= maximum:
        raise ValueError("bounded finite metric required: " + key)
    return float(value)


def summarize(outcomes):
    """Aggregate valid evidence while preserving explicit missingness.

    A cell with no valid measurements has ``None`` metrics and is never treated
    as zero failure, zero looping, or verified support loss.
    """
    cells = defaultdict(list)
    for outcome in outcomes:
        for field in ("domain", "lang", "mode", "family", "outcome"):
            if field not in outcome:
                raise ValueError("outcome lacks " + field)
        if (outcome["domain"] not in DOMAINS or outcome["lang"] not in LANGS
                or outcome["mode"] not in MODES or outcome["outcome"] not in OUTCOMES):
            raise ValueError("unknown outcome cell or taxonomy")
        if not isinstance(outcome["family"], str) or not outcome["family"].strip():
            raise ValueError("nonempty outcome family required")
        cells[outcome["domain"], outcome["lang"], outcome["mode"]].append(outcome)
    result = {}
    for (domain, lang, mode), rows in sorted(cells.items()):
        valid = [row for row in rows if row["outcome"] not in (INVALID_ENV, INVALID_VERIFIER)]
        invalid = len(rows) - len(valid)
        metrics = dict(families=len({row["family"] for row in rows}), attempts=len(rows),
            valid_attempts=len(valid), passed=sum(row["outcome"] == VERIFIED_PASS for row in valid),
            invalid=invalid, cheating=sum(row["outcome"] == CHEAT for row in valid),
            status=MEASURED if valid else MISSING)
        if valid:
            metrics.update(accuracy=sum(row["outcome"] == VERIFIED_PASS for row in valid) / len(valid),
                closed=sum(_flag(row.get("closed"), "closed", False) for row in valid) / len(valid),
                loop=sum(_flag(row.get("looped"), "looped", False) for row in valid) / len(valid),
                fidelity=sum(_metric(row, "fidelity", default=1.) for row in valid) / len(valid),
                coverage=sum(_flag(row.get("covered"), "covered", False) for row in valid) / len(valid),
                mean_tokens=sum(_metric(row, "tokens", default=0, maximum=float("inf")) for row in valid) / len(valid))
        else:
            metrics.update(accuracy=None, closed=None, loop=None, fidelity=None,
                           coverage=None, mean_tokens=None)
        result[domain, lang, mode] = metrics
    return result


def paired_manifest(parent_rows, candidate_rows, *, min_valid_per_cell=1):
    """Bind candidate comparison to identical task families and attempt pairs."""
    if type(min_valid_per_cell) is not int or min_valid_per_cell < 1:
        raise ValueError("positive minimum valid evidence required")
    def index(rows):
        output = {}
        for row in rows:
            for key in ("task_id", "attempt_id", "domain", "lang", "mode", "family", "outcome"):
                if key not in row:
                    raise ValueError("paired outcome lacks " + key)
            key = row["domain"], row["lang"], row["mode"]
            output.setdefault(key, []).append(row)
        return output
    parent, candidate = index(parent_rows), index(candidate_rows)
    if set(parent) != set(candidate) or not parent:
        raise ValueError("paired outcome cells differ")
    evidence, insufficient = {}, []
    for cell in parent:
        old, new = parent[cell], candidate[cell]
        old_ids = {(row["task_id"], row["attempt_id"]) for row in old}
        new_ids = {(row["task_id"], row["attempt_id"]) for row in new}
        valid_old = [row for row in old if row["outcome"] not in (INVALID_ENV, INVALID_VERIFIER)]
        valid_new = [row for row in new if row["outcome"] not in (INVALID_ENV, INVALID_VERIFIER)]
        families = {row["family"] for row in old}
        complete = (old_ids == new_ids and families == {row["family"] for row in new}
                    and len(valid_old) == len(valid_new) >= min_valid_per_cell
                    and all(row["outcome"] not in (INVALID_ENV, INVALID_VERIFIER)
                            for row in old + new))
        evidence[cell] = dict(task_pairs=len(old_ids), valid_pairs=len(valid_old),
                              families=sorted(families), complete=complete,
                              parent_summary=summarize(old)[cell], candidate_summary=summarize(new)[cell])
        if not complete:
            insufficient.append(cell)
    return evidence, insufficient


def compare_candidates(parent, candidate, *, paired_evidence=None):
    if set(parent) != set(candidate) or not parent:
        raise ValueError("paired candidate summaries must have identical nonempty cells")
    missing = [cell for cell in sorted(set(parent) | set(candidate))
               if parent[cell].get("status") != MEASURED or candidate[cell].get("status") != MEASURED
               or parent[cell].get("valid_attempts", 0) < 1 or candidate[cell].get("valid_attempts", 0) < 1]
    if paired_evidence is None:
        missing = list(parent)
    else:
        evidence, insufficient = paired_evidence
        if not isinstance(evidence, dict):
            raise ValueError("paired evidence must contain a real manifest")
        if set(evidence) != set(parent):
            raise ValueError("paired manifest does not match candidate cells")
        missing = sorted(set(missing) | set(insufficient))
        for cell, item in evidence.items():
            if item["parent_summary"] != parent[cell] or item["candidate_summary"] != candidate[cell]:
                raise ValueError("summary was not computed from its paired manifest")
    report = dict(can_select=False, blocked=list(missing), cells={},
                  score=None, previous=None, missing_evidence=missing,
                  paired_evidence=paired_evidence[0] if paired_evidence is not None else None)
    if missing:
        report["support"] = dict(status=MISSING)
        return report
    if paired_evidence is None or not isinstance(paired_evidence[0], dict):
        raise ValueError("actual paired outcome evidence is required for selection")
    selected = protected_selection(candidate, parent)
    report.update(selected)
    report["missing_evidence"] = []
    return report


def support_from_outcomes(parent_rows, candidate_rows):
    """New/lost support on identical families with independently valid outcomes."""
    def grouped(rows):
        output = defaultdict(list)
        for row in rows:
            grouped_key = (row["domain"], row["lang"], row["mode"], row["family"])
            output[grouped_key].append(row)
        return output
    old, new = grouped(parent_rows), grouped(candidate_rows)
    if set(old) != set(new) or not old:
        raise ValueError("support comparison requires identical nonempty family sets")
    old_support, new_support = {}, {}
    incomplete = []
    for family in old:
        def valid(rows):
            return [row for row in rows if row["outcome"] not in (INVALID_ENV, INVALID_VERIFIER)]
        before, after = valid(old[family]), valid(new[family])
        if not before or not after or len(before) != len(after):
            incomplete.append(family)
            continue
        old_support[family] = any(row["outcome"] == VERIFIED_PASS for row in before)
        new_support[family] = any(row["outcome"] == VERIFIED_PASS for row in after)
    if incomplete:
        return dict(status=MISSING, incomplete=incomplete)
    return dict(status=MEASURED, **support_dynamics(old_support, new_support))


def per_language_retention(summary, languages=LANGS[1:]):
    """Require every Indic language and off/low/high mode independently."""
    cells = {}
    for lang in languages:
        matches = {(domain, language, mode): metrics for (domain, language, mode), metrics in summary.items()
                   if language == lang and domain == "indic_retention"}
        missing = [mode for mode in MODES if ("indic_retention", lang, mode) not in matches
                   or matches["indic_retention", lang, mode]["status"] != MEASURED]
        if missing:
            cells[lang] = dict(accuracy=None, fidelity=None,
                               evidence_complete=False, retention_passed=None,
                               status=MISSING, missing_modes=missing)
            continue
        rows = [matches["indic_retention", lang, mode] for mode in MODES]
        cells[lang] = dict(
            accuracy=sum(row["accuracy"] for row in rows) / len(rows),
            fidelity=sum(row["fidelity"] for row in rows) / len(rows),
            evidence_complete=True, retention_passed=None, status=MEASURED,
            by_mode={mode: dict(accuracy=matches["indic_retention", lang, mode]["accuracy"],
                                fidelity=matches["indic_retention", lang, mode]["fidelity"])
                     for mode in MODES})
    return cells


def wilson_interval(successes, n):
    if type(successes) is not int or type(n) is not int or not 0 <= successes <= n or n < 1:
        raise ValueError("invalid Wilson counts")
    z = 1.959963984540054
    p = successes / n
    midpoint = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, midpoint - half), min(1.0, midpoint + half)


def capability_certificate(parent, candidate, *, final_fold=False, support=None,
                           paired_evidence=None):
    """Separate useful sharpening from independently verified new coverage."""
    report = compare_candidates(parent, candidate, paired_evidence=paired_evidence)
    if support is None:
        report["support"] = dict(status=MISSING)
    else:
        report["support"] = support
    measured_support = support is not None and support.get("status") == MEASURED
    report["interpretation"] = ("candidate_expands_verified_support"
        if measured_support and support.get("gained_count", 0) > 0
        else "distribution_sharpening_or_insufficient_coverage_evidence")
    report["support_expansion_evidence"] = bool(measured_support
        and support.get("gained_count", 0) > 0 and not report["blocked"]
        and report.get("paired_evidence") is not None)
    # An aggregate family-set difference is not the full new-capability claim.
    # Reproducible fresh-family certificates are attached by a later independent
    # evaluation protocol; this helper never invents them from pass rates.
    report["new_capability_evidence"] = False
    report["claim_limits"] = [
        "Public benchmark contamination is unaudited.",
        "No native MI300X quality claim is made by CPU tests.",
        "Zero baseline successes is not proof that the parent cannot solve a task.",
        "Final-fold evidence cannot be reused for recipe selection.",
        "New-family claims require independent reproducible verification, not one aggregate cell gain.",
    ]
    return report


def certificate_from_outcomes(parent_rows, candidate_rows, *, final_fold=False,
                               min_valid_per_cell=1):
    """Preferred fail-closed evaluation from original paired attempt records."""
    evidence, insufficient = paired_manifest(parent_rows, candidate_rows,
        min_valid_per_cell=min_valid_per_cell)
    parent = {cell: item["parent_summary"] for cell, item in evidence.items()}
    candidate = {cell: item["candidate_summary"] for cell, item in evidence.items()}
    support = support_from_outcomes(parent_rows, candidate_rows) if not insufficient else dict(status=MISSING)
    return capability_certificate(parent, candidate, final_fold=final_fold,
        paired_evidence=(evidence, insufficient), support=support)
