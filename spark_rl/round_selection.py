"""Select a provisional next-round candidate against the actual incumbent."""
from __future__ import annotations

from spark_rl.evaluation_evidence import compare_reports


def select_reference_candidate(incumbent, candidate, *, domain="code"):
    """Preserve the champion; this development decision is not release admission."""
    gate = compare_reports(incumbent, candidate, purpose="regression")
    failures = list(gate["failures"])
    if domain not in incumbent or domain not in candidate:
        failures.append("target_domain_missing")
    else:
        base, new = incumbent[domain], candidate[domain]
        if new["accuracy"] < base["accuracy"]:
            failures.append("target_accuracy_below_incumbent")
        if new["closed"] < base["closed"] - .02:
            failures.append("target_completion_below_incumbent")
        if new["looped"] > base["looped"] + .02:
            failures.append("target_looping_above_incumbent")
    return dict(accepted=not failures, failures=sorted(set(failures)),
                regression=gate, comparison="incumbent", release_admission=False)
