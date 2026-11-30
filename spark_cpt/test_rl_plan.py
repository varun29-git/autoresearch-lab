"""Checks of the specialist chain decisions (spark_cpt.rl_plan).

    PYTHONPATH=. python3 spark_cpt/test_rl_plan.py
"""
from __future__ import annotations

from spark_cpt.rl_plan import SCORE_HOURS, gate, plan_queue, routes, utc


def rep(**pools):
    """Report with pool/lang rows: name=(lang, accuracy, closed, looped, n)."""
    report = {}
    for key, (acc, closed, looped, n) in pools.items():
        pool, lang = key.split("__")
        report[f"{pool}/{lang}"] = {"n": n, "accuracy": acc, "closed": closed, "looped": looped}
        report.setdefault(pool, {"n": n, "accuracy": acc, "closed": closed, "looped": looped})
    return {"report": report}


def test_gate_needs_accuracy_closure_and_no_loops():
    sft = rep(math__en=(0.40, 0.97, 0.0, 200), code__en=(0.20, 0.99, 0.0, 200), science__en=(0.30, 0.95, 0.0, 150))
    big = rep(math__en=(0.70, 0.99, 0.0, 200), code__en=(0.50, 0.90, 0.0, 200), science__en=(0.25, 0.99, 0.0, 150))
    g = gate(sft, big)
    assert g["domains"] == {"math": True, "code": False, "science": False}, g


def test_queue_a_moves_math_and_code_hours_to_indic_stem():
    start, end = utc("2026-12-02T00:00:00Z"), utc("2026-12-04T02:30:00Z")
    q = plan_queue("A", {"domains": {"math": True, "code": True, "science": True}}, start, end)
    names = [s["name"] for s in q["slots"]]
    assert names == ["indic_stem", "science", "knowledge"], names
    assert q["slots"][1]["langs"] == "!en" and q["slots"][0]["langs"] == "!en"
    hours = [s["hours"] for s in q["slots"]]
    assert abs(hours[0] / hours[2] - 26 / 10) < 0.01
    used = sum(hours) + SCORE_HOURS * 3
    assert abs(used - 50.5) < 0.05 and q["slots"][-1]["score_by"] == "2026-12-04T02:30:00Z", q


def test_queue_a_without_gate_keeps_original_order():
    q = plan_queue("A", None, utc("2026-12-02T00:00:00Z"), utc("2026-12-04T02:30:00Z"))
    assert [s["name"] for s in q["slots"]] == ["math", "code", "science", "knowledge"]
    assert q["slots"][2]["langs"] == "" and q["slots"][1]["kl"] == 0.0 and q["slots"][3]["kl"] == 1e-3
    q = plan_queue("A", {"domains": {"math": False, "code": True}}, utc("2026-12-02T00:00:00Z"),
                   utc("2026-12-04T02:30:00Z"))
    assert [s["name"] for s in q["slots"]] == ["math", "indic_stem", "science", "knowledge"]


def test_queue_b_scales_into_a_late_start():
    q = plan_queue("B", None, utc("2026-12-02T12:00:00Z"), utc("2026-12-04T02:30:00Z"))
    assert [s["name"] for s in q["slots"]] == ["customer", "tools", "instructions"]
    assert q["scale"] < 1 and q["slots"][-1]["score_by"] == "2026-12-04T02:30:00Z"
    assert q["slots"][0]["modes"] == "off=0.6,low=0.4"


def test_routes_pick_best_passing_teacher():
    sft = rep(math__en=(0.40, 0.97, 0.005, 200), math__hi=(0.30, 0.96, 0.0, 50),
              customer__en=(0.50, 0.99, 0.0, 100), customer__hi=(0.45, 0.99, 0.0, 50))
    specialists = {
        "math": (["math"], "", rep(math__en=(0.55, 0.98, 0.0, 200), math__hi=(0.42, 0.97, 0.0, 50))),
        # Better accuracy but loops: rejected.
        "customer": (["customer"], "", rep(customer__en=(0.70, 0.99, 0.05, 100), customer__hi=(0.60, 0.99, 0.0, 50))),
    }
    big = rep(math__en=(0.75, 0.99, 0.0, 200), customer__en=(0.90, 0.99, 0.0, 100))
    r = routes(sft, specialists, big, {"domains": {"math": True, "code": False}})
    assert r["routes"]["math@en"] == "4b" and r["routes"]["math@indic"] == "math"
    # The 4B scores best on English customer but customer is not a gate domain.
    assert r["routes"]["customer@en"] == "sft" and r["routes"]["customer@indic"] == "customer"
    assert routes(sft, specialists, big)["routes"]["math@en"] == "math"
    assert abs(sum(t["share"] for t in r["table"].values()) - 1) < 1e-3
    assert "math@en=" in r["mix"] and 0 < r["specialist_share"] < 1


if __name__ == "__main__":
    import sys
    failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            try:
                fn(); print("ok  ", name)
            except Exception:
                import traceback
                failed += 1; print("FAIL", name); traceback.print_exc()
    sys.exit(1 if failed else 0)
