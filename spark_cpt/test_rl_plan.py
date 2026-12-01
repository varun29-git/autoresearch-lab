"""Checks of the specialist chain decisions (spark_cpt.rl_plan).

    PYTHONPATH=. python3 spark_cpt/test_rl_plan.py
"""
from __future__ import annotations

from spark_cpt.rl_plan import gate, plan_queue, routes, utc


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


def test_queue_keeps_the_written_hours_when_the_window_is_long():
    start, end = utc("2026-12-02T00:00:00Z"), utc("2026-12-04T02:30:00Z")
    q = plan_queue("A", {"domains": {"math": True, "code": True, "science": True}}, start, end)
    assert [s["name"] for s in q["slots"]] == ["indic_stem", "tools"]
    assert q["scale"] == 1 and [s["hours"] for s in q["slots"]] == [12, 12]
    assert q["slots"][0]["langs"] == "!en" and q["slots"][0]["mix"] == {"math": 0.6, "science": 0.4}
    assert q["slots"][-1]["score_by"] == "2026-12-03T01:30:00Z"
    same = plan_queue("A", None, start, end)
    assert [s["name"] for s in same["slots"]] == ["indic_stem", "tools"]
    b = plan_queue("B", None, start, end)
    assert [s["name"] for s in b["slots"]] == ["instructions", "customer", "knowledge"]
    assert b["scale"] == 1 and [s["hours"] for s in b["slots"]] == [10, 8, 10]
    assert b["slots"][0]["modes"] == "off=0.6,low=0.4" and b["slots"][1]["kl"] == 1e-3


def test_queue_b_scales_into_a_late_start():
    q = plan_queue("B", None, utc("2026-12-03T18:00:00Z"), utc("2026-12-04T02:30:00Z"))
    assert [s["name"] for s in q["slots"]] == ["instructions", "customer", "knowledge"]
    assert q["scale"] < 1 and q["slots"][-1]["score_by"] == "2026-12-04T02:30:00Z"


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
    # English customer uses the same tool tokens. The 4B's higher score wins. Indic stays with the specialist.
    assert r["routes"]["customer@en"] == "4b" and r["routes"]["customer@indic"] == "customer"
    assert routes(sft, specialists, big)["routes"]["math@en"] == "4b"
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
