"""Held-out domain evaluator and regression gate comparing candidates vs parent."""
from __future__ import annotations

from collections import defaultdict

from spark_cpt import rl_rewards as R
from spark_rl.agent_env import run_agent_episode
from spark_rl.harness import verify_many


def evaluate_heldout_pools(
    heldout: dict[str, list[dict]],
    *,
    render_prompt_fn,
    sampler,
    tokenizer,
    dist,
    chunk_size: int = 32,
) -> dict:
    """Greedily evaluate held-out prompts across single-turn and multi-turn agentic pools."""
    sums: dict[tuple[str, str], float] = defaultdict(float)
    pools = sorted(heldout.keys())

    for domain in pools:
        items = [it for idx, it in enumerate(heldout[domain]) if idx % dist.world == dist.rank]
        if domain == "agentic_harness":
            for item in items:
                ep = run_agent_episode(
                    item,
                    render_prompt_fn=lambda msgs, tools: render_prompt_fn(msgs, tools=tools, mode=item.get("mode", "low")),
                    generate_fn=lambda pids, cap: sampler.generate([pids], [cap], group=1, temperature=0.0, seed=42)[0],
                    decode_fn=lambda ids: tokenizer.decode(ids, skip_special_tokens=False),
                    max_turns=int(item.get("max_turns", 6)),
                    turn_cap=int(item.get("cap", 2048)),
                )
                sums[(domain, "n")] += 1
                sums[(domain, "accuracy")] += float(ep.success)
                sums[(domain, "closed")] += 1.0 if ep.turns and not any(len(t.response_ids) == 0 for t in ep.turns) else 0.0
                sums[(domain, "looped")] += 0.0
                sums[(domain, "tokens")] += float(ep.total_generated_tokens)
            continue

        for lo in range(0, len(items), chunk_size):
            chunk = items[lo:lo + chunk_size]
            pids = [
                it.get("prompt_ids") or render_prompt_fn(it["messages"], tools=it.get("tools"), mode=it.get("mode", "low"))
                for it in chunk
            ]
            caps = [int(it["cap"]) for it in chunk]
            res = sampler.generate(pids, caps, group=1, temperature=0.0, seed=42)
            texts = [tokenizer.decode(r["ids"][:-1] if r["finished"] else r["ids"], skip_special_tokens=False) for r in res]
            v_res = verify_many(chunk, texts, [bool(r["finished"]) for r in res])
            for it, r, txt, vr in zip(chunk, res, texts, v_res):
                ok = float(vr.score) * float(vr.lang_ok)
                sums[(domain, "n")] += 1
                sums[(domain, "accuracy")] += ok if it["check"] == "chrf" else float(vr.correct)
                sums[(domain, "closed")] += float(r["finished"])
                sums[(domain, "looped")] += float(R.looped(txt))
                sums[(domain, "tokens")] += float(len(r["ids"]))

    keys = ("n", "accuracy", "closed", "looped", "tokens")
    flat = [sums[(d, k)] for d in pools for k in keys]
    totals = dist.sum(flat, sampler.model.tok_embeddings.weight.device)
    report: dict = {}
    for i, domain in enumerate(pools):
        vals = dict(zip(keys, totals[i * len(keys):(i + 1) * len(keys)]))
        n = max(vals["n"], 1.0)
        report[domain] = {
            "n": int(vals["n"]),
            "accuracy": round(vals["accuracy"] / n, 4),
            "closed": round(vals["closed"] / n, 4),
            "looped": round(vals["looped"] / n, 4),
            "mean_tokens": round(vals["tokens"] / n, 1),
        }
    domains = list(report.keys())
    total_n = max(sum(report[d]["n"] for d in domains), 1)
    composite = round(sum(report[d]["accuracy"] for d in domains) / max(len(pools), 1), 4)
    closed = round(sum(report[d]["closed"] * report[d]["n"] for d in domains) / total_n, 4)
    looped = round(sum(report[d]["looped"] * report[d]["n"] for d in domains) / total_n, 4)
    report["_composite"] = composite
    report["_closed"] = closed
    report["_looped"] = looped
    return report


def compare_against_baseline(base: dict, cand: dict, *, max_domain_drop: float = 0.03) -> dict:
    """Gate a candidate checkpoint: check composite improvement without severe regressions."""
    regressions = []
    for k, b_val in base.items():
        if k.startswith("_") or k not in cand:
            continue
        delta = cand[k]["accuracy"] - b_val["accuracy"]
        if delta < -max_domain_drop:
            regressions.append({"domain": k, "base": b_val["accuracy"], "cand": cand[k]["accuracy"], "delta": round(delta, 4)})
    passed = (
        cand["_composite"] >= base["_composite"]
        and cand["_closed"] >= base["_closed"] - 0.02
        and cand["_looped"] <= max(0.015, 2.0 * base["_looped"])
        and not regressions
    )
    return {
        "passed": passed,
        "composite_delta": round(cand["_composite"] - base["_composite"], 4),
        "closed_delta": round(cand["_closed"] - base["_closed"], 4),
        "looped_delta": round(cand["_looped"] - base["_looped"], 4),
        "regressions": regressions,
    }
