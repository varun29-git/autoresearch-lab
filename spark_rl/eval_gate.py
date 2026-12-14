"""Held-out domain evaluator and regression gate comparing candidates vs parent."""
from __future__ import annotations

from collections import defaultdict

from spark_cpt import rl_rewards as R
from spark_rl.agent_env import run_agent_episode
from spark_rl.harness import verify_many
from spark_rl.evaluation_evidence import EvaluationRecorder, compare_reports


def evaluate_heldout_pools(
    heldout: dict[str, list[dict]],
    *,
    render_prompt_fn,
    sampler,
    tokenizer,
    dist,
    chunk_size: int = 32,
    records_path=None,
    checkpoint=None,
) -> dict:
    """Greedily evaluate held-out prompts across single-turn and multi-turn agentic pools."""
    sums: dict[tuple[str, str], float] = defaultdict(float)
    pools = sorted(heldout.keys())
    recorder=EvaluationRecorder(records_path,checkpoint)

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
                closed=bool(ep.turns) and all(getattr(t,'finished',False) for t in ep.turns)
                accuracy=float(ep.success and closed)
                sums[(domain, "accuracy")] += accuracy
                text='\n'.join(tokenizer.decode(t.response_ids,skip_special_tokens=False) for t in ep.turns)
                repeated=bool(R.looped(text))
                sums[(domain, "closed")] += float(closed)
                sums[(domain, "looped")] += float(repeated)
                sums[(domain, "tokens")] += float(ep.total_generated_tokens)
                recorder.add(domain,item,accuracy=accuracy,closed=closed,looped=repeated,
                    tokens=ep.total_generated_tokens,cap_hit=not closed,response=text)
            continue

        rounds_length=(len(heldout[domain])+dist.world-1)//dist.world
        for lo in range(0, rounds_length, chunk_size):
            chunk = items[lo:lo + chunk_size]
            pids = [
                it.get("prompt_ids") or render_prompt_fn(it["messages"], tools=it.get("tools"), mode=it.get("mode", "low"))
                for it in chunk
            ]
            caps = [int(it["cap"]) for it in chunk]
            res = sampler.generate(pids, caps, group=1, temperature=0.0, seed=42) if chunk else []
            texts = [tokenizer.decode(r["ids"][:-1] if r["finished"] else r["ids"], skip_special_tokens=False) for r in res]
            from spark_rl.remote_verifier import collectively_verify
            v_res = collectively_verify(dist,lambda:verify_many(chunk, texts, [bool(r["finished"]) for r in res]),attempts=3)
            for it, r, txt, vr in zip(chunk, res, texts, v_res):
                closed=bool(r['finished'] and (it.get('mode','low')=='off' or '</think>' in txt))
                ok = float(vr.score) * float(vr.lang_ok) * float(closed)
                sums[(domain, "n")] += 1
                sums[(domain, "accuracy")] += ok if it["check"] == "chrf" else float(vr.correct)
                sums[(domain, "closed")] += float(closed)
                sums[(domain, "looped")] += float(R.looped(txt))
                sums[(domain, "tokens")] += float(len(r["ids"]))
                recorder.add(domain,it,accuracy=ok if it['check']=='chrf' else float(vr.correct),
                    closed=closed,looped=R.looped(txt),tokens=len(r['ids']),
                    cap_hit=not r['finished'] and len(r['ids'])>=it['cap'],response=txt)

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
    return recorder.finish(report,dist)


def compare_against_baseline(base: dict, cand: dict, **kwargs) -> dict:
    return compare_reports(base,cand,**kwargs)
