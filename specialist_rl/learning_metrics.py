"""Distinguish task-success learning signal from reward shaping alone."""
from collections import defaultdict
from contextvars import ContextVar


GROUP_TRACE = ContextVar("specialist_group_trace", default=None)


def group_record(item, rewards, facts, group):
    natural = facts[:group]
    successes = sum(bool(fact["correct"]) for fact in natural)
    varied = bool(rewards) and max(rewards) > min(rewards)
    scores = [float(fact.get("score", fact["correct"])) * float(fact.get("lang_ok", 1)) for fact in facts]
    score_varied = bool(scores) and max(scores) > min(scores)
    return {"id": item["id"], "pool": item["pool"], "mode": item.get("mode", "off"),
            "samples": len(natural), "successes": successes,
            "mixed_success": 0 < successes < len(natural),
            "reward_varied": varied,
            "outcome_score_varied": score_varied,
            "shaping_only": varied and not score_varied and not any(fact["correct"] for fact in facts),
            "forced_only_success": successes == 0 and any(fact["correct"] for fact in facts[group:])}


def summarize_groups(records):
    output = defaultdict(lambda: defaultdict(int))
    for row in records:
        cell = output[row["pool"]]
        cell["observed_groups"] += 1
        cell["all_wrong_groups"] += int(row["successes"] == 0)
        cell["all_correct_groups"] += int(row["successes"] == row["samples"] and row["samples"] > 0)
        cell["mixed_success_groups"] += int(row["mixed_success"])
        cell["shaping_only_groups"] += int(row["shaping_only"])
        cell["forced_only_success_groups"] += int(row["forced_only_success"])
        cell["reward_varied_groups"] += int(row["reward_varied"])
        cell["outcome_score_varied_groups"] += int(row["outcome_score_varied"])
    return {pool: dict(cell) for pool, cell in output.items()}
