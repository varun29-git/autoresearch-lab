"""Corrected scoring functions for strict science labels and Unicode-aware knowledge."""
from __future__ import annotations

from specialist_rl.language_data import knowledge_reward
from specialist_rl.stem import _terminal_answer


def correctness(item, text, fallback=None):
    if item.get("mode") in ("low", "high") and "</think>" not in text:
        return 0.0, 0.0
    if item["check"] == "letter":
        prediction, problem = _terminal_answer(text)
        return float(prediction == str(item["gold"]).strip().upper()), 0.0
    if item["check"] == "short_answer":
        return knowledge_reward(item, text), 0.0
    if fallback is None:
        from spark_cpt.rl_train import correctness as fallback
    return fallback(item, text)


def judged(item, result, text, value):
    from spark_cpt import rl_rewards as rewards
    from spark_cpt.rl_train import CORRECT, abstained_item
    target = item.get("target") or item["lang"]
    gate = rewards.language_gate(text, target, romanized_ok=bool(item.get("romanized_user")))
    return {
        "id": item["id"], "pool": item["pool"], "lang": item["lang"], "check": item["check"],
        "score": float(value * gate), "ok": value * gate >= CORRECT and result["finished"],
        "finished": bool(result["finished"]), "looped": rewards.looped(text),
        "abstained": abstained_item(item, text), "tokens": len(result["ids"]),
    }


def score_group(item, texts, results, scores=None):
    from spark_cpt import rl_rewards as rewards
    from spark_cpt.rl_train import CORRECT
    scores = scores or [correctness(item, text) for text in texts]
    facts = []
    for text, result, (score, bonus) in zip(texts, results, scores):
        lang_ok = rewards.language_gate(text, item.get("target") or item["lang"],
                                       romanized_ok=bool(item.get("romanized_user")))
        facts.append({"score": float(score), "bonus": bonus, "lang_ok": lang_ok,
                      "tokens": len(result["ids"]), "finished": bool(result["finished"]),
                      "looped": rewards.looped(text)})
    corrects = [fact["score"] * fact["lang_ok"] >= CORRECT and fact["finished"] for fact in facts]
    lengths = [fact["tokens"] for fact in facts]
    finished = [fact["finished"] for fact in facts]
    bonuses = ([0.0] * len(facts) if item["check"] == "chrf"
               else rewards.length_bonuses(lengths, corrects, finished))
    output = []
    for fact, ok, length in zip(facts, corrects, bonuses):
        fact["correct"] = ok
        repetition = rewards.REPETITION_COST if fact["looped"] else 0.0
        overlong = rewards.overlong_penalty(fact["tokens"], item["cap"])
        # Preserve the documented preference for a completed correct answer.
        # Stacking both costs previously put it below a short wrong answer.
        if ok:
            overlong = min(overlong, max(0.0, 0.5 - repetition))
        output.append(rewards.combine(
            fact["score"], lang_ok=fact["lang_ok"], fmt_bonus=fact["bonus"],
            repetition=repetition,
            truncated=not fact["finished"], overlong=overlong,
            length=length,
        ))
    return output, facts
