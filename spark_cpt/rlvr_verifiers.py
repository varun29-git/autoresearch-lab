"""Strict RL math verification; no last-number or reasoning-text fallback."""
from functools import lru_cache

from spark_cpt.rl_extract import last_boxed


@lru_cache(maxsize=32768)
def gold_expression(gold):
    from math_verify import parse
    from spark_cpt.rl_rewards import gold_text,DIGITS
    text=gold_text(gold).translate(DIGITS)
    if not text.strip() or len(text)>1024:
        raise ValueError('math gold is empty or exceeds verifier budget')
    parsed=parse('\\boxed{'+text+'}') or parse(text)
    if not parsed:raise ValueError('math gold cannot be parsed by the required verifier')
    return parsed


def strict_math(text,gold):
    from math_verify import parse,verify
    from spark_cpt.rl_rewards import DIGITS
    expected=gold_expression(gold)
    answer=text.rsplit('</think>',1)[-1].translate(DIGITS)
    boxed=last_boxed(answer)
    if boxed is None or not boxed.strip() or len(boxed)>1024:
        return False
    try:
        prediction=parse('\\boxed{'+boxed+'}')
        return bool(prediction and verify(expected,prediction))
    except Exception:
        # Malformed model math has no answer. Gold/parser availability is
        # checked above and cannot silently become a negative training label.
        return False


def score_response(row,text,result,cap,code_client):
    from spark_cpt.opd_validation import score_response as legacy
    if row.get('check')!='math':return legacy(row,text,result,cap,code_client)
    from spark_cpt.rl_rewards import looped
    closed=bool(result['finished'] and (row['mode']=='off' or '</think>' in text))
    correct=bool(closed and strict_math(text,row['gold']))
    category='passed' if correct else ('capped' if not result['finished'] and len(result['ids'])>=cap else
                                     'unclosed_response' if not closed else 'wrong_or_missing_boxed_answer')
    return dict(id=row['id'],family=row['family'],lang=row.get('lang','en'),target=row.get('target',row.get('lang','en')),
        mode=row['mode'],correct=correct,closed=closed,capped=bool(not result['finished'] and len(result['ids'])>=cap),
        looped=bool(looped(text[-4000:])),tokens=len(result['ids']),grading=dict(score=float(correct),category=category),
        constraint_flags=None,semantic_correct=None,constraint_correct=None)
