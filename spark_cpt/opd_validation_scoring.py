"""Auditable validation scoring, using upstream instruction checkers unchanged."""
from __future__ import annotations

import ast
import copy
from functools import lru_cache
import importlib.util
import os
from pathlib import Path
import random
import re


def constraint_conflict(row):
    """Conservative exclusions for observed cross-constraint failures.

    Upstream benchmark checkers remain unchanged. These rules qualify our
    training/development inputs, rather than quietly redefining their scores.
    """
    ids=row['gold']['instruction_id_list'];kwargs=row['gold']['kwargs']
    names=set(ids)
    specs=list(zip(ids,kwargs))
    if 'detectable_format:json_format' in names:
        incompatible={'detectable_format:number_bullet_lists','detectable_format:multiple_sections',
                      'detectable_format:title','detectable_format:constrained_response',
                      'combination:two_responses','combination:repeat_prompt',
                      'startend:postscript','startend:end_checker'}
        if names & incompatible:return 'json_combined_with_external_text_format'
    if 'uniqueness:no_repeat_words' in names or any('unique' in n or 'no_repeat' in n for n in names):
        for name,spec in specs:
            for key,value in (spec or {}).items():
                if 'frequency' in key and isinstance(value,int) and value>1:
                    return 'unique_words_conflict_with_repetition'
    required=set();forbidden=set()
    for name,spec in specs:
        spec=spec or {}
        if name.endswith(':existence'):
            required.update(str(x).casefold() for x in spec.get('keywords',[]))
        if name.endswith(':forbidden_words'):
            forbidden.update(str(x).casefold() for x in spec.get('forbidden_words',[]))
    if required & forbidden:return 'required_keyword_is_forbidden'
    # These constraints corrupt executable identifiers/syntax or encourage long
    # prose for a requested program. Keep ordinary formatting tasks elsewhere.
    user=row.get('user','')
    code_task=bool(re.search(r'\b(?:write|implement|develop|construct|create)\b.{0,90}\b(?:function|class|code|program)\b',user,re.I|re.S))
    if code_task and (names & {'change_case:english_capital','change_case:english_lowercase',
                              'punctuation:no_comma','punctuation:no_period'} or
                      any('first_word' in n or 'last_word' in n for n in names)):
        return 'program_task_conflicts_with_text_transform'
    return None


@lru_cache(maxsize=1)
def indic_registry():
    root = Path(os.environ['INDICIFEVAL_ROOT'])
    spec = importlib.util.spec_from_file_location('ci1_indicifeval_registry', root/'instructions_registry.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.INSTRUCTION_DICT


def checker_registry(row):
    import langdetect
    langdetect.DetectorFactory.seed = 0
    if row.get('check') == 'indicifeval':
        return indic_registry()[row['lang']]
    from spark_cpt.rl_if import registry
    return registry()


def instruction_flags(row, text, *, registry=None):
    """Official strict constraints, without the legacy 80-distinct-word floor.

    Task adequacy is a separate diagnostic; following format alone does not
    establish factual or helpful content. Checker failures abort the monitor.
    """
    if registry is None:
        registry = checker_registry(row)
    answer = text.rsplit('</think>', 1)[-1].strip()
    ids, kwargs = row['gold']['instruction_id_list'], row['gold']['kwargs']
    if not ids or len(ids) != len(kwargs):
        raise ValueError('invalid instruction checker contract')
    flags = []
    for name, raw in zip(ids, kwargs):
        checker = registry[name](name)
        checker.build_description(**{k: v for k, v in (raw or {}).items() if v is not None})
        args = checker.get_instruction_args()
        if args and 'prompt' in args:
            checker.build_description(prompt=row['user'])
        flags.append(bool(answer) and bool(checker.check_following(answer)))
    return flags


def instruction_contract(row, *, registry=None):
    """Reject unspecified random defaults instead of inventing new gold."""
    if registry is None:
        registry = checker_registry(row)
    ids, kwargs = row['gold']['instruction_id_list'], row['gold']['kwargs']
    if not ids or len(ids) != len(kwargs):
        return 'invalid_constraint_alignment'
    conflict=constraint_conflict(row)
    if conflict:return conflict
    if {'change_case:english_lowercase','change_case:english_capital'} <= set(ids):
        return 'contradictory_case_constraints'
    lower, upper = 0, float('inf')
    for name, raw in zip(ids, kwargs):
        if name != 'length_constraints:number_words':
            continue
        spec = raw or {}
        n, relation = spec.get('num_words'), spec.get('relation')
        if isinstance(n,int):
            if relation == 'less than':upper=min(upper,n-1)
            elif relation == 'at least':lower=max(lower,n)
            elif relation == 'exactly':lower=max(lower,n);upper=min(upper,n)
    if lower > upper:
        return 'contradictory_word_limits'
    state = random.getstate()
    try:
        for name, raw in zip(ids, kwargs):
            values = []
            for seed in (17, 71, 114, 991):
                random.seed(seed)
                checker = registry[name](name)
                checker.build_description(**{k: v for k, v in (raw or {}).items() if v is not None})
                values.append(copy.deepcopy(checker.get_instruction_args()))
            if any(v != values[0] for v in values[1:]):
                return 'unspecified_random_constraint'
            # Exercise the configured checker on ordinary malformed/short
            # responses before spending GPU time on this task.
            args=checker.get_instruction_args()
            if args and 'prompt' in args:
                checker.build_description(prompt=row['user'])
            for fixture in ('A short validation fixture.', '{not valid json'):
                checker.check_following(fixture)
    except Exception:
        return 'invalid_constraint_configuration'
    finally:
        random.setstate(state)
    return None


def semantic_instruction(row, text):
    """Task correctness only when an authoritative answer was actually supplied."""
    specification=row.get('semantic_gold')
    if specification is None:return None
    import json
    answer=text.rsplit('</think>',1)[-1].strip()
    answer=re.sub(r'^```(?:json)?\s*|\s*```$','',answer,flags=re.I)
    try:
        parsed=json.loads(answer)
        value=parsed['answer']
    except (ValueError,TypeError,KeyError):return False
    if specification['check']=='letter':
        return isinstance(value,str) and value.strip().upper()==specification['gold']
    if specification['check']=='math':
        from spark_cpt.rl_train import correctness
        return bool(correctness(dict(check='math',gold=specification['gold']),
                                '\\boxed{'+str(value)+'}')[0]>=.999)
    raise ValueError('unsupported authoritative instruction answer')


def grade_code(row, text, client):
    """Preserve execution failure categories; never execute on the trainer."""
    from spark_cpt.rl_code import extract_code
    code = extract_code(text)
    if not code or not code.strip():
        return dict(score=0., category='missing_python_block', passed=0,
                    total=len(row['gold']['tests']))
    try:
        ast.parse(code)
    except (SyntaxError, ValueError, RecursionError):
        return dict(score=0., category='syntax_error', passed=0,
                    total=len(row['gold']['tests']))
    result = client.check_code(code, row['gold'])
    return dict(score=float(result['success']), category=result.get('error') or 'passed',
                passed=result['passed'], total=result['total'], attempted=result.get('attempted'))
