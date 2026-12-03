"""CPU policy contracts for the opt-in post-OPD RLVR phase.

Artifacts and generated recipes belong outside the repository. This module
does not launch jobs, execute programs, or alter the active OPD campaign.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime
import hashlib
import json
import math

MODES = ('off', 'low', 'high')
LANGS = ('en', 'hi', 'bn', 'ta', 'te', 'kn', 'mr', 'gu')
SHARES = dict(math=.20, code=.20, science=.20, agents=.12,
              instructions=.08, indic_retention=.20)
MODE_SHARES = dict(off=.25, low=.25, high=.50)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def identity(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def timestamp(value):
    if not isinstance(value,str):raise ValueError('phase schedule is not bound')
    parsed = datetime.fromisoformat(value.replace('Z', '+00:00'))
    if parsed.tzinfo is None:
        raise ValueError('schedule requires an explicit timezone')
    return parsed.timestamp()


def recipe(**schedule):
    if set(schedule)-{'start','training_end','finish','extension_deadline'}:
        raise ValueError('unknown schedule field')
    return dict(schema='spark_rlvr_recipe_v1', world_size=2, shares=dict(SHARES),
        mode_shares=dict(MODE_SHARES), response_caps=dict(off=8192, low=16384, high=16384),
        context=32768, group=8, prompts_per_rank=8, agent_prompts_per_rank=4,
        rollout_rows=64, prefill_tokens=65536, microbatch=1, temperature=1.,
        learning_rate=5e-7, warmup_updates=10, kl_coefficient=.01,
        clip_low=.20, clip_high=.28, tis_cap=2., grad_clip=1.,
        loss='dapo_global_token_mean', advantage='center_without_std',
        optimizer_updates_per_batch=1, forced_close=False, permanent_retirement=False,
        truncated_policy_targets=False, repetition_cost=.10, correct_length_cost=.03,
        replay_coefficient=.20, max_resample_waves=4, max_empty_updates=3,
        checkpoint_updates=5, checkpoint_minutes=15., retained_resume_points=1,
        reserve_gib=440, buffer_gib=4, monitor_minutes=90.,
        automatic_extension=False,native_gpu_qualified=False,
        **{name:schedule.get(name) for name in ('start','training_end','finish','extension_deadline')})


def validate_recipe(value):
    if value.get('schema') != 'spark_rlvr_recipe_v1' or value['world_size'] != 2:
        raise ValueError('RLVR requires the declared two-rank recipe')
    for name, expected in [('shares', set(SHARES)), ('mode_shares', set(MODES))]:
        shares = value[name]
        if (set(shares) != expected or any(not math.isfinite(x) or x <= 0 for x in shares.values())
                or abs(sum(shares.values())-1) > 1e-9):
            raise ValueError('incomplete positive allocation: '+name)
    if value['response_caps'] != dict(off=8192, low=16384, high=16384):
        raise ValueError('response caps differ from the approved inference budgets')
    if (value['group'] < 2 or value['prompts_per_rank'] < 1 or value['agent_prompts_per_rank'] < 1
            or value['group']*max(value['prompts_per_rank'],value['agent_prompts_per_rank']) > value['rollout_rows']
            or value['context'] < 32768 or value['microbatch'] != 1):
        raise ValueError('invalid rollout or training memory bounds')
    for field in ('learning_rate', 'temperature', 'grad_clip', 'tis_cap', 'replay_coefficient',
                  'checkpoint_minutes', 'monitor_minutes'):
        if not math.isfinite(value[field]) or value[field] <= 0:
            raise ValueError('invalid positive hyperparameter: '+field)
    if (value['temperature'] != 1 or value['loss'] != 'dapo_global_token_mean'
            or value['advantage'] != 'center_without_std'
            or value['optimizer_updates_per_batch'] != 1 or value['forced_close']
            or value['permanent_retirement'] or value['truncated_policy_targets']):
        raise ValueError('unreviewed RL objective')
    for field in ('kl_coefficient','clip_low','clip_high','repetition_cost','correct_length_cost'):
        if not math.isfinite(value[field]) or not 0 <= value[field] <= .5:
            raise ValueError('invalid bounded loss/reward parameter: '+field)
    if value['retained_resume_points'] != 1 or value['reserve_gib'] < 440 or value['buffer_gib'] < 4:
        raise ValueError('unreviewed storage policy')
    if not timestamp(value['start']) < timestamp(value['training_end']) < timestamp(value['finish']) <= timestamp(value['extension_deadline']):
        raise ValueError('invalid phase schedule')
    return value


def centered_advantages(rewards, eligible):
    """Cap-censored samples are absent from both the baseline and policy loss.

    No per-question standard-deviation scaling; identical outcomes have no
    policy gradient. Do not create a signal by appending a fabricated token.
    """
    if len(rewards) != len(eligible) or len(rewards) < 2:
        raise ValueError('one complete sample group required')
    if any(not math.isfinite(float(x)) for x in rewards):
        raise ValueError('nonfinite reward')
    valid = [float(x) for x,k in zip(rewards,eligible) if k]
    if len(valid) < 2 or max(valid)-min(valid) < 1e-9:
        return [0.]*len(rewards), [False]*len(rewards)
    mean = sum(valid)/len(valid)
    return [float(x)-mean if k else 0. for x,k in zip(rewards,eligible)], list(eligible)


def shaped_reward(*, correct, closed, tokens, cap, looped=False,
                  critical_violation=False, repetition_cost=.10, correct_length_cost=.03):
    if cap < 1 or tokens < 0:
        raise ValueError('invalid response accounting')
    success = bool(correct and closed and not critical_violation)
    # Efficiency cannot make failure preferable to a successful completion.
    value = float(success)
    if critical_violation:
        value = -1.
    elif looped:
        value -= repetition_cost
    if success:
        value -= correct_length_cost*max(0., min(1.,(tokens/cap-.75)/.25))
    return value


def next_cell(targets, shares, mode_targets, mode_shares):
    bucket = min(sorted(shares), key=lambda b: targets.get(b,0)/shares[b])
    mode = min(MODES, key=lambda m: mode_targets.get(bucket,{}).get(m,0)/mode_shares[m])
    return bucket,mode


def parent_counts(rows):
    groups = defaultdict(set)
    for row in rows:
        groups[row['rlvr_bucket']].add(row['family'])
    return {key:len(values) for key,values in groups.items()}
