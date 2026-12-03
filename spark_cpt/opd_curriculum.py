"""Bounded draws and a checkpointed scheduling ledger distinct from lifetime work."""
from __future__ import annotations

import copy

from spark_cpt.opd_budget import BUCKETS, TargetBudget


def initialize_curriculum(state, mode_shares, token_shares, *, reset=False):
    if reset or 'curriculum' not in state:
        state['curriculum'] = dict(
            origin_step=state['step'],
            lifetime_targets_at_origin=copy.deepcopy(state['target_budget']['targets']),
            budget=TargetBudget(token_shares).state_dict(),
            mode_targets={b:dict.fromkeys(mode_shares,0) for b in BUCKETS},
            agent_objective_targets={m:{} for m in mode_shares},
            source_group_targets={b:{m:{} for m in mode_shares}
                                  for b in ('math','science','agentic_customer_service')},
            native_language_targets={m:dict.fromkeys(('hi','bn','ta','te','kn','mr','gu'),0)
                                     for m in mode_shares},
            native_agent_language_targets={m:dict.fromkeys(('hi','bn','ta','te','kn','mr','gu'),0)
                                           for m in mode_shares},
            seen_ids={b:set() for b in BUCKETS},
            seen_parents={b:set() for b in BUCKETS})
    return state['curriculum']


def bounded_draw_count(rows, *, cursor, world, maximum, cost, target_limit):
    """Both ranks independently bound the *same* draw against all-rank costs.

    Costs are conservative response budgets for generation, the entire context
    for a multi-turn episode, or exact visible-label counts for replay. No
    response is shortened, and no already generated target is discarded.
    """
    if not rows or min(world, maximum, target_limit)<1:
        raise ValueError('positive nonempty draw bounds required')
    total=0
    for i in range(maximum):
        additional=sum(cost(rows[((cursor+i)*world+r)%len(rows)]) for r in range(world))
        if additional<1:
            raise ValueError('draw contains no targets')
        if total+additional>target_limit:
            if i==0:
                raise ValueError('one complete rank-distinct draw exceeds the wave budget')
            return i
        total+=additional
    return maximum
