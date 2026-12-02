"""Serializable target-token allocation; shared ledger settled across all ranks.

Choose work using actual trained target counts, not raw corpus row counts.
Callers must aggregate all-rank counts before settlement and save this state in
the same checkpoint as weights, optimizer, cursors and RNG state.
"""
from __future__ import annotations

import math


BUCKETS = ('agentic_customer_service', 'math', 'code', 'science', 'indic_retention')


class TargetBudget:
    def __init__(self, shares, state=None):
        if (set(shares) != set(BUCKETS) or any(not math.isfinite(v) or v <= 0 for v in shares.values())
                or not math.isclose(sum(shares.values()), 1, abs_tol=1e-9)):
            raise ValueError('five positive normalized bucket shares required')
        self.shares = dict(shares)
        self.targets = {b: 0 for b in BUCKETS}
        self.presentations = {b: 0 for b in BUCKETS}
        if state is not None:
            if state['shares'] != self.shares:
                raise ValueError('resume allocation differs; declare an explicit fork')
            for name in ('targets', 'presentations'):
                value = state[name]
                if set(value) != set(BUCKETS) or any(type(n) is not int or n < 0 for n in value.values()):
                    raise ValueError('invalid saved allocation ledger')
                setattr(self, name, dict(value))

    def next_bucket(self, available=BUCKETS):
        if set(available) != set(BUCKETS):
            raise ValueError('a required bucket is empty; do not silently renormalize the mixture')
        # Weighted fair service: once a large rollout overshoots, other buckets
        # catch up before more work is drawn from the overshooting bucket.
        return min(BUCKETS, key=lambda b: (self.targets[b] / self.shares[b], BUCKETS.index(b)))

    def settle(self, bucket, trained_targets, presentations):
        if bucket not in self.shares or any(type(n) is not int or n < 0 for n in (trained_targets, presentations)):
            raise ValueError('invalid measured allocation counters')
        if trained_targets == 0:
            raise ValueError('no trained targets; prevent an endless empty bucket loop')
        self.targets[bucket] += trained_targets
        self.presentations[bucket] += presentations

    def state_dict(self):
        return dict(shares=dict(self.shares), targets=dict(self.targets), presentations=dict(self.presentations))

    def report(self):
        total = sum(self.targets.values())
        return dict(targets=dict(self.targets), presentations=dict(self.presentations),
                    target_shares={b: self.targets[b] / max(total, 1) for b in BUCKETS})
