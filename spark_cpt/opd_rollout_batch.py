"""Bound native decoder cache reservations, retaining every prompt and token cap.

The native graph sampler allocates at least 64 rows, rounded to 64, and at
least 16K context, rounded to 4K. Count those physical reservations rather
than just the number of live rows. Long prompts/caps use smaller calls.
"""
from __future__ import annotations


def cache_slots(prompts, caps, indices, group=1):
    rows = max(64, ((len(indices)*group+63)//64)*64)
    span = max(len(prompts[i]) for i in indices)+max(caps[i] for i in indices)
    capacity = max(16384, ((span+4095)//4096)*4096)
    return rows*capacity


def rollout_groups(prompts, caps, *, group=1, row_limit=128, slot_limit=2097152):
    if (len(prompts) != len(caps) or group < 1 or row_limit < group
            or slot_limit < 64*16384 or any(c < 1 for c in caps)):
        raise ValueError('invalid bounded rollout batch')
    if not prompts:
        return []
    # A single long request already reserves at least 64 physical cache rows.
    # Fill that unavoidable reservation rather than issuing 64 singleton calls.
    slot_limit = max(slot_limit, max(cache_slots(prompts,caps,[i],group)
                                    for i in range(len(prompts))))
    indices = list(range(len(prompts)))
    if len(indices)*group <= row_limit and cache_slots(prompts,caps,indices,group) <= slot_limit:
        return [indices]
    # Similar completion budgets/prefixes reduce max-prefix + max-cap padding.
    indices.sort(key=lambda i:(caps[i],len(prompts[i]),i))
    chunks, current = [], []
    for i in indices:
        proposed = current+[i]
        if current and (len(proposed)*group > row_limit or
                        cache_slots(prompts,caps,proposed,group) > slot_limit):
            chunks.append(current);current=[]
        current.append(i)
    if current:
        chunks.append(current)
    return chunks


def bounded_prefill_tokens(longest, requested):
    """Keep the usual 64K-by-8K prefill mask area for longer prefixes."""
    if longest < 1 or requested < 1:
        raise ValueError('positive prefill lengths required')
    return max(longest, min(requested, 65536*8192//longest))
