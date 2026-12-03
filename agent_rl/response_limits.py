"""Shared generated-response budgets for prepared OPD and tool turns."""
from __future__ import annotations


def response_caps(off=None, thinking=None):
    if off is None and thinking is None:
        return None
    if any(type(value) is not int or value < 1 for value in (off, thinking)):
        raise ValueError('provide positive off and thinking response caps together')
    return dict(off=off, low=thinking, high=thinking)


def completion_cap(mode, prompt_tokens, context, caps, fallback):
    requested = caps[mode] if caps is not None else fallback
    return min(requested, context+1-prompt_tokens)


def reset_monitor_for_caps(state, previous, current):
    """New budgets require a new quality baseline, while retaining draw state."""
    if previous == current:
        return False
    state['monitor_protocol_change'] = dict(reason='response_caps', previous=previous,
        current=current, previous_best=state.get('best'))
    state.update(baseline=None, best=None, strikes=0, restores=0)
    state.pop('best_report', None)
    return True
