from copy import deepcopy

from spark_rl.round_selection import select_reference_candidate


def report(code=.30):
    return dict(code=dict(n=200, accuracy=code, closed=.98, looped=.01),
                math=dict(n=64, accuracy=.60, closed=.99, looped=.01),
                _composite=(code+.60)/2, _closed=.985, _looped=.01)


def test_beating_parent_does_not_justify_discarding_a_stronger_incumbent():
    # A 29% candidate beats a 17.5% parent and is within the old 3pp
    # regression tolerance, but must not replace a 30% champion.
    decision=select_reference_candidate(report(.30),report(.29))
    assert not decision['accepted']
    assert 'target_accuracy_below_incumbent' in decision['failures']


def test_code_gain_does_not_override_retention_or_completion_regressions():
    base=report();candidate=report(.35)
    candidate['math']['accuracy']=.50
    assert not select_reference_candidate(base,candidate)['accepted']
    candidate=report(.35);candidate['code']['closed']=.94
    assert not select_reference_candidate(base,candidate)['accepted']
    candidate=report(.35);candidate['code']['looped']=.04
    assert not select_reference_candidate(base,candidate)['accepted']


def test_nonregressing_development_candidate_is_not_public_promotion():
    base=report();unchanged=deepcopy(base)
    decision=select_reference_candidate(base,unchanged)
    assert decision['accepted'] and decision['release_admission'] is False
    assert select_reference_candidate(base,report(.35))['accepted']


def test_changed_evaluation_population_cannot_replace_incumbent():
    base=report();candidate=report(.35);candidate['code']['n']=199
    assert not select_reference_candidate(base,candidate)['accepted']
