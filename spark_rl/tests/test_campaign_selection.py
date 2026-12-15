from copy import deepcopy
from spark_rl.campaign_selection import select_campaign_candidate
from spark_rl.specialists import specialist_spec
from spark_rl.code_curriculum import outcome_support_window


def report(code=.3, math=.6, loop=.1, identity=True):
    return dict(code=dict(n=400, accuracy=code, closed=.9, looped=loop),
                math=dict(n=100, accuracy=math, closed=.95, looped=.01),
                _composite=(code+math)/2, _closed=.91, _looped=loop,
                _cap_hit=.09, _identity=dict(passed=identity))


def test_repetition_diagnostic_is_not_substituted_for_task_correctness():
    gate=select_campaign_candidate(report(),report(code=.35,loop=.2))
    assert gate['accepted'] and not gate['release_admission']
    assert gate['broad_loop_flag_delta']==.1


def test_code_gain_cannot_override_retention_identity_or_population():
    assert not select_campaign_candidate(report(),report(code=.29))['accepted']
    assert not select_campaign_candidate(report(),report(code=.35,math=.5))['accepted']
    assert not select_campaign_candidate(report(),report(code=.35,identity=False))['accepted']
    candidate=deepcopy(report(code=.35));candidate['code']['n']=399
    assert not select_campaign_candidate(report(),candidate)['accepted']
    candidate=deepcopy(report(code=.35));candidate['_cap_hit']=.2
    assert not select_campaign_candidate(report(),candidate)['accepted']


def test_code_profile_uses_sampled_eos_and_binary_outcomes():
    spec=specialist_spec('code')
    assert not spec.use_forced_close and spec.length_weight==0
    assert spec.caps==dict(off=8192,low=16384,high=16384)


def test_sparse_ordinary_outcomes_require_teaching_after_twenty_updates():
    low=[dict(code_signal=dict(groups=16,learning_groups=2)) for _ in range(20)]
    assert outcome_support_window(low)['repair_required']
    assert outcome_support_window(low)['mixed_fraction']==.125
    assert outcome_support_window(low[:19]) is None
    healthy=[dict(code_signal=dict(groups=16,learning_groups=8)) for _ in range(20)]
    assert not outcome_support_window(healthy)['repair_required']
