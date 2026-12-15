import hashlib
import pytest
from spark_rl.completion_teaching import completion_profile,verified_python_reference


def test_every_assistant_eos_is_supervised():
    row=dict(mode='low',ids=[0]+[40]*8+[9,50,51,1],loss_spans=[[1,13]])
    assert completion_profile(row,think_close_id=9)['all_assistant_eos_scored']
    row['loss_spans']=[[1,12]]
    with pytest.raises(ValueError):completion_profile(row,think_close_id=9)


def test_complete_off_and_genuine_thinking_are_distinct():
    row=dict(mode='off',ids=[0,30,40,1],loss_spans=[[2,4]])
    assert completion_profile(row,think_close_id=9)['thinking_targets']==0
    row['mode']='high'
    with pytest.raises(ValueError):completion_profile(row,think_close_id=9)


def test_reference_binding_and_full_suite_are_mandatory():
    code='print(1)\n';r=dict(check='code',reference=code,reference_verification=dict(passed=5,total=5,
        reference_sha256=hashlib.sha256(code.encode()).hexdigest(),suite_sha256='suite'))
    assert verified_python_reference(r)==code
    r['reference']='print(2)\n'
    with pytest.raises(ValueError):verified_python_reference(r)
