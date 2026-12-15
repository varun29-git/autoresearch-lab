import hashlib
import pytest
from spark_rl.completion_teaching import completion_profile,verified_python_reference,recover_single_user_turn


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


def test_recovered_prompt_must_roundtrip_including_system_and_mode():
    class Tok:
        def token_to_id(self,s):return {'<|User|>':20,'<|Bot|>':21,'</think>':4}[s]
        def decode(self,ids,**kw):return 'question' if ids==[30] else 'answer'
    row=dict(mode='low',ids=[0,20,30,1,0,21,3,40,4,50,1],loss_spans=[[7,11]])
    prompt=lambda messages,mode:row['ids'][:7]
    assert recover_single_user_turn(row,Tok(),prompt)[1]=='answer'
    with pytest.raises(ValueError):recover_single_user_turn(row,Tok(),lambda messages,mode:[0,20,30])
