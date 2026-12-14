import copy
from types import SimpleNamespace
import pytest
from spark_rl.code_curriculum import draw,observe,priority,repair_request
from spark_rl.code_repair import verify_request,render_repair
from spark_rl.remote_verifier import InvalidCodeVerdict


def test_global_curriculum_is_reproducible_without_rank_collisions():
    rows=[dict(id=str(i)) for i in range(100)]
    history={str(i):dict(correct=4,total=8) for i in range(50)}
    a=draw(rows,history,count=32,seed='a',cursor=5)
    b=draw(list(reversed(rows)),copy.deepcopy(history),count=32,seed='a',cursor=5)
    assert a==b
    assert len({r['id'] for r in a})==32
    assert not {r['id'] for r in a[::2]} & {r['id'] for r in a[1::2]}
    assert draw(rows,history,count=32,seed='a',cursor=6)!=a


def test_curriculum_prefers_outcome_support_but_explores_unsolved_tasks():
    assert priority(dict(correct=4,total=8))>priority({})>priority(dict(correct=0,total=32))
    rows=[dict(id=str(i)) for i in range(100)]
    history={str(i):dict(correct=0,total=32) for i in range(100)}
    for i in range(50):history[str(i)]=dict(correct=4,total=8)
    chosen=[r for step in range(20) for r in draw(rows,history,count=16,seed='test',cursor=step)]
    mixed=sum(int(r['id'])<50 for r in chosen)
    assert mixed>len(chosen)*.7
    assert mixed<len(chosen) # Exploration prevents permanent starvation.
    observe(history,[dict(id='new',correct=2,total=8),dict(id='new',correct=1,total=8)])
    assert history['new']==dict(correct=3,total=16)
    with pytest.raises(ValueError):observe(history,[dict(id='new',correct=9,total=8)])


def task():
    return dict(id='train1',domain='code',check='code',family='problem1',
        messages=[dict(role='user',content='Print five.')],reference='print(5)',
        gold=dict(tests=[dict(input='',output='5')]))


def test_reference_repair_requires_full_valid_suite_and_training_identity():
    item=task();r=repair_request(item,'```python\nprint(4)\n```','wrong_answer',step=2,finished=True)
    good=dict(score_valid=True,passed=1,total=1,attempted=1,success=True,error=None)
    client=SimpleNamespace(check_code=lambda *args:good)
    proof=verify_request(r,allowed_items={item['id']:item},client=client)
    assert proof['passed']==1
    with pytest.raises(ValueError,match='outside'):verify_request(r,allowed_items={},client=client)
    bad=SimpleNamespace(check_code=lambda *args:dict(good,score_valid=False))
    with pytest.raises(InvalidCodeVerdict):verify_request(r,allowed_items={item['id']:item},client=bad)
    changed=copy.deepcopy(r);changed['item']['reference']='print(0)'
    with pytest.raises(ValueError):verify_request(changed,allowed_items={item['id']:item},client=client)
    class Renderer:
        def render(self,messages,*args,**kwargs):
            assert 'print(4)' in messages[1]['content']
            assert 'print(5)' in messages[-1]['content']
            return dict(ids=[0,4,3,5,6,1],loss_spans=[[1,3],[4,6]]),None
    row,_=render_repair(r,proof,Renderer())
    assert row['loss_spans']==[[4,6]]
    assert row['family']=='problem1'
