from spark_cpt.qad_bench import grade,repetition,visible


def test_thinking_cannot_receive_credit_without_a_final_answer():
    row=dict(task='gsm8k',mode='high',gold='reasoning #### 12')
    assert not grade(row,'I think the answer is 12')
    assert grade(row,'English reasoning</think>उत्तर १२')
    assert visible('hidden 12','low') is None
    assert visible('12','off')=='12'


def test_repeated_tails_and_choice_parser_are_visible_to_the_gate():
    assert repetition(list(range(16))*4)
    assert not repetition(list(range(100)))
    assert grade(dict(task='science',mode='high',gold='B'),'Consider A then C.</think>B')
