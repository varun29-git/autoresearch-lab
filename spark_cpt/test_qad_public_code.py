from spark_cpt.qad_public_code import reference,source_prompt


def test_code_reference_requires_execution_and_binds_the_actual_final_program():
    row=dict(pass_rate='1.0',judgement='right',solution='print(42)',
             r1_generation='<think>Compute the exact result.</think>```python\nprint(42)\n```')
    assert reference(row)==('Compute the exact result.','```python\nprint(42)\n```')
    assert reference(dict(row,pass_rate='-1')) is None
    assert reference(dict(row,pass_rate='.99')) is None
    assert reference(dict(row,solution='print(43)')) is None
    assert reference(dict(row,r1_generation='<think>Unfinished')) is None
    assert reference(dict(row,solution=None)) is None
    assert reference(dict(row,judgement=None)) is None


def test_null_prompt_does_not_get_replaced_by_example_text():
    assert source_prompt('open-r1/codeforces',dict(description=None,examples=[{'input':'1','output':'2'}])) is None
    assert source_prompt('open-r1/codeforces',dict(description='Problem',input_format='one number',
        output_format='the answer',examples=[{'input':'1','output':'2'}],note='note'))==(
        'Problem\n\nInput\n\none number\n\nOutput\n\nthe answer\n\nExamples\n\nInput\n\n1\n\nOutput\n\n2\n\nNote\n\nnote')
