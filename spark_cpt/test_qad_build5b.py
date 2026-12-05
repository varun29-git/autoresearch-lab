from spark_cpt.qad_build5b import direct_messages, fingerprints, native_family, tool_trace_ok
from spark_cpt.qad_public_math import references


def test_complete_parallel_tools_required_before_another_assistant():
    start='<|User|>check<|Bot|><tool_call>a</tool_call><tool_call>b</tool_call>'
    result='<|Tool|><tool_response>one</tool_response><tool_response>two</tool_response>'
    assert tool_trace_ok(start+result+'<|Bot|>done')
    assert not tool_trace_ok(start+'<|Bot|>done')
    assert not tool_trace_ok(start+'<|Tool|><tool_response>one</tool_response><|Bot|>done')
    assert not tool_trace_ok('<|Tool|><tool_response>unsolicited</tool_response>')


def test_native_translation_variants_share_a_split_key():
    assert native_family('math2-1234-hi')==native_family('math2-1234-ta')
    assert native_family('math2-1234-gu')!=native_family('math2-5678-gu')


def test_fingerprints_are_stable_and_unicode_word_aware():
    first=list(fingerprints('One two three four five six seven eight nine ten eleven twelve thirteen.'))
    second=list(fingerprints('ONE two three four five six seven eight nine ten eleven twelve thirteen!'))
    assert len(first)==1 and first==second


def test_math_reference_requires_independent_verifier_and_complete_thought():
    row=dict(generations=['<think>wrong</think>wrong','<think>right</think>42','<think>cut</think>42'],
             correctness_math_verify=[False,True,True],correctness_llama=[True,False,True],
             is_reasoning_complete=[True,True,False])
    assert list(references(row))==[('right','42')]


def test_unaligned_or_unclosed_references_are_not_accepted():
    row=dict(generations=['<think>cut off','<think>extra</think>42'],
             correctness_math_verify=[True],is_reasoning_complete=[True])
    assert list(references(row))==[]


def test_direct_conversion_preserves_source_instruction_and_final_answer():
    system=('you are a helpful assistant.\n`thinking_effort` guides on how much to think in your thinking channel '
            '(not including the response channel), supported values include `low` and `high`.\n'
            'Now the system is invoked with `thinking_effort=high`.')
    text='<|System|>\n'+system+'\n\nAnswer in JSON.<｜end▁of▁sentence｜><｜start▁of▁sentence｜>'
    text+='<|User|>question<｜end▁of▁sentence｜><｜start▁of▁sentence｜><|Bot|><think>private thought</think>{"answer":42}<｜end▁of▁sentence｜>'
    assert direct_messages(text,'high')==[
        dict(role='system',content='Answer in JSON.'),dict(role='user',content='question'),
        dict(role='assistant',content='{"answer":42}')]
    assert direct_messages(text+'<|Tool|><tool_response>result</tool_response>','high') is None
    assert direct_messages(text,'low') is None
