import pytest

from spark_rl.build_indic_if import grouped_split, origin_family
from spark_rl.harness import VerifyResult, completion_language_gate, shape_group_rewards


def result(ok, *, looped=False, finished=True):
    return VerifyResult(float(ok), ok, True, finished, looped)


def test_correctness_survives_combined_length_and_repetition_costs():
    rows = [result(True, looped=True), result(True), result(False)]
    shaped = shape_group_rewards(rows, [16383, 100, 100], 16384, length_weight=.1)
    assert min(shaped[:2]) > shaped[2]
    assert shape_group_rewards(rows, [16383, 100, 100], 16384,
                               length_weight=.1, outcome_only=True) == [1., 1., 0.]
    assert shape_group_rewards([result(False, finished=False)], [16384], 16384,
                               outcome_only=True) == [0.]
    with pytest.raises(ValueError):
        shape_group_rewards(rows, [1], 16384)


def test_roman_script_and_english_thought_do_not_require_native_answer_script():
    row = dict(lang='hi', script='roman')
    assert completion_language_gate(row, 'English reasoning.</think>Haan, bilkul theek hai.')
    assert not completion_language_gate(row, 'English reasoning.</think>हाँ, बिल्कुल ठीक है।')
    assert completion_language_gate(dict(lang='hi', script='native'),
                                    'English reasoning.</think>हाँ, बिल्कुल ठीक है।')


def test_official_language_constraint_overrides_prompt_language_metadata():
    row = dict(check='ifeval_g', lang='hi', script='native',
               gold=dict(instruction_id_list=['language:response_language'],
                         kwargs=[dict(language='de')]))
    assert completion_language_gate(row, 'Dies ist eine Antwort auf Deutsch.')
    # This gate alone does not establish correctness: the official checker
    # still owns the explicit requested-language constraint in verify_completion.


def test_indic_views_are_grouped_and_split_independently_of_input_order():
    rows = [dict(id=f'{split}/{i}', lang='hi', family=origin_family('ground', split, i))
            for i in range(20) for split in ('hi', 'hi_roman')]
    train, held = grouped_split(rows, heldout_frac=.2, min_heldout=2)
    assert len(train) == 32 and len(held) == 8
    assert not {r['family'] for r in train} & {r['family'] for r in held}
    t2, h2 = grouped_split(list(reversed(rows)), heldout_frac=.2, min_heldout=2)
    assert {r['id'] for r in train} == {r['id'] for r in t2}
    assert {r['id'] for r in held} == {r['id'] for r in h2}
