from types import SimpleNamespace

from spark_cpt.qad_text_ptq import contract, text_records
from spark_cpt.qad_train import source_identity


def test_text_calibration_is_bounded_disjoint_and_token_aligned(tmp_path):
    source = tmp_path/'calibration.txt'
    source.write_text('x' * 200 + '\n\n' + 'y' * 180 + '\n\n' + 'z' * 160)
    tokenizer = SimpleNamespace(encode=lambda text, add_special_tokens=False:
                                SimpleNamespace(ids=list(range(len(text)))))
    calibration, autotune = text_records(tokenizer, source, 1, 1, 128)
    assert len(calibration) == len(autotune) == 1
    assert calibration[0]['ids'].shape == (1, 128)
    assert autotune[0]['ids'].shape == (1, 128)
    assert calibration[0]['ids'][0, 0] == 0
    assert autotune[0]['ids'][0, 0] == 0
    assert calibration[0]['ids'] is not autotune[0]['ids']
    bound = contract(str(tmp_path), str(source), 1, 1, 128,
                     dict(seed=7), {'tokenizer.json': 'tokenizer'})
    assert bound['data_identity']['context'] == 128
    assert bound['runtime']['seed'] == 7
    assert 'spark_cpt/qad_text_ptq.py' in source_identity()
