import copy

import pytest
import torch

from spark_cpt.data import file_sha
from spark_cpt.qad_int2 import apply_int2, reconstruction
from spark_cpt.qad_ptq import (DEFAULTS, _atomic_torch, _resume_blocks, advance_records,
    initialize_records, load_state, quantize_stage, save_state)
from spark_cpt.qad_train import atomic_json, digest
from spark_cpt.test_qad_int2 import example, tiny


def models_and_records():
    torch.manual_seed(211)
    teacher = tiny().eval().requires_grad_(False)
    student = copy.deepcopy(teacher)
    apply_int2(student)
    student.eval()
    ids, layout = example()
    mask = torch.zeros_like(ids, dtype=torch.bool)
    mask[:, 2:] = True
    record = dict(ids=ids, mask=mask, layout=layout)
    records = initialize_records(student, teacher, [record], torch.device('cpu'))
    return student, teacher, records


def settings(**changes):
    return dict(DEFAULTS, channel_groups=2, block_size=64, head_chunk=3,
                act_order=True, **changes)


def test_real_spark_intermediate_g2ptq_stage_has_exact_native_weights():
    student, teacher, records = models_and_records()
    before = student.layers[0].attn.qkv_proj.weight.detach().clone()
    report = quantize_stage(student, teacher, 0, 'qkv', records, records,
                            settings(alphas=[0., .5]), torch.device('cpu'))
    assert report['stage'] == 'qkv' and len(report['candidates']) == 2
    assert report['selected_alpha'] in (0., .5)
    module = student.layers[0].attn.qkv_proj
    assert not torch.equal(before, module.weight)
    torch.testing.assert_close(reconstruction(module.weight, module.qad_range)[0], module.weight,
                               rtol=0, atol=0)
    assert all(candidate['objective'] > 0 for candidate in report['candidates'])


def test_real_spark_final_stage_uses_predictive_jsd_and_advances_teacher_and_student():
    student, teacher, records = models_and_records()
    report = quantize_stage(student, teacher, 1, 'down', records, records,
                            settings(alphas=[0.]), torch.device('cpu'))
    assert report['final_predictive_jsd'] and report['selected_objective'] >= 0
    advanced = advance_records(student, teacher, 1, records, torch.device('cpu'))
    assert advanced[0]['student'].shape == records[0]['student'].shape
    assert not torch.equal(advanced[0]['student'], advanced[0]['teacher'])
    module = student.layers[1].ffn.down_proj
    torch.testing.assert_close(reconstruction(module.weight, module.qad_range)[0], module.weight,
                               rtol=0, atol=0)


def test_ptq_state_roundtrip_checksum_and_block_resume(tmp_path):
    student, _, _ = models_and_records()
    contract = dict(schema='spark_int2_ptq_contract_v1', test=True)
    path = save_state(tmp_path/'state.pt', student, contract, dict(method='g2ptq', stages=[]))
    payload = load_state(path, file_sha(path))
    restored = tiny()
    apply_int2(restored)
    restored.load_state_dict(payload['model'], strict=True)
    for (name, value), (other_name, other) in zip(student.state_dict().items(), restored.state_dict().items()):
        assert name == other_name
        torch.testing.assert_close(value, other, rtol=0, atol=0)
    broken = dict(payload, contract_sha256='0' * 64)
    _atomic_torch(tmp_path/'broken.pt', broken)
    with pytest.raises(ValueError, match='contract'):
        load_state(tmp_path/'broken.pt')
    with pytest.raises(ValueError, match='checksum'):
        load_state(path, '0' * 64)

    (tmp_path/'blocks').mkdir()
    block = {name: value.detach().cpu() for name, value in student.layers[0].state_dict().items()}
    _atomic_torch(tmp_path/'blocks/block-000.pt', block)
    atomic_json(tmp_path/'progress.json', dict(contract_sha256=digest(contract), next_block=1, stages=[]))
    resumed = tiny()
    apply_int2(resumed)
    next_block, _ = _resume_blocks(resumed, tmp_path, contract)
    assert next_block == 1
    for name, value in student.layers[0].state_dict().items():
        torch.testing.assert_close(resumed.layers[0].state_dict()[name], value, rtol=0, atol=0)
    with pytest.raises(ValueError, match='differs'):
        _resume_blocks(resumed, tmp_path, dict(contract, changed=True))


def test_qad_handoff_strictly_binds_teacher_data_tokenizer_and_source(tmp_path):
    from spark_cpt.qad_train import initialize_ptq, source_identity
    student, _, _ = models_and_records()
    contract = dict(schema='spark_int2_ptq_contract_v1', method='g2ptq',
                    teacher={'model.safetensors': 'dense'}, data_identity={'data': 'id'},
                    tokenizer_sha256='tokenizer', sources=source_identity(), g2ptq={})
    path = save_state(tmp_path/'state.pt', student, contract, dict(method='g2ptq', stages=[]))
    spec = dict(path=str(path), sha256=file_sha(path))
    target = tiny()
    apply_int2(target)
    metadata = initialize_ptq(target, spec, contract['teacher'], contract['data_identity'], 'tokenizer')
    assert metadata['kind'] == 'precomputed_ptq' and metadata['method'] == 'g2ptq'
    for name, value in student.state_dict().items():
        torch.testing.assert_close(target.state_dict()[name], value, rtol=0, atol=0)
    with pytest.raises(ValueError, match='differs'):
        initialize_ptq(target, spec, {'model.safetensors': 'other'}, contract['data_identity'], 'tokenizer')
    with pytest.raises(ValueError, match='differs'):
        initialize_ptq(target, spec, contract['teacher'], {'data': 'other'}, 'tokenizer')
    with pytest.raises(ValueError, match='differs'):
        initialize_ptq(target, spec, contract['teacher'], contract['data_identity'], 'other')


def test_calibration_records_round_up_microbatch_then_truncate_deterministically():
    import numpy as np
    from spark_cpt.qad_ptq import calibration_records

    class Data:
        microbatch = 2
        def micro_steps(self):
            return 3
        def update(self, first, steps):
            assert (first, steps) == (0, 3)
            batches = []
            for batch in range(3):
                ids = np.arange(8).reshape(2, 4) + batch * 8
                batches.append(dict(inputs=ids, targets=np.ones_like(ids),
                                    positions=np.tile(np.arange(4), (2, 1)),
                                    segment_ids=np.zeros_like(ids)))
            return batches, {}, {}

    calibration, autotune = calibration_records(Data(), 3, 2)
    assert len(calibration) == 3 and len(autotune) == 2
    assert [int(row['ids'][0, 0]) for row in calibration + autotune] == [0, 4, 8, 12, 16]
