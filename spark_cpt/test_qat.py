import copy
import sys

import numpy as np
import pytest
import torch

from spark_cpt.qat import (TernaryLinear, absmean_scales, apply_qat, export_shadow, export_ternary, fake_quant,
                           load_shadow, load_ternary, pack_codes, ternary_absmean, ternary_codes, ternary_names,
                           unpack_codes, STUDENT)


def tiny(**overrides):
    from terminus.spark import SparkBitNetLlama, spark_x26_1_7b_config
    from terminus.spark_test import _tiny_overrides
    return SparkBitNetLlama(spark_x26_1_7b_config(**(_tiny_overrides() | dict(
        fused_pointwise=False, fused_qkv=False) | overrides))).float().train()


def batch(seed=5):
    from terminus.document_attention import DocumentLayout
    generator = torch.Generator().manual_seed(seed)
    inputs = torch.randint(3, 97, (2, 12), generator=generator)
    inputs[:, 0] = 0; inputs[0, 7] = 0
    positions = np.zeros((2, 12), dtype=np.int64); segments = np.full((2, 12), -1, dtype=np.int64)
    positions[0, :7], positions[0, 7:] = np.arange(7), np.arange(5); segments[0, :7], segments[0, 7:] = 0, 1
    positions[1, :10] = np.arange(10); segments[1, :10] = 0
    targets = torch.where(torch.from_numpy(segments) >= 0, torch.randint(3, 97, (2, 12), generator=generator), -100)
    return inputs, targets, DocumentLayout.from_cpu(positions, segments)


def blocks(shape, group):
    for r in range(0, shape[0], group[0]):
        for c in range(0, shape[1], group[1]):
            yield r // group[0], c // group[1], (slice(r, r + group[0]), slice(c, c + group[1]))


def test_quantized_values_are_exactly_minus_s_zero_plus_s_per_group():
    torch.manual_seed(0)
    weight = torch.randn(200, 300) * 0.02
    quantized, scales = ternary_absmean(weight)
    assert scales.shape == (2, 3) and quantized.dtype == torch.float32
    for i, j, block in blocks(weight.shape, (128, 128)):
        s = scales[i, j]
        values = quantized[block]
        assert ((values == s) | (values == 0) | (values == -s)).all()
        assert (values == s).any() and (values == -s).any() and (values == 0).any()
    codes, same = ternary_codes(weight)
    assert torch.equal(same, scales) and set(codes.unique().tolist()) <= {-1, 0, 1}
    assert torch.equal(quantized, scales.repeat_interleave(128, 0).repeat_interleave(128, 1)[:200, :300] * codes.float())


@pytest.mark.parametrize("shape,group", [((200, 300), (128, 128)), ((128, 256), (128, 128)), ((1, 1), (128, 128)),
                                         ((37, 50), (16, 32)), ((129, 127), (128, 128))])
def test_scale_is_the_group_absmean_on_ragged_edges(shape, group):
    torch.manual_seed(1)
    weight = torch.randn(*shape)
    scales = absmean_scales(weight, group)
    assert scales.shape == (-(-shape[0] // group[0]), -(-shape[1] // group[1]))
    for i, j, block in blocks(shape, group):
        torch.testing.assert_close(scales[i, j].double(), weight[block].double().abs().mean(), rtol=1e-6, atol=0)


def test_all_zero_group_gets_the_floor_scale_and_zero_codes():
    weight = torch.randn(4, 8)
    weight[:, :4] = 0
    codes, scales = ternary_codes(weight, (4, 4))
    assert scales[0, 0] == 1e-6 and not codes[:, :4].any()


def test_square_groups_match_the_reviewed_bitlinear_reference_exactly():
    from terminus.model import BitLinear
    from terminus.quantization import weight_scales
    torch.manual_seed(2)
    for rows, cols, size in ((256, 384, 128), (200, 300, 128), (48, 40, 16)):
        reference = BitLinear(cols, rows, alpha_group_size=size, weight_scale_layout="blockwise")
        reference.weight.data.mul_(0.05)
        codes, scales = ternary_codes(reference.weight, (size, size))
        assert torch.equal(scales, weight_scales(reference.weight, size, layout="blockwise"))
        assert torch.equal(codes, reference.ternary_weight())
        target = reference.alpha_scale() * reference.ternary_weight().float()
        assert torch.equal(ternary_absmean(reference.weight, (size, size))[0], target)


def test_ste_passes_the_gradient_through_unchanged():
    torch.manual_seed(3)
    weight = torch.randn(40, 70, requires_grad=True)
    upstream = torch.randn(40, 70)
    (fake_quant(weight, (16, 32)) * upstream).sum().backward()
    assert torch.equal(weight.grad, upstream)

    weight.grad = None
    values = torch.randn(5, 70)
    torch.nn.functional.linear(values, fake_quant(weight, (16, 32))).square().sum().backward()
    frozen = ternary_absmean(weight.detach(), (16, 32))[0].requires_grad_(True)
    torch.nn.functional.linear(values, frozen).square().sum().backward()
    assert torch.equal(weight.grad, frozen.grad)


def test_wrapped_tiny_model_forward_equals_a_manual_fake_quant_reference():
    torch.manual_seed(4)
    group = (16, 48)
    model = tiny()
    reference = copy.deepcopy(model)
    summary = apply_qat(model, group)
    names = ternary_names(model)
    assert summary["ternary_modules"] == len(names) == 4 * len(model.layers)
    assert {name.rsplit(".", 2)[-2] for name in names} == {"qkv_proj", "o_proj", "gate_up_proj", "down_proj"}
    assert not any(isinstance(m, TernaryLinear) for n, m in model.named_modules() if n.endswith("g_proj"))
    with torch.no_grad():
        for name in names:
            parameter = reference.get_parameter(name)
            parameter.copy_(ternary_absmean(parameter, group)[0])
    inputs, targets, layout = batch()
    got = model(inputs, targets, return_logits=True, document_layout=layout)
    want = reference(inputs, targets, return_logits=True, document_layout=layout)
    assert torch.equal(got["logits"], want["logits"]) and torch.equal(got["loss_sum"], want["loss_sum"])


def test_wrapped_tiny_model_matches_the_reviewed_bitlinear_ternary_path():
    torch.manual_seed(5)
    model = tiny()
    reference = copy.deepcopy(model)
    apply_qat(model, (16, 16))
    for _, module in reference.bitlinear_named_modules():
        module.weight_mode, module.weight_scale_layout, module.alpha_group_size = "ternary", "blockwise", 16
    inputs, targets, layout = batch()
    got = model(inputs, targets, return_logits=True, document_layout=layout)["logits"]
    torch.testing.assert_close(got, reference(inputs, targets, return_logits=True, document_layout=layout)["logits"],
                               rtol=1e-5, atol=1e-5)


def test_keep_layers_stay_dense():
    model = tiny()
    summary = apply_qat(model, (16, 16), keep_layers=(0,))
    assert summary["ternary_modules"] == 4 * (len(model.layers) - 1)
    assert not any(name.startswith("layers.0.") for name in ternary_names(model))
    with pytest.raises(ValueError, match="keep_layers"):
        apply_qat(tiny(), (16, 16), keep_layers=(9,))


def test_policy_on_the_full_spark_architecture():
    from terminus.spark import SparkBitNetLlama, spark_x26_1_7b_config
    with torch.device("meta"):
        model = SparkBitNetLlama(spark_x26_1_7b_config(vocab_size=65536, **STUDENT))
    summary = apply_qat(model)
    per_layer = 3072 * 2048 + 2048 * 2048 + 13312 * 2048 + 2048 * 6656
    assert summary["ternary_modules"] == 112 and summary["ternary_parameters"] == 28 * per_layer == 1_438_646_272
    ternary = set(ternary_names(model))
    high = {name for name, _ in model.named_parameters()} - ternary
    assert {name for name in high if "g_proj" not in name and "norm" not in name} == {"tok_embeddings.weight"}
    assert summary["high_precision_parameters"] == 65536 * 2048 + 28 * (8 * 2048 + 2 * 2048) + 2048
    with torch.device("meta"):
        with pytest.raises(ValueError, match="straddle"):
            apply_qat(SparkBitNetLlama(spark_x26_1_7b_config(vocab_size=65536, **STUDENT)), (96, 128))


def test_fp8_and_non_fp32_students_are_refused():
    with pytest.raises(ValueError, match="BF16 GEMMs"):
        apply_qat(tiny(quantize_activations=True), (16, 16))
    with pytest.raises(ValueError, match="FP32"):
        apply_qat(tiny().to(torch.bfloat16), (16, 16))


@pytest.mark.parametrize("width", [1, 2, 3, 4, 5, 7, 130])
def test_pack_round_trip_on_ragged_widths(width):
    codes = torch.randint(-1, 2, (3, width), dtype=torch.int8)
    packed = pack_codes(codes)
    assert packed.dtype == torch.uint8 and packed.shape == (3, -(-width // 4))
    assert torch.equal(unpack_codes(packed, width), codes)
    with pytest.raises(ValueError, match="unused"):
        unpack_codes(packed | 3, width)


def test_export_import_round_trip_is_exact(tmp_path):
    torch.manual_seed(6)
    group = (16, 48)
    model = tiny()
    apply_qat(model, group)
    state = model.state_dict()
    export_ternary(state, ternary_names(model), tmp_path / "ternary.safetensors", group)
    export_shadow(state, tmp_path / "shadow.safetensors")
    loaded, codes, scales = load_ternary(tmp_path / "ternary.safetensors")
    assert set(loaded) == set(state) and set(codes) == set(ternary_names(model))
    for name in ternary_names(model):
        want_codes, want_scales = ternary_codes(state[name], group)
        assert torch.equal(codes[name], want_codes) and torch.equal(scales[name], want_scales)
        assert torch.equal(loaded[name], ternary_absmean(state[name], group)[0])
    for name in set(state) - set(codes):
        assert torch.equal(loaded[name], state[name])
    shadow = load_shadow(tmp_path / "shadow.safetensors")
    assert set(shadow) == set(state) and all(torch.equal(shadow[n], state[n]) for n in state)

    dense = tiny()
    dense.load_state_dict(loaded, strict=True)
    inputs, targets, layout = batch()
    assert torch.equal(dense(inputs, targets, return_logits=True, document_layout=layout)["logits"],
                       model(inputs, targets, return_logits=True, document_layout=layout)["logits"])


def test_dense_weights_stay_untouched_through_qat_kd_step_and_export(tmp_path):
    from spark_cpt.train import distill_sums, final_hidden
    torch.manual_seed(7)
    source = {name: tensor.clone() for name, tensor in tiny().state_dict().items()}
    pristine = {name: tensor.clone() for name, tensor in source.items()}
    student, teacher = tiny(), tiny()
    student.load_state_dict(source); teacher.load_state_dict(source)
    teacher.eval().requires_grad_(False)
    apply_qat(student, (16, 16))
    before = {name: tensor.clone() for name, tensor in student.state_dict().items()}

    student_box, teacher_box = final_hidden(student), final_hidden(teacher)
    inputs, targets, layout = batch()
    result = student(inputs, targets, return_logits=False, document_layout=layout)
    with torch.no_grad():
        teacher(inputs, None, return_logits=False, document_layout=layout)
    teach = targets != -100
    kl, ce = distill_sums(student_box[0], teacher_box[0], student.tok_embeddings.weight,
                          teacher.tok_embeddings.weight, targets, teach, chunk=5)
    assert float(kl.detach()) > 0
    (result["loss_sum"] + 0.5 * (kl - ce)).backward()
    export_ternary(student.state_dict(), ternary_names(student), tmp_path / "t.safetensors", (16, 16))
    assert all(torch.equal(before[n], t) for n, t in student.state_dict().items())
    for name in ternary_names(student):
        grad = student.get_parameter(name).grad
        assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0

    torch.optim.AdamW(student.parameters(), lr=1e-2, weight_decay=0.0).step()
    assert any(not torch.equal(before[n], student.state_dict()[n]) for n in ternary_names(student))
    assert all(torch.equal(pristine[n], source[n]) for n in source)
    assert all(torch.equal(pristine[n], teacher.state_dict()[n]) for n in source)


def test_train_flags_leave_the_default_path_alone(monkeypatch):
    from spark_cpt.train import arguments
    base = ["train.py", "--receipts", "r", "--data-root", "d", "--init", "i", "--output", "o", "--tokenizer", "t",
            "--tokenizer-sha256", "x", "--peak-lr", "1e-4"]
    monkeypatch.setattr(sys, "argv", base)
    a = arguments()
    assert not a.qat and not a.teacher_all_tokens and a.precision == "fp8" and a.weight_decay == 0.02
    monkeypatch.setattr(sys, "argv", base + ["--qat"])
    with pytest.raises(ValueError, match="--precision bf16 --weight-decay 0"):
        arguments()
    monkeypatch.setattr(sys, "argv", base + ["--qat", "--precision", "bf16", "--weight-decay", "0",
                                             "--teacher", "dense", "--teacher-all-tokens"])
    a = arguments()
    assert a.qat and a.teacher_all_tokens
    monkeypatch.setattr(sys, "argv", base + ["--teacher", "dense", "--teacher-sources", "a", "--teacher-all-tokens"])
    with pytest.raises(ValueError, match="exclude"):
        arguments()
    monkeypatch.setattr(sys, "argv", base + ["--teacher", "dense"])
    with pytest.raises(ValueError, match="--teacher needs"):
        arguments()
