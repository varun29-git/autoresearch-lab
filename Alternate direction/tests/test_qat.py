import pytest

from compact.qat import (activation_int8_ste, build_qat_loss, replace_linear_modules,
                         teacher_kl_loss, ternary_ste)


torch = pytest.importorskip("torch")


def test_ternary_ste_forward_and_backward_mechanics():
    weight = torch.tensor([[0.1, 0.2, -0.3, 0.4], [1.0, -1.0, 0.0, 0.5]], requires_grad=True)
    quantized = ternary_ste(weight, group_size=4)
    scale = weight.detach().abs().mean(dim=-1, keepdim=True)
    expected = (weight.detach() / scale).round().clamp(-1, 1) * scale
    torch.testing.assert_close(quantized, expected)
    quantized.sum().backward()
    assert weight.grad is not None
    assert torch.isfinite(weight.grad).all()


def test_clipped_ste_preserves_forward_and_clips_direct_gradient():
    weight = torch.tensor([[0.01, 0.1, 1.0, 2.0]], requires_grad=True)
    quantized = ternary_ste(weight, group_size=4, clip_gradient=True)
    scale = weight.detach().abs().mean()
    codes = (weight.detach() / scale).round().clamp(-1, 1)
    expected = codes * scale
    torch.testing.assert_close(quantized, expected)
    quantized.sum().backward()
    normalized = (weight.detach() / scale).abs()
    direct_mask = (normalized <= 1).float()
    scale_gradient = codes.sum() * weight.detach().sign() / weight.numel()
    torch.testing.assert_close(weight.grad, direct_mask + scale_gradient)


def test_activation_int8_ste_is_quantized_with_straight_through_gradient():
    activations = torch.tensor([[0.0, 0.2, -0.5, 1.0]], requires_grad=True)
    quantized = activation_int8_ste(activations)
    expected = (activations.detach() * 127).round().clamp(-127, 127) / 127
    torch.testing.assert_close(quantized, expected)
    quantized.sum().backward()
    torch.testing.assert_close(activations.grad, torch.ones_like(activations))


def test_teacher_loss_detaches_teacher_and_builds_combined_loss():
    student = torch.tensor([[1.0, 0.0, -1.0]], requires_grad=True)
    teacher = torch.tensor([[0.5, 0.2, -0.2]], requires_grad=True)
    loss = teacher_kl_loss(student, teacher, temperature=2.0)
    combined = build_qat_loss(loss, student, teacher, distillation_weight=0.5, temperature=2.0)
    assert torch.isfinite(combined)
    combined.backward()
    assert student.grad is not None
    assert teacher.grad is None


def test_module_replacement_has_explicit_exceptions():
    model = torch.nn.Sequential(
        torch.nn.Embedding(8, 4),
        torch.nn.Linear(4, 4),
        torch.nn.Linear(4, 2),
    )
    report = replace_linear_modules(model, group_size=4, exclude=("2",))
    assert report["replaced"] == ["1"]
    assert report["skipped"] == ["2"]
    assert isinstance(model[1].weight, torch.nn.Parameter)
    assert isinstance(model[2], torch.nn.Linear)
    assert isinstance(model[0], torch.nn.Embedding)
    inputs = torch.randn(3, 4)
    model[1].weight.retain_grad()
    model[1](inputs).sum().backward()
    assert model[1].weight.grad is not None
