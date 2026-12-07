"""Repaired untied-teacher loading, training, export and campaign guards."""
import copy
import json

import numpy as np
import pytest
import torch

from spark_cpt.qad_int2 import apply_int2, forward_kl_sum, materialized_state, optimizer
from spark_cpt.test_qad_int2 import example, tiny


def untied(model):
    model.lm_head = torch.nn.Linear(model.config.dim, model.config.vocab_size, bias=False)
    with torch.no_grad():
        model.lm_head.weight.copy_(model.tok_embeddings.weight + .01)
    return model


def test_spark_loads_tied_and_untied_heads_with_exact_projection(tmp_path):
    from safetensors.torch import save_file
    from terminus.spark import load_spark_x26, spark_x26_1_7b_config

    from spark_cpt.chat_vector import to_spark

    model = tiny()
    state = to_spark(model.state_dict(), model.config)
    state['lm_head.weight'] = model.tok_embeddings.weight.detach().clone() + .02
    save_file(state, str(tmp_path/'model.safetensors'))
    restored = load_spark_x26(tmp_path, dtype=torch.float32, **model.config.__dict__)
    assert restored.lm_head is not None
    assert torch.equal(restored.output_weight, state['lm_head.weight'])
    assert torch.equal(restored.tok_embeddings.weight, state['model.embedding.weight'])
    assert set(restored.state_dict()) == set(model.state_dict()) | {'lm_head.weight'}
    x, layout = example()
    got = restored(x, document_layout=layout)['logits']
    with torch.no_grad():
        expected = torch.nn.functional.linear(
            restored.embed_rot_out(restored.norm(restored.embed_rot_in(restored.tok_embeddings(x)))),
            restored.lm_head.weight)
    assert got.shape[-1] == restored.config.vocab_size
    hidden = restored.embed_rot_in(restored.tok_embeddings(x))
    for layer in restored.layers:
        hidden = layer(hidden, *restored.rotary(x.shape[1], device=hidden.device, dtype=hidden.dtype), document_layout=layout)
    hidden = restored.embed_rot_out(restored.norm(hidden))
    torch.testing.assert_close(got, torch.nn.functional.linear(hidden, restored.lm_head.weight), rtol=1e-5, atol=1e-5)


def test_untied_qad_forward_uses_head_and_preserves_exact_materialization():
    teacher = untied(tiny()).eval().requires_grad_(False)
    student = copy.deepcopy(teacher)
    apply_int2(student)
    student.train()
    hs = student.embed_rot_out(student.norm(student.embed_rot_in(student.tok_embeddings(example()[0])))).requires_grad_(True)
    student.lm_head.weight.requires_grad_(True)
    sw = student.lm_head.weight
    with torch.no_grad():
        assert torch.equal(student.lm_head.weight, teacher.lm_head.weight)
    loss = forward_kl_sum(hs, hs.detach(), sw, teacher.output_weight,
                          torch.ones_like(example()[0], dtype=torch.bool), chunk=2)
    loss.backward()
    assert student.lm_head.weight.grad is not None
    assert torch.isfinite(student.lm_head.weight.grad).all()
    assert all(p.grad is None for p in teacher.parameters())
    state = materialized_state(student)
    assert 'lm_head.weight' in state
    assert not any(name.endswith('.qad_range') for name in state)
    assert optimizer(student).param_groups[0]['lr'] > 0


def test_native_untied_inventory_and_gguf_export(tmp_path):
    from spark_cpt.qad_native import state_shapes, validate_state
    from spark_cpt.qad_export import encoded_tensors, tensor_specs, write_gguf
    from spark_cpt.qad_train import digest
    import gguf

    model = untied(tiny())
    apply_int2(model)
    state = model.state_dict()
    shapes = state_shapes(layers=2, dim=256, ffn=512, vocab=model.config.vocab_size,
                          q=256, kv=64, heads=4, untied_head=True)
    for name, tensor in state.items():
        shapes[name] = tuple(tensor.shape)
    validate_state(state, shapes)
    specs = tensor_specs(2, 512, untied_head=True)
    template = tmp_path/'template.gguf'
    writer = gguf.GGUFWriter(str(template), 'spark2_5')
    writer.add_name('untied'); writer.add_uint32('spark2_5.context_length', 32)
    writer.add_array('spark2_5.attention.sliding_window_pattern', [True, False])
    writer.add_token_list(['<s>', '</s>', 'नमस्ते'])
    writer.add_string('tokenizer.chat_template', '{{ messages }}')
    for name, _, _, array in encoded_tensors(state, specs):
        writer.add_tensor(name, array.astype(np.float32))
    writer.write_header_to_file(); writer.write_kv_data_to_file(); writer.write_tensors_to_file(); writer.close()
    destination = tmp_path/'model.gguf'
    inventory = write_gguf(template, state, specs, destination, gguf, digest({'test': True}))
    assert inventory['output.weight'] == 'F16'
    assert 'token_embd.weight' in inventory and 'output.weight' in inventory
    reader = gguf.GGUFReader(str(destination))
    assert any(t.name == 'output.weight' for t in reader.tensors)
    assert any(t.name == 'token_embd.weight' for t in reader.tensors)
    assert sum(kind == 'Q2_K' for kind in inventory.values()) == 10


def test_untied_resume_preserves_head_optimizer_cursor_and_rng(tmp_path):
    from spark_cpt.qad_train import digest, restore_boundary, save_boundary
    from types import SimpleNamespace

    torch.manual_seed(12)
    model = untied(tiny()); apply_int2(model); opt = optimizer(model)
    for parameter in model.parameters(): parameter.grad = torch.ones_like(parameter)*.01
    opt.step()
    run = SimpleNamespace(model=model, opt=opt, device=torch.device('cpu'), rank=0, world=1,
        out=tmp_path, state=dict(step=3, cursor=3, tokens=24))
    path = save_boundary(run, dict(check='exact'), dict(reserve_gib=0, buffer_gib=0, space_wait_seconds=0), lambda _: None)
    saved = copy.deepcopy(model.state_dict()); moments = copy.deepcopy(opt.state_dict())
    expected_random = torch.rand(5)
    with torch.no_grad():
        for p in model.parameters(): p.add_(100)
    restore_boundary(run, path, dict(check='exact'))
    for name, value in saved.items(): torch.testing.assert_close(model.state_dict()[name], value, rtol=0, atol=0)
    assert run.state['cursor'] == 3 and torch.equal(torch.rand(5), expected_random)
    for key, value in moments['state'].items():
        for field, tensor in value.items(): torch.testing.assert_close(opt.state_dict()['state'][key][field], tensor)
