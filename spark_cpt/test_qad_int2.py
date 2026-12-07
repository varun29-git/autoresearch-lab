"""Independent packing, gradient, exact resume and DDP normalization checks."""
import copy
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from spark_cpt._vendor.paretoq.utils_quant import StretchedElasticQuant
from spark_cpt.qad_int2 import (GROUP, HiddenForward, Int2Linear, apply_int2,
    forward_kl_sum, materialized_state, optimizer, pack_q2k, reconstruction,
    sync_sampler, unpack_q2k, upstream_identity, sampler_class)
from spark_cpt.qad_train import digest, restore_boundary, save_boundary


def tiny():
    from terminus.spark import SparkBitNetLlama, spark_x26_1_7b_config
    from terminus.spark_test import _tiny_overrides
    settings = dict(_tiny_overrides(), dim=256, ffn_dim=512, n_layers=2, global_attention_every=2,
                    fused_pointwise=False, fused_qkv=False)
    return SparkBitNetLlama(spark_x26_1_7b_config(**settings)).float()


def example():
    from terminus.document_attention import DocumentLayout
    x = torch.tensor([[0, 3, 4, 5, 6, 7], [0, 8, 9, 0, 10, 11]])
    positions = np.array([[0, 1, 2, 3, 4, 5], [0, 1, 2, 0, 1, 2]])
    segments = np.array([[0]*6, [0, 0, 0, 1, 1, 1]])
    return x, DocumentLayout.from_cpu(positions, segments)


def test_upstream_is_unmodified_and_four_codes_are_real():
    assert upstream_identity()['revision'] == '4cdfa0f1ae6936565d4043639530baaac7dc316a'
    w = torch.tensor([-1., -.3, .3, 1.]).repeat(128).reshape(2, GROUP)
    y, codes, _, _ = reconstruction(w, torch.ones(2, 1))
    assert set(codes.flatten().tolist()) == {0, 1, 2, 3}
    assert set(y.flatten().tolist()) == {-.75, -.25, .25, .75}


def test_adapter_preserves_the_upstream_weight_and_scale_gradients():
    torch.manual_seed(4)
    w = torch.randn(3, 512, requires_grad=True)
    a = torch.full((6, 1), 1.7, requires_grad=True)
    upstream_gradient = torch.randn_like(w)
    (reconstruction(w, a)[0]*upstream_gradient).sum().backward()
    wg, ag = w.grad.clone(), a.grad.clone(); w.grad = a.grad = None
    direct = StretchedElasticQuant.apply(w.reshape(-1, GROUP), a, 2, False).reshape_as(w)
    (direct*upstream_gradient).sum().backward()
    torch.testing.assert_close(wg, w.grad, rtol=0, atol=0)
    torch.testing.assert_close(ag, a.grad, rtol=0, atol=0)
    assert torch.isfinite(ag).all() and ag.abs().sum() > 0


def test_initial_clipping_never_increases_native_weight_reconstruction_error():
    from spark_cpt.qad_int2 import initial_ranges
    torch.manual_seed(8)
    weight = torch.randn(64, GROUP)*.02
    baseline = weight.abs().amax(-1, keepdim=True)
    chosen = initial_ranges(weight)
    before = (reconstruction(weight, baseline)[0]-weight).square().mean(-1)
    after = (reconstruction(weight, chosen)[0]-weight).square().mean(-1)
    assert (after <= before).all() and (after < before).any()


@pytest.mark.parametrize('magnitude', [0., 1e-7, .02, 1., 1000.])
def test_standard_gguf_decoder_matches_every_exported_value(magnitude):
    import gguf
    torch.manual_seed(5)
    w = torch.randn(3, 512)*magnitude
    a = w.reshape(-1, GROUP).abs().amax(-1, keepdim=True).clamp_min(1e-5)
    packed = pack_q2k(w, a)
    native = gguf.quants.dequantize(packed, gguf.GGMLQuantizationType.Q2_K)
    expected = reconstruction(w, a)[0].numpy()
    np.testing.assert_array_equal(native, expected)
    np.testing.assert_array_equal(unpack_q2k(packed, w.shape), expected)
    assert packed.nbytes == w.numel()//256*84


def test_teacher_jsd_matches_full_logits_gradients_and_has_no_teacher_gradients():
    from spark_cpt._vendor.trl_gkd import generalized_jsd_loss
    from spark_cpt.qad_int2 import DIVERGENCE_BETA
    torch.manual_seed(7)
    h = torch.randn(2, 5, 12, requires_grad=True)
    ht = torch.randn(2, 5, 12, requires_grad=True)
    w = torch.randn(37, 12, requires_grad=True)
    wt = torch.randn(37, 12, requires_grad=True)
    mask = torch.tensor([[0, 0, 1, 1, 1], [0, 1, 1, 0, 0]], dtype=torch.bool)
    got = forward_kl_sum(h, ht, w, wt, mask, chunk=2)
    got.backward(); gradients = h.grad.clone(), w.grad.clone()
    assert ht.grad is None and wt.grad is None
    h.grad = w.grad = None
    expected = generalized_jsd_loss((h[mask]@w.T).float(), (ht.detach()[mask]@wt.detach().T).float(),
        beta=DIVERGENCE_BETA, reduction='sum')
    expected.backward()
    assert DIVERGENCE_BETA == 0.5
    torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-4)
    torch.testing.assert_close(gradients[0], h.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(gradients[1], w.grad, rtol=1e-5, atol=1e-5)


def test_progressive_reconstruction_never_worsens_native_error_and_uses_outer_levels():
    from spark_cpt.qad_int2 import code_counts, progressive_reconstruct
    torch.manual_seed(9)
    model = tiny()
    apply_int2(model)
    before = []
    for module in model.modules():
        if isinstance(module, Int2Linear):
            original = module.weight.detach().clone()
            before.append((original, (reconstruction(module.weight, module.qad_range)[0]-original).square().mean()))
    report = progressive_reconstruct(model, steps_4bit=2, steps_2bit=2, lr=1e-3)
    assert report['outer_levels_populated'] and report['projections'] == len(before)
    after = [module for module in model.modules() if isinstance(module, Int2Linear)]
    for module, (original, baseline) in zip(after, before):
        err = (reconstruction(module.weight, module.qad_range)[0]-original).square().mean()
        counts = code_counts(module.weight, module.qad_range)
        assert err <= baseline + 1e-8
        assert int(counts[0]) > 0 and int(counts[3]) > 0


def test_full_spark_quantization_and_rollout_snapshot_do_not_copy_shadow_weights():
    torch.manual_seed(11)
    teacher = tiny().eval(); student = copy.deepcopy(teacher)
    recipe = apply_int2(student)
    assert len(recipe['projections']) == 8
    assert not isinstance(student.layers[0].attn.g_proj, Int2Linear)
    snapshot = copy.deepcopy(teacher)
    sync_sampler(SimpleNamespace(model=snapshot), student)
    x, layout = example()
    with torch.no_grad():
        got = student(x, document_layout=layout)['logits']
        expected = snapshot(x, document_layout=layout)['logits']
    torch.testing.assert_close(got, expected, rtol=0, atol=0)
    assert not torch.equal(snapshot.layers[0].attn.qkv_proj.weight,
                           student.layers[0].attn.qkv_proj.weight)
    state = materialized_state(student)
    assert not any(name.endswith('.qad_range') for name in state)


def test_existing_sampler_composition_generates_from_quantized_weights():
    from spark_cpt.rollout import Sampler, rollout_attention
    model = tiny(); replica = copy.deepcopy(model); apply_int2(model)
    sampler = sampler_class(Sampler)(replica, fast=False, graphs=False, kernels=False)
    sampler.load_from(model)
    with rollout_attention():
        rows = sampler.generate([[0, 3, 4], [0, 5]], [3, 3], seed=21)
    assert len(rows) == 2
    assert all(0 < len(r['ids']) <= 3 and np.isfinite(r['logp']).all() for r in rows)
    torch.testing.assert_close(replica.layers[0].attn.qkv_proj.weight,
        reconstruction(model.layers[0].attn.qkv_proj.weight, model.layers[0].attn.qkv_proj.qad_range)[0])


def test_native_inventory_rejects_missing_parameters_and_partial_strength():
    from spark_cpt.qad_native import state_shapes, validate_state
    model = tiny()
    shapes = state_shapes(layers=2, dim=256, ffn=512, vocab=model.config.vocab_size,
                          q=256, kv=64, heads=4)
    # Derive the fixture's attention dimensions without relaxing selected production geometry.
    for name, value in model.state_dict().items(): shapes[name] = tuple(value.shape)
    state = dict(model.state_dict()); validate_state(state, shapes)
    del state['norm.weight']
    with pytest.raises(ValueError, match='inventory'): validate_state(state, shapes)
    state = dict(model.state_dict())
    name = next(k for k in state if k.endswith('quantization_strength'))
    state[name] = torch.tensor(.5)
    with pytest.raises(ValueError, match='partial'): validate_state(state, shapes)


def test_actual_spark_hidden_forward_trains_quantizer_ranges_and_protects_teacher():
    teacher = tiny().eval().requires_grad_(False); student = copy.deepcopy(teacher).requires_grad_(True)
    apply_int2(student); opt = optimizer(student)
    hs, ht = HiddenForward(student), HiddenForward(teacher)
    x, layout = example(); mask = torch.zeros_like(x, dtype=torch.bool); mask[:, 2:] = True
    before = student.layers[0].attn.qkv_proj.qad_range.detach().clone()
    with torch.no_grad(): th = ht(x, layout)
    loss = forward_kl_sum(hs(x, layout), th, student.tok_embeddings.weight,
        teacher.tok_embeddings.weight, mask, chunk=3)/mask.sum()
    loss.backward(); opt.step()
    assert not torch.equal(before, student.layers[0].attn.qkv_proj.qad_range)
    assert all(p.grad is None for p in teacher.parameters())


def test_exact_resume_keeps_ranges_optimizer_cursor_and_rng(tmp_path):
    torch.manual_seed(12); model = tiny(); apply_int2(model); opt = optimizer(model)
    for parameter in model.parameters(): parameter.grad = torch.ones_like(parameter)*.01
    opt.step()
    run = SimpleNamespace(model=model, opt=opt, device=torch.device('cpu'), rank=0, world=1,
        out=tmp_path, state=dict(step=3, cursor=3, tokens=24))
    config = dict(reserve_gib=0, buffer_gib=0, space_wait_seconds=0)
    contract = dict(check='exact', format='int2')
    path = save_boundary(run, contract, config, lambda _: None)
    saved = copy.deepcopy(model.state_dict()); moments = copy.deepcopy(opt.state_dict())
    expected_random = torch.rand(5)
    with torch.no_grad():
        for p in model.parameters(): p.add_(100)
    opt.state.clear(); run.state['cursor'] = 100
    restore_boundary(run, path, contract)
    for name, value in saved.items(): torch.testing.assert_close(model.state_dict()[name], value, rtol=0, atol=0)
    assert run.state['cursor'] == 3
    assert torch.equal(torch.rand(5), expected_random)
    for key, value in moments['state'].items():
        for field, tensor in value.items(): torch.testing.assert_close(opt.state_dict()['state'][key][field], tensor)
    with pytest.raises(ValueError, match='contract'):
        restore_boundary(run, path, dict(contract, changed=True))


def test_low_space_preserves_existing_checkpoints(tmp_path, monkeypatch):
    from types import SimpleNamespace
    model = tiny(); apply_int2(model)
    run = SimpleNamespace(model=model, opt=optimizer(model), device=torch.device('cpu'), rank=0, world=1,
        out=tmp_path, state=dict(step=1))
    config = dict(reserve_gib=0, buffer_gib=0, space_wait_seconds=0)
    first = save_boundary(run, {}, config, lambda _: None); before = first.read_bytes()
    run.state['step'] = 2
    monkeypatch.setattr('spark_cpt.opd_checkpoint.shutil.disk_usage', lambda _: SimpleNamespace(free=0))
    with pytest.raises(RuntimeError, match='coordinated QAD checkpoint stop'):
        save_boundary(run, {}, config, lambda _: None)
    assert first.read_bytes() == before
    assert not (tmp_path/'ckpt-00000002.pt').exists()


def test_gguf_roundtrip_uses_native_tensor_names_and_exact_codes(tmp_path):
    import gguf
    from spark_cpt.qad_export import encoded_tensors, tensor_specs, write_gguf
    model = tiny(); apply_int2(model); state = model.state_dict(); specs = tensor_specs(2, 512)
    template = tmp_path/'template.gguf'
    writer = gguf.GGUFWriter(str(template), 'spark2_5')
    writer.add_name('tiny'); writer.add_uint32('spark2_5.context_length', 32)
    writer.add_array('spark2_5.attention.sliding_window_pattern', [True, False])
    writer.add_token_list(['<s>', '</s>', 'नमस्ते'])
    writer.add_string('tokenizer.chat_template', '{{ messages }}')
    for name, _, _, array in encoded_tensors(state, specs):
        writer.add_tensor(name, array.astype(np.float32))
    writer.write_header_to_file(); writer.write_kv_data_to_file(); writer.write_tensors_to_file(); writer.close()
    destination = tmp_path/'model.gguf'
    inventory = write_gguf(template, state, specs, destination, gguf, digest({'test': True}))
    assert sum(kind == 'Q2_K' for kind in inventory.values()) == 10
    reader = gguf.GGUFReader(str(destination))
    assert reader.fields['spark.qad.contract_sha256'].contents() == digest({'test': True})
    assert reader.fields['spark2_5.attention.sliding_window_pattern'].contents() == [True, False]
    assert reader.fields['tokenizer.ggml.tokens'].contents() == ['<s>', '</s>', 'नमस्ते']


def distributed_check():
    """Real two-rank check against the unsplit global-token-normalized gradient."""
    import torch.distributed as dist
    rank = int(os.environ['RANK']); dist.init_process_group('gloo')
    torch.manual_seed(30); base = tiny(); teacher = copy.deepcopy(base).eval().requires_grad_(False)
    apply_int2(base); reference = copy.deepcopy(base)
    wrapper = HiddenForward(base); network = torch.nn.parallel.DistributedDataParallel(wrapper)
    th = HiddenForward(teacher); x, layout = example()
    mask = torch.zeros_like(x, dtype=torch.bool)
    mask[0, -1:] = True; mask[1, -4:] = True
    local_mask = mask.clone(); local_mask[1-rank] = False
    with torch.no_grad(): target = th(x, layout)
    hs = network(x, layout)
    (forward_kl_sum(hs, target, base.tok_embeddings.weight, teacher.tok_embeddings.weight,
                    local_mask, chunk=2)*2/5).backward()
    rh = HiddenForward(reference)
    (forward_kl_sum(rh(x, layout), target, reference.tok_embeddings.weight,
                    teacher.tok_embeddings.weight, mask, chunk=3)/5).backward()
    for (name, p), (_, q) in zip(base.named_parameters(), reference.named_parameters()):
        torch.testing.assert_close(p.grad, q.grad, atol=2e-5, rtol=2e-4, msg=name)
    if rank == 0: print(json.dumps(dict(passed=True, world=2, backend='gloo',
        uneven_token_masks=True, range_and_weight_gradient_equivalence=True)), flush=True)
    dist.destroy_process_group()


if __name__ == '__main__': distributed_check()
