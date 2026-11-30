import pytest
import torch

from production.amd.epilogue import rounded_swiglu, same_rounded_swiglu
from production.amd.gemm_dispatch import choose_backend, install_table, reset_table
from production.amd.power_sweep import CAPS_WATTS, plan
from production.amd.sharded_muon import assign_whole_matrices, copy_owned_muon
from production.amd.tile_commit import commit_changed_tiles
from terminus.cuda_graph import copy_layout, layouts_match
from terminus.document_attention import DocumentLayout


def _layout(segments):
    positions, ids = [], []
    for spans in segments:
        row_pos, row_ids = [], []
        for segment, (start, end) in enumerate(spans):
            row_pos.extend(range(end - start))
            row_ids.extend([segment] * (end - start))
        positions.append(row_pos)
        ids.append(row_ids)
    width = max(len(row) for row in positions)
    for row_pos, row_ids in zip(positions, ids):
        row_pos.extend([0] * (width - len(row_pos)))
        row_ids.extend([-1] * (width - len(row_ids)))
    return DocumentLayout.from_cpu(positions, ids)


def test_document_replay_keeps_the_captured_maximum_and_copies_new_segments():
    captured = _layout([[(0, 4), (4, 8)], [(0, 4)]])
    incoming = _layout([[(0, 4), (4, 8)], [(0, 4)]])
    incoming.cu_seqlens[-1] = 11
    assert layouts_match(captured, incoming)
    copy_layout(captured, incoming)
    assert int(captured.cu_seqlens[-1]) == 11
    longer = _layout([[(0, 8)], [(0, 4)]])
    assert not layouts_match(captured, longer)
    assert layouts_match(None, None)
    assert not layouts_match(captured, None)


def test_gemm_table_keeps_the_default_until_a_matched_entry_exists():
    reset_table()
    try:
        assert choose_backend("rocm_fp8_te", "forward", (3840, 2304)) == "rocm_fp8_te"
        install_table({"qkv.forward": {"backend": "rocm_fp8", "numerics": "matched"}})
        assert choose_backend("rocm_fp8_te", "forward", (3840, 2304)) == "rocm_fp8"
        assert choose_backend("rocm_fp8_te", "dgrad", (3840, 2304)) == "rocm_fp8_te"
        assert choose_backend("rocm_fp8_te", "wgrad", (2304, 5760)) == "rocm_fp8_te"
        try:
            install_table({"qkv.forward": {"backend": "rocm_fp8", "numerics": "unchecked"}})
        except ValueError as exc:
            assert "matched" in str(exc)
        else:
            raise AssertionError("an unchecked GEMM entry was accepted")
    finally:
        reset_table()


def test_changed_fp8_tiles_are_copied_and_unchanged_tiles_stay():
    stored = torch.zeros(256, 256)
    scales = torch.zeros(2, 2)
    new_codes = stored.clone()
    new_codes[10, 10] = 4
    new_scales = scales.clone()
    new_scales[0, 0] = 2
    _, _, count = commit_changed_tiles(stored, scales, new_codes, new_scales)
    assert count == 1
    assert stored[10, 10] == 4
    assert stored[200, 200] == 0
    assert scales[0, 0] == 2
    assert scales[1, 1] == 0
    _, _, again = commit_changed_tiles(stored, scales, stored.clone(), scales.clone())
    assert again == 0


def test_swiglu_epilogue_must_match_the_bf16_rounding():
    packed = torch.randn(4, 8, dtype=torch.bfloat16)
    assert same_rounded_swiglu(rounded_swiglu(packed), packed)
    changed = rounded_swiglu(packed).clone()
    changed.view(-1)[0] += 1
    assert not same_rounded_swiglu(changed, packed)


def test_power_plan_does_not_change_weights():
    recorded = plan()
    assert recorded["caps_watts"] == list(CAPS_WATTS)
    assert recorded["changes_weights"] is False


def test_assignment_keeps_every_matrix_whole():
    owners = assign_whole_matrices([("gate_up", 26_542_080), ("down", 13_271_040), ("qkv", 8_847_360), ("o", 5_308_416)], 4)
    assert set(owners) == {"gate_up", "down", "qkv", "o"}
    assert len(set(owners.values())) == 4
    assert owners["gate_up"] != owners["down"]


def test_whole_matrix_muon_matches_the_per_matrix_step():
    pytest.importorskip("muon")
    from terminus.logical_muon import LogicalMuonWithAuxAdam

    torch.manual_seed(11)
    specs = {"big": torch.randn(64, 32), "small": torch.randn(32, 32), "adam": torch.randn(8)}
    names = ("big", "small")

    def fresh():
        params = {name: torch.nn.Parameter(value.clone()) for name, value in specs.items()}
        groups = []
        rows = []
        for name in names:
            groups.append({"params": [params[name]], "lr": 0.02, "weight_decay": 0.02,
                           "momentum": 0.95, "use_muon": True})
            rows.append(None)
        groups.append({"params": [params["adam"]], "lr": 0.001, "weight_decay": 0.0,
                       "betas": (0.9, 0.95), "eps": 1e-8, "use_muon": False})
        rows.append(None)
        optimizer = LogicalMuonWithAuxAdam(groups, rows, batched=False, adjust_lr_fn="spectral_unclamped")
        for group, name in zip(optimizer.param_groups, (*names, "adam")):
            group["name"] = name
        return params, optimizer

    owners = assign_whole_matrices([(name, specs[name].numel()) for name in names], 2)
    assert owners["big"] == 0 and owners["small"] == 1
    full_params, full = fresh()
    rank_params, rank_opts = [], []
    for rank in (0, 1):
        params, optimizer = fresh()
        owned = {id(params[name]) for name in names if owners[name] == rank}
        optimizer.set_active_muon(owned)
        rank_params.append(params)
        rank_opts.append(optimizer)
    for _ in range(2):
        grads = {name: torch.randn_like(value) for name, value in specs.items()}
        for params, optimizer in ((full_params, full), *((rank_params[rank], rank_opts[rank]) for rank in (0, 1))):
            for name, parameter in params.items():
                parameter.grad = grads[name].clone()
            optimizer.step()
    for rank in (0, 1):
        copy_owned_muon(rank_opts[0], rank_opts[rank], owners, rank)
    for name in (*names, "adam"):
        torch.testing.assert_close(rank_params[0][name], full_params[name], rtol=0, atol=0)
        state_name = "momentum_buffer" if name in names else "exp_avg"
        torch.testing.assert_close(rank_opts[0].state[rank_params[0][name]][state_name],
                                   full.state[full_params[name]][state_name], rtol=0, atol=0)
