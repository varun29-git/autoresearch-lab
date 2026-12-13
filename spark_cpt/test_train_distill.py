import json

import numpy as np
import torch

from spark_cpt.data import SparkPackedData
from spark_cpt.test_sft_pack import packed, rendered_rows  # noqa: F401  (fixture)
from spark_cpt.train import distill_sums


def test_teacher_mask_covers_exactly_the_scored_tokens_of_teacher_sources(packed):
    rows, out, tokenizer_sha = packed
    by_id = {r["id"]: r for r in rows}
    for cap in (64, 128, 256):
        data = SparkPackedData(out / f"stage-{cap}" / "receipts", out / f"stage-{cap}" / "shards", seed="t",
                               block_sequences=8, microbatch=1, tokenizer_sha256=tokenizer_sha,
                               teacher_sources=["cmath"])
        plain = SparkPackedData(out / f"stage-{cap}" / "receipts", out / f"stage-{cap}" / "shards", seed="t",
                                block_sequences=8, microbatch=1, tokenizer_sha256=tokenizer_sha)
        for index in range(data.total_sequences):
            shard, number = data.mixture.locate(index)
            _, metadata, offsets = data._load(shard)
            descriptor = json.loads(metadata[int(offsets[number]):int(offsets[number + 1])].tobytes())
            row = data.row(index)
            assert not plain.row(index)["teach"].any()
            for segment in descriptor["segments"]:
                start, end = segment["start"], segment["end"]
                scored = row["targets"][start:end] != -100
                if by_id[segment["document"]["id"]]["source"] == "cmath":
                    assert row["teach"][start:end].tolist() == scored.tolist()
                else:
                    assert not row["teach"][start:end].any()
            assert not row["teach"][descriptor["used_slots"]:].any()
        counts = data.update(0, 2)[1]
        assert counts["teach"] <= counts["targets"]


def test_distill_sums_match_full_logits_in_value_and_gradient():
    torch.manual_seed(0)
    batch, length, dim, vocab = 2, 9, 16, 50
    student_hidden = torch.randn(batch, length, dim, requires_grad=True)
    teacher_hidden = torch.randn(batch, length, dim)
    student_weight = torch.randn(vocab, dim, requires_grad=True)
    teacher_weight = torch.randn(vocab, dim)
    targets = torch.randint(0, vocab, (batch, length))
    teach = torch.rand(batch, length) < 0.6

    kl, ce = distill_sums(student_hidden, teacher_hidden, student_weight, teacher_weight, targets, teach, chunk=3)
    (kl + 0.3 * ce).backward()
    got = student_hidden.grad.clone(), student_weight.grad.clone()

    student_hidden.grad = student_weight.grad = None
    log_student = (student_hidden[teach] @ student_weight.T).log_softmax(-1)
    log_teacher = (teacher_hidden[teach] @ teacher_weight.T).log_softmax(-1)
    expected_kl = torch.nn.functional.kl_div(log_student, log_teacher, log_target=True, reduction="sum")
    expected_ce = torch.nn.functional.cross_entropy(log_student, targets[teach], reduction="sum")
    (expected_kl + 0.3 * expected_ce).backward()
    torch.testing.assert_close(kl, expected_kl.detach(), rtol=1e-5, atol=1e-4)
    torch.testing.assert_close(ce, expected_ce.detach(), rtol=1e-5, atol=1e-4)
    torch.testing.assert_close(got[0], student_hidden.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(got[1], student_weight.grad, rtol=1e-5, atol=1e-5)


def test_hooked_hidden_reproduces_the_model_logits_and_loss_on_a_packed_batch():
    from terminus.document_attention import DocumentLayout
    from terminus.spark import SparkBitNetLlama, spark_x26_1_7b_config
    from terminus.spark_test import _tiny_overrides
    from spark_cpt.train import final_hidden

    torch.manual_seed(2)
    model = SparkBitNetLlama(spark_x26_1_7b_config(**(_tiny_overrides() | dict(
        fused_pointwise=False, fused_qkv=False, gradient_checkpointing=True)))).float().train()
    box = final_hidden(model)
    inputs = torch.randint(3, 97, (2, 12))
    inputs[:, 0] = 0; inputs[0, 7] = 0
    positions = np.zeros((2, 12), dtype=np.int64); segments = np.full((2, 12), -1, dtype=np.int64)
    positions[0, :7], positions[0, 7:] = np.arange(7), np.arange(5); segments[0, :7], segments[0, 7:] = 0, 1
    positions[1, :10] = np.arange(10); segments[1, :10] = 0
    layout = DocumentLayout.from_cpu(positions, segments)
    targets = torch.where(torch.from_numpy(segments) >= 0, torch.randint(3, 97, (2, 12)), -100)
    result = model(inputs, targets, return_logits=True, document_layout=layout)
    hooked = box[0] @ model.tok_embeddings.weight.T
    torch.testing.assert_close(hooked, result["logits"])
    teach = targets != -100
    kl, ce = distill_sums(box[0], box[0].detach(), model.tok_embeddings.weight, model.tok_embeddings.weight,
                          targets, teach, chunk=5)
    torch.testing.assert_close(ce, result["loss_sum"].float(), rtol=1e-5, atol=1e-4)
    (result["loss_sum"] + 0.5 * (kl - ce)).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad)


def test_restricted_rows_renormalize_the_kl_but_keep_full_vocabulary_cross_entropy():
    torch.manual_seed(3)
    hidden, teacher_hidden = torch.randn(1, 6, 8, requires_grad=True), torch.randn(1, 6, 8)
    weight, teacher_weight = torch.randn(40, 8), torch.randn(40, 8)
    targets, teach = torch.randint(0, 40, (1, 6)), torch.ones(1, 6, dtype=torch.bool)
    kl, ce = distill_sums(hidden, teacher_hidden, weight, teacher_weight, targets, teach, chunk=4, rows=25)
    log_student = (hidden[teach] @ weight[:25].T).log_softmax(-1)
    log_teacher = (teacher_hidden[teach] @ teacher_weight[:25].T).log_softmax(-1)
    expected = torch.nn.functional.kl_div(log_student, log_teacher, log_target=True, reduction="sum")
    full_ce = torch.nn.functional.cross_entropy(hidden[teach] @ weight.T, targets[teach], reduction="sum")
    torch.testing.assert_close(kl, expected.detach(), rtol=1e-5, atol=1e-4)
    torch.testing.assert_close(ce, full_ce.detach(), rtol=1e-5, atol=1e-4)
    teacher_weight[25:] += 100 * torch.randn(15, 8)
    moved, _ = distill_sums(hidden, teacher_hidden, weight, teacher_weight, targets, teach, chunk=4, rows=25)
    torch.testing.assert_close(moved, kl)


def test_identical_teacher_gives_zero_kl_and_no_positions_give_zero():
    torch.manual_seed(1)
    hidden, weight = torch.randn(1, 5, 8), torch.randn(30, 8)
    targets = torch.randint(0, 30, (1, 5))
    kl, _ = distill_sums(hidden, hidden, weight, weight, targets, torch.ones(1, 5, dtype=torch.bool), chunk=2)
    assert abs(float(kl)) < 1e-4
    kl, ce = distill_sums(hidden, hidden, weight, weight, targets, torch.zeros(1, 5, dtype=torch.bool), chunk=2)
    assert float(kl) == 0 and float(ce) == 0


def test_nested_helpers_are_not_shadowed_by_loop_accumulators():
    """The prefetch thread calls these helpers while the loop runs.

    A loop accumulator named like a nested helper (``taught``) silently turned
    the helper into a Tensor and crashed the prefetch thread once batches grew.
    """
    import ast
    from pathlib import Path
    tree = ast.parse(Path(__file__).with_name("train.py").read_text())
    main = next(node for node in tree.body
                if isinstance(node, ast.FunctionDef) and node.name == "main")
    helpers = {node.name for node in main.body if isinstance(node, ast.FunctionDef)}
    assert helpers
    assigned = {target.id for node in ast.walk(main) if isinstance(node, ast.Assign)
                for target in node.targets if isinstance(target, ast.Name)}
    assert not helpers & assigned, f"loop variables shadow helpers: {sorted(helpers & assigned)}"
