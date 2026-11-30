import os
from pathlib import Path
import random

import pytest

torch = pytest.importorskip("torch")

from spark_cpt.attn_probe import reference
from spark_cpt.long_probe import batch_for, kernel_check, row_layouts
from spark_cpt.needle_eval import build_case

TOKENIZER = (Path(os.environ.get("CI1_EXTERNAL", Path.home() / "ci1-external"))
             / "spark_cpt" / "tokenizer" / "selected" / "tokenizer.json")


def per_document(window, ignore_window=False):
    def attend(q, k, v, cu, longest, _window):
        pieces = []
        for doc in range(len(cu) - 1):
            span = slice(int(cu[doc]), int(cu[doc + 1]))
            pieces.append(reference(q[span], k[span], v[span], None if ignore_window else window))
        return torch.cat(pieces).to(q.dtype)
    return attend


@pytest.mark.parametrize("window", [None, 512])
def test_block_reference_matches_a_correct_kernel(window):
    lengths = [1600, 700, 64]
    errors = kernel_check(lengths, window, device="cpu", attend=per_document(window), head_dim=32)
    assert errors["finite_grads"]
    assert max(v for k, v in errors.items() if k != "finite_grads") < 0.02


def test_block_reference_catches_a_kernel_that_ignores_the_window():
    errors = kernel_check([1600], 512, device="cpu", attend=per_document(512, ignore_window=True), head_dim=32)
    assert errors["out"] > 0.1


def test_step_layouts_fill_65536_tokens_with_valid_documents():
    for name, rows in row_layouts().items():
        assert len({sum(r) for r in rows}) == 1 and len(rows) * sum(rows[0]) == 65536, name
        inputs, targets, layout = batch_for(rows, seed=0)
        assert layout.max_segment_length == max(max(r) for r in rows)
        ends = torch.tensor([sum(rows[0][:i + 1]) - 1 for i in range(len(rows[0]))])
        starts = torch.tensor([sum(rows[0][:i]) for i in range(len(rows[0]))])
        assert (targets[0, ends] == -100).all() and (inputs[0, starts] == 0).all()
        assert int((targets != -100).sum()) == inputs.numel() - sum(map(len, rows))
    assert max(row_layouts()["sft_2x32768_mix"][0]) == 24576


@pytest.mark.skipif(not TOKENIZER.exists(), reason="selected tokenizer lives outside the repo")
def test_needle_case_has_exact_length_and_fair_decoys():
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    docs = [tokenizer.encode("यह एक परीक्षण वाक्य है। " * 40, add_special_tokens=False).ids for _ in range(5)]
    for length, depth in ((4096, 0.1), (8192, 0.9)):
        context, choices = build_case(docs, tokenizer, length, depth, random.Random(1), 10)
        assert len(context) + len(choices[0]) == length and context[0] == 0
        assert len({tuple(c) for c in choices}) == 10 and len({len(c) for c in choices}) == 1
        text = tokenizer.decode(context, skip_special_tokens=False)
        needle_at = text.index("The secret code of")
        assert abs(needle_at / len(text) - depth) < 0.1
        assert text.rstrip().endswith(" is")
    again, _ = build_case(docs, tokenizer, 4096, 0.1, random.Random(1), 10)
    first, _ = build_case(docs, tokenizer, 4096, 0.1, random.Random(1), 10)
    assert again == first
