"""CPU checks of spark_cpt.opd_train on tiny Spark models.

    PYTHONPATH=. python3 spark_cpt/test_opd_train.py
"""
from __future__ import annotations

import contextlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

import torch

from spark_cpt import opd_train
from spark_cpt.opd_train import OPDRun, bucket
from spark_cpt.rl_train import Dist
from spark_cpt.rollout import Sampler
from spark_cpt.test_rl_train import DigitTokenizer, item
from spark_cpt.test_rollout import tiny
from terminus.spark import SparkBitNetLlama, spark_x26_1_7b_config


def wide_teacher(seed=5):
    """A teacher with a wider query than its residual width (the 4B's shape), same 97-row vocabulary."""
    torch.manual_seed(seed)
    config = spark_x26_1_7b_config(
        vocab_size=97, dim=48, n_layers=4, n_heads=4, n_kv_heads=2, attention_head_dim=32, ffn_dim=96,
        max_seq_len=512, local_attention_window=4, global_attention_every=4, linear_backend="torch",
        quantize_activations=False, fp8_backward="bf16", fp8_quantizer="torch", fp8_cache_weights=False,
        fused_pointwise=False, fused_qkv=False, loss_backend="checkpoint", attention_backend="sdpa_reference")
    model = SparkBitNetLlama(config).eval().requires_grad_(False)
    with torch.no_grad():
        for p in model.parameters():
            if p.dim() > 1: p.normal_(0, 0.3)
    return model


def make_run(tmp, lr="3e-3"):
    student = tiny(4).train()
    a = opd_train.arguments(["--init", "x", "--weights", "x", "--tokenizer", "x", "--train", "x", "--heldout", "x",
                             "--output", str(tmp), "--mix", "math@en=0.5,math@indic=0.5", "--routes", "x",
                             "--teachers", "x", "--prompts-per-rank", "4", "--samples", "2", "--pack-length", "64",
                             "--microbatch", "2", "--eval-per-pool", "2", "--lr", lr, "--warmup-steps", "1",
                             "--top-k", "8"])
    from spark_cpt.train import build_optimizer
    optimizer = build_optimizer(student, SimpleNamespace(train_rows_from=0, peak_lr=a.lr, weight_decay=0.0))
    teachers = {"spec": (tiny(4, seed=3).requires_grad_(False), None), "big": (wide_teacher(), 60)}
    routes = {"math@en": "big", "math@indic": "spec"}
    run = OPDRun(a, student, Sampler(tiny(4), eos_ids=(1, 3, 7, 11, 13)), DigitTokenizer(), optimizer, Dist(),
                 torch.device("cpu"), teachers, routes, autocast=contextlib.nullcontext)
    train = [item("math", [10 + k, 20, 30], cap=12, gold=str(k % 10), lang="en" if k % 2 else "hi") for k in range(8)]
    held = [item("math", [50 + k, 60], cap=8, gold=str(k)) for k in range(2)]
    (Path(tmp) / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in train))
    (Path(tmp) / "held.jsonl").write_text("".join(json.dumps(r) + "\n" for r in held))
    run.load(Path(tmp) / "train.jsonl", Path(tmp) / "held.jsonl")
    return run


def test_buckets_and_routes():
    with tempfile.TemporaryDirectory() as tmp:
        run = make_run(tmp)
        assert set(run.pools) == {"math@en", "math@indic"} and abs(sum(run.weights.values()) - 1) < 1e-9
        assert bucket({"pool": "math", "lang": "ta"}) == "math@indic"
        drawn = run.draw(0)
        assert {bucket(it) for it in drawn} == {"math@en", "math@indic"}


def test_reverse_kl_falls_with_training():
    with tempfile.TemporaryDirectory() as tmp:
        run = make_run(tmp, lr="1e-2")
        torch.manual_seed(0)
        kls = []
        for _ in range(12):
            metrics, update, _, _ = run.step()
            assert set(metrics) == {"math@en", "math@indic"}
            if update.get("tokens"):
                assert set(update["by_teacher"]) <= {"big", "spec"} and torch.isfinite(torch.tensor(update["grad_norm"]))
                kls.append(update["reverse_kl"])
        assert len(kls) >= 8, kls
        assert sum(kls[-3:]) / 3 < sum(kls[:3]) / 3, kls


def test_unknown_teacher_is_refused():
    with tempfile.TemporaryDirectory() as tmp:
        run = make_run(tmp)
        try:
            OPDRun(run.a, run.model, run.sampler, run.tok, run.opt, Dist(), torch.device("cpu"),
                   {"spec": (tiny(4), None)}, {"math@en": "missing"}, autocast=contextlib.nullcontext)
            raise AssertionError("accepted a route to a teacher that is not loaded")
        except ValueError:
            pass


def test_main_runs_end_to_end():
    import sys
    import types
    from spark_cpt import train
    saved_build, saved_tok = train.build_model, sys.modules.get("tokenizers")
    torch.manual_seed(0)
    student = tiny(4)

    def build_model(a, length, path=None):
        if path == "wide":
            return wide_teacher(), {}
        model = tiny(4, seed=9 if path == "spec" else 0)
        if path is None:
            model.load_state_dict(student.state_dict()); return model.train(), {"test": True}
        return model.eval().requires_grad_(False), {}

    stub = types.ModuleType("tokenizers")
    stub.Tokenizer = types.SimpleNamespace(from_file=lambda path: DigitTokenizer())
    try:
        train.build_model, sys.modules["tokenizers"] = build_model, stub
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            torch.save({"model": student.state_dict()}, tmp / "sft.pt")
            rows = [item("math", [10 + k, 20, 30], cap=12, gold=str(k % 10), lang="en" if k % 2 else "hi") for k in range(8)]
            (tmp / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            (tmp / "held.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows[:2]))
            (tmp / "routes.json").write_text(json.dumps({"routes": {"math@en": "big", "math@indic": "sft"}}))
            (tmp / "teachers.json").write_text(json.dumps({"big": {"init": "wide", "rows": 60},
                                                           "sft": {"init": "x"}, "unused": {"init": "spec"}}))
            opd_train.main(["--init", "x", "--weights", str(tmp / "sft.pt"), "--tokenizer", "x",
                            "--train", str(tmp / "train.jsonl"), "--heldout", str(tmp / "held.jsonl"),
                            "--output", str(tmp / "run"), "--mix", "math@en=0.5,math@indic=0.5",
                            "--routes", str(tmp / "routes.json"), "--teachers", str(tmp / "teachers.json"),
                            "--prompts-per-rank", "4", "--samples", "2", "--pack-length", "64", "--microbatch", "2",
                            "--eval-per-pool", "2", "--eval-every", "2", "--checkpoint-every", "2",
                            "--max-steps", "3", "--lr", "1e-3", "--warmup-steps", "1", "--top-k", "8"])
            events = [json.loads(l) for l in open(tmp / "run" / "events.jsonl")]
            assert events[0]["event"] == "start" and events[-1]["event"] == "end" and events[-1]["step"] == 3
            contract = json.loads((tmp / "run" / "contract.json").read_text())
            assert set(contract["teachers"]) == {"big", "sft"}
            assert sorted(p.name for p in (tmp / "run").glob("*.pt")) == ["ckpt-000003.pt", "model-best.pt",
                                                                          "model-final.pt"]
    finally:
        train.build_model = saved_build
        if saved_tok is None: sys.modules.pop("tokenizers", None)
        else: sys.modules["tokenizers"] = saved_tok


if __name__ == "__main__":
    import sys
    failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            try:
                fn(); print("ok  ", name)
            except Exception:
                import traceback
                failed += 1; print("FAIL", name); traceback.print_exc()
    sys.exit(1 if failed else 0)
