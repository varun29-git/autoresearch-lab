"""CPU checks of spark_cpt.rl_train on a tiny Spark model.

    PYTHONPATH=. python3 spark_cpt/test_rl_train.py
"""
from __future__ import annotations

import base64
from collections import Counter
import contextlib
import json
from pathlib import Path
import tempfile

import numpy as np
import torch

from spark_cpt import rl_train
from spark_cpt.rl_train import Dist, Run, chrf_pp, pack, score_group
from spark_cpt.rollout import Sampler
from spark_cpt.test_rollout import tiny


class DigitTokenizer:
    """Token i decodes to the digit i % 10 (so completions contain numbers); CLOSE is ``</think>`` and BREAK a
    line break."""
    CLOSE, BREAK = 96, 95

    def decode(self, ids, skip_special_tokens=False):
        names = {self.CLOSE: "</think>", self.BREAK: "\n"}
        return " ".join(names.get(i, str(i % 10)) for i in ids)

    def token_to_id(self, token):
        return self.CLOSE if token == "</think>" else None

    def get_vocab_size(self):
        return 97


def item(pool, prompt, cap, check="math", gold="7", lang="en", mode="off"):
    encoded = base64.b64encode(np.asarray(prompt, dtype="<u2").tobytes()).decode()
    return {"id": f"{pool}-{prompt[0]}-{len(prompt)}", "pool": pool, "lang": lang, "target": lang, "source": "t",
            "mode": mode, "check": check, "gold": gold, "teacher_tokens": cap // 3, "cap": cap,
            "prompt_tokens": len(prompt), "prompt": encoded}


def test_thinking_answer_needs_closed_trace():
    thinking = item("math", [3, 4], cap=40, gold="7", mode="high")
    assert rl_train.correctness(thinking, "the answer is 7")[0] == 0.0
    assert rl_train.correctness(thinking, "let me see 7 7 </think>The answer is \\boxed{7}.")[0] == 1.0
    assert rl_train.correctness(item("math", [3, 4], cap=40, gold="7"), "The answer is \\boxed{7}.")[0] == 1.0


def test_chrf_pp_bounds():
    assert abs(chrf_pp("the cat sat on the mat", "the cat sat on the mat") - 1.0) < 1e-9
    assert chrf_pp("xyz", "abc") == 0.0
    partial = chrf_pp("the cat sat", "the cat sat on the mat")
    assert 0.2 < partial < 1.0
    assert chrf_pp("", "abc") == 0.0


def test_pack_alignment():
    seqs = [{"ids": [0, 5, 6, 7, 8, 1], "start": 3, "advantage": 0.5, "sampler_logp": np.array([-1, -2, -3], np.float32)},
            {"ids": [0, 9, 4, 1], "start": 2, "advantage": -1.0, "sampler_logp": np.array([-4, -5], np.float32)}]
    rows = pack(seqs, 16)
    assert len(rows) == 1
    r = rows[0]
    # First sequence: inputs 0 5 6 7 8, targets 5 6 7 8 1, completion targets 7 8 1 at positions 2..4.
    assert r["inputs"][:5].tolist() == [0, 5, 6, 7, 8] and r["targets"][:5].tolist() == [5, 6, 7, 8, 1]
    assert r["mask"][:5].tolist() == [False, False, True, True, True]
    assert r["sampler_logp"][2:5].tolist() == [-1, -2, -3] and r["advantage"][2] == 0.5
    # Second sequence follows: positions restart, completion targets 4 1.
    assert r["positions"][5:8].tolist() == [0, 1, 2] and r["segments"][5:8].tolist() == [1, 1, 1]
    assert r["mask"][5:8].tolist() == [False, True, True] and r["sampler_logp"][6:8].tolist() == [-4, -5]
    assert (r["segments"][8:] == -1).all() and not r["mask"][8:].any()
    try:
        pack([{"ids": list(range(20)), "start": 1, "advantage": 0, "sampler_logp": np.zeros(19)}], 16)
        raise AssertionError("overlong sequence accepted")
    except ValueError:
        pass


def test_score_group_orders_rewards():
    it = item("math", [3, 4], cap=40, gold="7")
    texts = ["the answer is 7", "so 7", "the answer is 5", "7 " * 40]
    results = [{"ids": [0] * 10, "finished": True}, {"ids": [0] * 4, "finished": True},
               {"ids": [0] * 6, "finished": True}, {"ids": [0] * 40, "finished": False}]
    rewards, facts = score_group(it, texts, results)
    assert rewards[1] > rewards[0] > rewards[2] > rewards[3], rewards
    assert [f["correct"] for f in facts] == [True, True, False, False]
    assert rewards[3] <= -1.0


def test_closed_book_order_correct_abstain_wrong_cut():
    it = item("knowledge", [3, 4], cap=40, check="short_answer", gold={"answers": ["Sinclair Lewis"]}, mode="low")
    it["source"] = "trivia_qa"
    texts = ["who wrote it </think>Sinclair Lewis", "not sure </think>I don't know.", "</think>Upton Sinclair",
             "</think>Lewis", "still thinking about it"]
    results = [{"ids": [0] * 8, "finished": True}] * 4 + [{"ids": [0] * 40, "finished": False}]
    rewards, _ = score_group(it, texts, results)
    assert rewards[0] > rewards[1] == 0.0 > rewards[2] == rewards[3] == -0.5 > rewards[4], rewards
    assert rl_train.abstained_item(it, texts[1]) and not rl_train.abstained_item(it, "I don't know")
    reading = dict(it, source="indic_squad")
    assert 0 < rl_train.correctness(reading, "</think>Lewis")[0] < 1 and not rl_train.abstained_item(reading, texts[1])


def make_run(tmp, mix="math=1.0", mode="off"):
    model = tiny(4).train()
    reference = tiny(4)
    a = rl_train.arguments(["--init", "x", "--weights", "x", "--tokenizer", "x", "--train", "x", "--heldout", "x",
                            "--output", str(tmp), "--mix", mix, "--prompts-per-rank", "2", "--group", "4",
                            "--pack-length", "64", "--microbatch", "2", "--eval-per-pool", "2", "--lr", "1e-2",
                            "--warmup-steps", "1"])
    from spark_cpt.train import build_optimizer
    from types import SimpleNamespace
    optimizer = build_optimizer(model, SimpleNamespace(train_rows_from=0, peak_lr=a.lr, weight_decay=0.0))
    # Several end tokens so that tiny random models finish some rollouts and groups differ.
    run = Run(a, model, Sampler(reference, eos_ids=(1, 3, 7, 11, 13)), DigitTokenizer(), optimizer, Dist(),
              torch.device("cpu"),
              autocast=contextlib.nullcontext)
    train = [item("math", [10 + k, 20, 30], cap=12, gold=str(k % 10), mode=mode) for k in range(6)]
    held = [item("math", [50 + k, 60], cap=8, gold=str(k)) for k in range(2)]
    for name, rows in (("train.jsonl", train), ("heldout.jsonl", held)):
        (Path(tmp) / name).write_text("".join(json.dumps(r) + "\n" for r in rows))
    run.load(Path(tmp) / "train.jsonl", Path(tmp) / "heldout.jsonl")
    return run


def test_step_runs_and_moves_weights():
    with tempfile.TemporaryDirectory() as tmp:
        run = make_run(tmp)
        before = {n: p.detach().clone() for n, p in run.model.named_parameters()}
        torch.manual_seed(0)
        moved = False
        for _ in range(4):
            metrics, updates, timing, generated = run.step()
            assert set(metrics) == {"math"} and generated > 0
            for u in updates:
                if u.get("tokens"):
                    assert np.isfinite(u["grad_norm"]) and 0 <= u["clip_fraction"] <= 1
                    assert 0.5 < u["mean_ratio"] < 2.0
                    moved = True
        changed = any(not torch.equal(before[n], p) for n, p in run.model.named_parameters())
        assert moved and changed, (moved, changed)
        assert run.state["step"] == 4


def test_cut_point_snaps_to_a_line_break():
    import random
    ids = [5] * 100
    ids[40] = DigitTokenizer.BREAK
    rng = random.Random(0)
    cuts = [rl_train.cut_point(ids, rng, {DigitTokenizer.BREAK}) for _ in range(200)]
    assert all(25 <= c <= 75 for c in cuts) and Counter(cuts)[41] > 20
    assert all(c == 41 for c in cuts if 41 <= c < 41 + 64)
    assert all(25 <= rl_train.cut_point([5] * 100, rng, set()) <= 75 for _ in range(50))


def test_forced_close_gives_an_all_rambling_group_a_gradient():
    from spark_cpt.rl_loss import grpo_advantages
    it = item("math", [3, 4], cap=40, gold="7", mode="high")
    texts = ["7 7 7 and so on"] * 4
    results = [{"ids": [0] * 40, "finished": False}] * 4
    rewards, _ = score_group(it, texts, results)
    assert not grpo_advantages(rewards, 4)[1].any()
    rewards, facts = score_group(it, texts + ["7 7 </think>\\boxed{7}", "7 </think>\\boxed{5}"],
                                 results + [{"ids": [0] * 15, "finished": True}, {"ids": [0] * 12, "finished": True}])
    adv, keep = grpo_advantages(rewards, len(rewards))
    assert keep.all() and adv[4] > adv[5] > adv[0] and facts[4]["correct"] and not facts[5]["correct"]


class AnswerSampler:
    """Answers every forced-close prompt with tokens 7, 1 (end) and records the prompts and caps."""

    def __init__(self):
        self.calls = []

    def generate(self, prompts, caps, **kwargs):
        self.calls.append((prompts, caps))
        return [{"ids": [7, 1], "logp": [-0.5, -0.1], "finished": True} for _ in prompts]


def test_close_variants_cut_append_and_skip():
    with tempfile.TemporaryDirectory() as tmp:
        run = make_run(tmp, mode="high")
        run.sampler = AnswerSampler()
        items = run.draw(0)
        trace = [5, 5, DigitTokenizer.BREAK, 5, 5, 5, 5, 5, 5, 5, 5, 5]
        cut_off = {"ids": trace, "logp": [-1.0] * 12, "finished": False}
        done = {"ids": [5, 1], "logp": [-1.0, -1.0], "finished": True}
        closed = {"ids": [5, DigitTokenizer.CLOSE, 5, 5], "logp": [-1.0] * 4, "finished": False}
        results = [cut_off, done, closed, cut_off] + [done] * 4
        out = run.close_variants(items, results, 0)
        assert sorted(out) == [0, 3]
        prompts, caps = run.sampler.calls[0]
        assert caps == [3, 3]
        for i in (0, 3):
            result, text = out[i]
            cut = result["forced"]
            assert 3 <= cut <= 9 and result["ids"] == trace[:cut] + [DigitTokenizer.CLOSE, 7, 1]
            assert result["logp"] == [-1.0] * cut + [0.0, -0.5, -0.1] and result["finished"]
            assert "</think>" in text and text.endswith("7")
        assert prompts[0][-1] == DigitTokenizer.CLOSE
        (Path(tmp) / "off").mkdir()
        off = make_run(Path(tmp) / "off")
        off.sampler = AnswerSampler()
        assert off.close_variants(off.draw(0), [cut_off] * 8, 0) == {} and not off.sampler.calls


def test_forced_token_trains_at_importance_weight_one():
    with tempfile.TemporaryDirectory() as tmp:
        run = make_run(tmp)
        seqs = [{"ids": [10, 20, 5, 5, DigitTokenizer.CLOSE, 7, 1], "start": 2, "advantage": 1.0,
                 "sampler_logp": np.array([-1, -1, 0.0, -2, -2], np.float32), "forced": 2}]
        rows = pack(seqs, run.a.pack_length)
        assert rows[0]["forced"].tolist().index(True) == 3 and rows[0]["forced"].sum() == 1
        run.old_logprobs(rows)
        r = rows[0]
        assert r["sampler_logp"][3] == r["old_logp"][3] != 0.0
        assert r["sampler_logp"][[1, 2, 4, 5]].tolist() == [-1, -1, -2, -2]


def test_step_with_thinking_items_adds_forced_variants():
    with tempfile.TemporaryDirectory() as tmp:
        run = make_run(tmp, mode="high")
        torch.manual_seed(0)
        forced = 0
        for _ in range(4):
            metrics, updates, timing, generated = run.step()
            forced += metrics["math"]["forced"]
            assert 0 <= metrics["math"]["forced_accuracy"] <= 1 and "close" in timing
            assert 0 <= metrics["math"]["closed"] <= 1
        assert forced > 0 and run.state["step"] == 4


def test_first_minibatch_is_on_policy():
    """Before any update the trainer's log-probs equal the sampler's (same weights, fp32 on CPU)."""
    with tempfile.TemporaryDirectory() as tmp:
        run = make_run(tmp)
        items = run.draw(0)
        results, _ = run.rollouts(items, 0)
        from spark_cpt.rl_select import prompt_ids
        seqs = [{"ids": prompt_ids(it) + r["ids"], "start": len(prompt_ids(it)), "advantage": 1.0,
                 "sampler_logp": np.asarray(r["logp"], np.float32)}
                for it, r in zip([it for it in items for _ in range(4)], results) if r["ids"]]
        rows = pack(seqs, 64)
        run.old_logprobs(rows)
        for r in rows:
            m = r["mask"]
            assert np.allclose(r["old_logp"][m], r["sampler_logp"][m], atol=1e-3)


def test_eval_and_judge():
    with tempfile.TemporaryDirectory() as tmp:
        run = make_run(tmp)
        report = run.evaluate()
        assert report["math"]["n"] == 2 and 0 <= report["_composite"] <= 1
        assert run.judge(report) == "best"
        worse = json.loads(json.dumps(report)); worse["_composite"] = report["_composite"] - 0.5
        assert run.judge(worse) == "keep" and run.judge(worse) == "restore"
        assert run.state["restores"] == 1


def test_compact_optimizer_round_trip():
    from spark_cpt.train import build_optimizer
    from types import SimpleNamespace
    model = tiny(4).train()
    args = SimpleNamespace(train_rows_from=0, peak_lr=1e-3, weight_decay=0.0)
    optimizer = build_optimizer(model, args)
    for p in model.parameters(): p.grad = torch.randn_like(p)
    optimizer.step()
    saved = rl_train.compact_optimizer(optimizer.state_dict())
    assert all(v.dtype == torch.bfloat16 for s in saved["state"].values() for n, v in s.items()
               if torch.is_tensor(v) and v.is_floating_point() and n != "step")
    fresh = build_optimizer(model, args)
    rl_train.restore_optimizer(fresh, saved)
    for p in model.parameters():
        for name, value in fresh.state[p].items():
            if torch.is_tensor(value) and value.is_floating_point() and name != "step":
                assert value.dtype == p.dtype
                assert torch.allclose(value, optimizer.state[p][name], rtol=1e-2, atol=1e-8)


def test_main_runs_checkpoints_and_resumes():
    """The launcher's path on CPU: baseline eval, steps, eval, checkpoint, final weights, then --resume."""
    import sys
    import types
    from spark_cpt import train
    saved_build, saved_tok = train.build_model, sys.modules.get("tokenizers")
    torch.manual_seed(0)
    student_init = tiny(4)

    def build_model(a, length, path=None):
        model = tiny(4)
        if path is None:
            model.load_state_dict(student_init.state_dict())
            return model.train(), {"test": True}
        return model.eval().requires_grad_(False), {}

    stub = types.ModuleType("tokenizers")
    stub.Tokenizer = types.SimpleNamespace(from_file=lambda path: DigitTokenizer())
    try:
        train.build_model, sys.modules["tokenizers"] = build_model, stub
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            torch.save({"model": student_init.state_dict()}, tmp / "sft.pt")
            rows = [item("math", [10 + k, 20, 30], cap=12, gold=str(k % 10)) for k in range(6)]
            held = [item("math", [50 + k, 60], cap=8, gold=str(k)) for k in range(2)]
            (tmp / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            (tmp / "held.jsonl").write_text("".join(json.dumps(r) + "\n" for r in held))
            base = ["--init", "x", "--weights", str(tmp / "sft.pt"), "--tokenizer", "x",
                    "--train", str(tmp / "train.jsonl"), "--heldout", str(tmp / "held.jsonl"),
                    "--output", str(tmp / "run"), "--mix", "math=1", "--prompts-per-rank", "2", "--group", "4",
                    "--pack-length", "64", "--microbatch", "2", "--eval-per-pool", "2", "--eval-every", "2",
                    "--checkpoint-every", "2", "--lr", "1e-3", "--warmup-steps", "1"]
            rl_train.main(base + ["--max-steps", "3"])
            events = [json.loads(l) for l in open(tmp / "run" / "events.jsonl")]
            assert [e["event"] for e in events if "event" in e][:2] == ["start", "eval"]
            assert sum(1 for e in events if "event" not in e) == 3, events
            assert sorted(p.name for p in (tmp / "run").glob("*.pt")) == ["ckpt-000003.pt", "model-best.pt",
                                                                          "model-final.pt"]
            try:
                rl_train.main(base + ["--max-steps", "4"])
                raise AssertionError("ran over existing checkpoints without --resume")
            except ValueError:
                pass
            rl_train.main(base + ["--max-steps", "4", "--resume"])
            events = [json.loads(l) for l in open(tmp / "run" / "events.jsonl")]
            assert events[-1]["event"] == "end" and events[-1]["step"] == 4
            assert sorted(p.name for p in (tmp / "run").glob("ckpt-*.pt")) == ["ckpt-000004.pt"]
            assert json.loads((tmp / "run" / "contract.json").read_text())["recipe"] == {"test": True}
            rl_train.main(base[:base.index("--output") + 1] + [str(tmp / "kl")] + base[base.index("--output") + 2:]
                          + ["--max-steps", "2", "--kl", "1e-3"])
            steps = [json.loads(l) for l in open(tmp / "kl" / "events.jsonl") if '"event"' not in l]
            assert all("kl" in u for s in steps for u in s["updates"] if u.get("tokens")), steps
    finally:
        train.build_model = saved_build
        if saved_tok is None: sys.modules.pop("tokenizers", None)
        else: sys.modules["tokenizers"] = saved_tok


def test_language_filter_and_mode_buckets():
    with tempfile.TemporaryDirectory() as tmp:
        a = rl_train.arguments(["--init", "x", "--weights", "x", "--tokenizer", "x", "--train", "x", "--heldout", "x",
                                "--output", tmp, "--mix", "math=0.75,science=0.25", "--langs", "!en",
                                "--modes", "high=0.5,low=0.3,off=0.2", "--prompts-per-rank", "20"])
        run = Run.__new__(Run); run.a, run.dist, run.state = a, Dist(), {"cursor": {}, "retired": []}
        rows = [item(pool, [k, 1], cap=8, lang=lang, mode=mode)
                for k, (pool, lang, mode) in enumerate((p, l, m) for p in ("math", "science") for l in ("en", "hi", "ta")
                                                       for m in ("high", "low", "off") for _ in range(3))]
        rows = [r for r in rows if not (r["pool"] == "science" and r["mode"] == "off")]
        for r in rows: r["id"] = f"{r['pool']}-{r['lang']}-{r['mode']}-{r['prompt']}-{rows.index(r)}"
        (Path(tmp) / "t.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        run.load(Path(tmp) / "t.jsonl", Path(tmp) / "t.jsonl")
        assert all(it["lang"] != "en" for b in run.pools.values() for it in b)
        assert all(it["lang"] != "en" for b in run.heldout.values() for it in b)
        assert set(run.pools) == {"math/high", "math/low", "math/off", "science/high", "science/low"}
        w = run.weights
        assert abs(w["math/high"] - 0.75 * 0.5) < 1e-9 and abs(w["math/off"] - 0.75 * 0.2) < 1e-9
        # Science has no off-mode items, so its 0.25 splits 5:3 over high and low.
        assert abs(w["science/high"] - 0.25 * 0.5 / 0.8) < 1e-9 and abs(sum(w.values()) - 1) < 1e-9
        drawn = run.draw(0)
        counts = Counter(f"{it['pool']}/{it['mode']}" for it in drawn)
        # Quotas: math/high 7.5, math/low 4.5, math/off 3, science/high 3.125, science/low 1.875.
        assert counts["math/high"] in (7, 8) and counts["math/off"] == 3 and counts["science/high"] == 3, counts
        assert len(drawn) == 20


def test_kl_reference_starts_at_zero_and_grows():
    with tempfile.TemporaryDirectory() as tmp:
        run = make_run(tmp)
        run.a.kl = 0.5
        reference = tiny(4); reference.load_state_dict(run.model.state_dict()); reference.eval().requires_grad_(False)
        from spark_cpt.train import final_hidden
        run.kl_reference, run.kl_box = reference, final_hidden(reference)
        torch.manual_seed(0)
        kls = []
        for _ in range(4):
            _, updates, _, _ = run.step()
            kls += [u["kl"] for u in updates if u.get("tokens")]
        assert kls and abs(kls[0]) < 1e-5, kls
        assert max(kls) > 1e-6, kls


def test_draw_skips_retired_and_splits_pools():
    with tempfile.TemporaryDirectory() as tmp:
        run = make_run(tmp)
        first = run.draw(0)
        run.state["retired"] = [first[0]["id"]]
        later = [it["id"] for s in range(1, 4) for it in run.draw(s)]
        assert first[0]["id"] not in later
        for pool in run.pools:
            run.state["cursor"][pool] = 100 * len(run.pools[pool])
        assert first[0]["id"] not in [it["id"] for it in run.draw(4)]
        run.state["retired"] = [it["id"] for rows in run.pools.values() for it in rows]
        assert run.draw(5) == []


if __name__ == "__main__":
    import sys
    failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            try:
                fn(); print("ok  ", name)
            except Exception as error:
                import traceback
                failed += 1; print("FAIL", name); traceback.print_exc()
    sys.exit(1 if failed else 0)
