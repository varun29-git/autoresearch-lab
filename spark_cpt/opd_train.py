"""Multi-teacher on-policy distillation into dense v1 (RL_PLAN §11).

The student (final SFT weights) samples ``--samples`` rollouts of every drawn prompt with the bf16
rollout sampler. Each rollout goes to the teacher of its bucket (``--routes``: ``pool@en`` /
``pool@indic`` -> teacher name, chosen by ``rl_plan routes``), and the loss is the reverse KL(student ||
teacher) at every generated position over the union of both top-``--top-k`` token sets, both
renormalized on that union (``rl_loss.opd_reverse_kl``, MiniCPM5 form), token-mean over the update.
Teachers are frozen bf16 models held on the GPU: a specialist is the base architecture with its
``model-best.pt`` weights, ``sft`` is the student's starting weights, and the transplanted
Spark-X2.6-4B (``rows`` 44224) is compared on the shared Spark rows only.

Prompts come from the specialists' pools in the ``--mix`` shares (bucket keys as in ``--routes``).
Held-out evaluation, the best-weights file and the rollback rules are those of ``rl_train`` (greedy
decode, accuracy / closed / looped per pool, two strikes restore the best at half the learning rate,
the third ends the run). ``--hours`` / ``--deadline`` bound the run; ``touch <output>/STOP`` or SIGTERM
checkpoints and exits.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import contextlib
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

from spark_cpt.model_contract import output_weight_of

from spark_cpt import rl_rewards as R
from spark_cpt.rl_loss import opd_reverse_kl
from spark_cpt.rl_select import prompt_ids
from spark_cpt.rl_train import (EOS, PAD, Dist, Run, compact_optimizer, pack, restore_optimizer,
                                save)
from spark_cpt.rollout import Sampler


def arguments(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--init", required=True); p.add_argument("--weights", required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--train", required=True); p.add_argument("--heldout", required=True)
    p.add_argument("--exclude", default="")
    p.add_argument("--output", required=True); p.add_argument("--resume", action="store_true")
    p.add_argument("--mix", required=True, help="bucket shares, e.g. math@en=0.14,customer@indic=0.09")
    p.add_argument("--routes", required=True, help="JSON file: {'routes': {bucket: teacher}} (rl_plan routes)")
    p.add_argument("--teachers", required=True, help="JSON file: {name: {init, weights, rows}}")
    p.add_argument("--prompts-per-rank", type=int, default=32); p.add_argument("--samples", type=int, default=2)
    p.add_argument("--temperature", type=float, default=1.0); p.add_argument("--top-k", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-6); p.add_argument("--warmup-steps", type=int, default=10)
    p.add_argument("--weight-decay", type=float, default=0.0); p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--pack-length", type=int, default=16384); p.add_argument("--microbatch", type=int, default=4)
    p.add_argument("--max-steps", type=int, default=100000); p.add_argument("--hours", type=float, default=24.0)
    p.add_argument("--deadline")
    p.add_argument("--eval-every", type=int, default=20); p.add_argument("--eval-per-pool", type=int, default=48)
    p.add_argument("--checkpoint-every", type=int, default=20)
    p.add_argument("--drop", type=float, default=0.03)
    p.add_argument("--seed", default="spark-opd-v1")
    p.add_argument("--precision", choices=("fp8", "bf16"), default="fp8")
    p.add_argument("--portable", action="store_true"); p.add_argument("--activation-checkpointing", action="store_true")
    a = p.parse_args(argv)
    if a.portable: a.precision = "bf16"
    if a.deadline:
        from datetime import datetime
        a.deadline = datetime.fromisoformat(a.deadline.replace("Z", "+00:00")).timestamp()
    a.mix = {k: float(v) for k, v in (part.split("=") for part in a.mix.split(",") if part)}
    # rl_train's evaluation and draw read these.
    a.group, a.langs, a.modes, a.kl = a.samples, "", {}, 0.0
    return a


def bucket(item):
    return f"{item['pool']}@{'en' if item['lang'] == 'en' else 'indic'}"


class OPDRun(Run):
    def __init__(self, a, model, sampler, tokenizer, optimizer, dist, device, teachers, routes, autocast=None):
        super().__init__(a, model, sampler, tokenizer, optimizer, dist, device, autocast=autocast)
        from spark_cpt.train import final_hidden
        self.teachers = {name: (m, final_hidden(m), rows) for name, (m, rows) in teachers.items()}
        self.routes = routes
        missing = {t for t in routes.values() if t not in self.teachers}
        if missing: raise ValueError(f"routes name teachers that were not loaded: {sorted(missing)}")

    def load(self, train_paths, heldout_paths):
        excluded = {json.loads(line)["id"] for path in filter(None, self.a.exclude.split(",")) for line in open(path)}
        self.pools = defaultdict(list)
        for path in str(train_paths).split(","):
            for line in open(path):
                item = json.loads(line)
                if bucket(item) in self.a.mix and bucket(item) in self.routes and item["id"] not in excluded:
                    self.pools[bucket(item)].append(item)
        for b in self.pools:
            self.pools[b].sort(key=lambda it: hashlib.sha256((self.a.seed + it["id"]).encode()).digest())
        pools = {b.split("@")[0] for b in self.pools}
        held = defaultdict(list)
        for path in str(heldout_paths).split(","):
            for line in open(path):
                item = json.loads(line)
                if item["pool"] in pools: held[item["pool"]].append(item)
        self.heldout = {}
        for pool, items in held.items():
            items.sort(key=lambda it: hashlib.sha256(it["id"].encode()).digest())
            self.heldout[pool] = items[:self.a.eval_per_pool]
        total = sum(self.a.mix[b] for b in self.pools)
        self.weights = {b: self.a.mix[b] / total for b in sorted(self.pools)}

    def step(self):
        step = self.state["step"]
        timing, begin = {}, time.time()
        items = self.draw(step)
        results, texts = self.rollouts(items, step)
        timing["rollout"] = time.time() - begin
        g = self.a.samples
        groups, metrics = defaultdict(list), defaultdict(lambda: defaultdict(float))
        for k, item in enumerate(items):
            prompt = prompt_ids(item)
            m = metrics[bucket(item)]
            for r, text in zip(results[k * g:(k + 1) * g], texts[k * g:(k + 1) * g]):
                m["rollouts"] += 1; m["closed"] += r["finished"]; m["looped"] += R.looped(text)
                m["tokens"] += len(r["ids"])
                if r["ids"]:
                    groups[self.routes[bucket(item)]].append(
                        {"ids": prompt + r["ids"], "start": len(prompt), "advantage": 0.0,
                         "sampler_logp": np.zeros(len(r["ids"]), np.float32)})
        begin = time.time()
        packed = {t: pack(seqs, self.a.pack_length) for t, seqs in sorted(groups.items())}
        update = self.update(packed, self.lr(step))
        timing["train"] = time.time() - begin
        self.state["step"] = step + 1
        return self.reduce(metrics), update, timing, sum(len(r["ids"]) for r in results)

    def reduce(self, metrics):
        keys = ["rollouts", "closed", "looped", "tokens"]
        buckets = sorted(self.weights)
        total = self.dist.sum([metrics[b][k] for b in buckets for k in keys], self.device)
        out = {}
        for i, b in enumerate(buckets):
            v = dict(zip(keys, total[i * len(keys):(i + 1) * len(keys)])); n = max(v["rollouts"], 1.0)
            out[b] = {"teacher": self.routes[b], "closed": round(v["closed"] / n, 4), "looped": round(v["looped"] / n, 4),
                      "mean_tokens": round(v["tokens"] / n, 1)}
        return out

    def update(self, packed, lr):
        tokens = self.dist.sum([float(sum(r["mask"].sum() for rows in packed.values() for r in rows))], self.device)[0]
        if tokens == 0:
            return {"tokens": 0.0, "skipped": True}
        for group in self.opt.param_groups: group["lr"] = group["base_lr"] * lr
        self.model.zero_grad(set_to_none=False)
        for p in self.trained:
            if p.grad is None: p.grad = torch.zeros_like(p)
        kl = defaultdict(float); counted = defaultdict(float)
        for name, rows in packed.items():
            teacher, box, teacher_rows = self.teachers[name]
            for batch in self._chunks(rows):
                mask = self._tensor(batch, "mask")
                if not bool(mask.any()): continue
                with torch.no_grad():
                    teacher_hidden = self._forward_hidden(batch, teacher, box)
                hidden = self._forward_hidden(batch)
                loss, per_token = opd_reverse_kl(hidden, output_weight_of(self.model),
                                                 (teacher_hidden, output_weight_of(teacher)), mask,
                                                 top_k=self.a.top_k, rows=teacher_rows, normalizer=max(tokens, 1.0))
                loss.backward()
                kl[name] += float(per_token.sum()); counted[name] += float(mask.sum())
                del hidden, teacher_hidden, loss
        self.dist.grads(self.trained)
        norm = torch.nn.utils.clip_grad_norm_(self.trained, self.a.grad_clip or float("inf"), foreach=True)
        if not torch.isfinite(norm):
            raise RuntimeError(f"non-finite gradient norm at step {self.state['step'] + 1}")
        self.model.clear_fp8_weight_cache()
        self.opt.step()
        self.model.clear_fp8_weight_cache()
        names = sorted(self.teachers)
        total = self.dist.sum([kl[n] for n in names] + [counted[n] for n in names], self.device)
        per_teacher = {n: round(total[i] / total[len(names) + i], 5) for i, n in enumerate(names) if total[len(names) + i]}
        return {"tokens": tokens, "reverse_kl": round(sum(total[:len(names)]) / tokens, 5), "by_teacher": per_teacher,
                "grad_norm": float(norm)}


def load_teachers(a, spec, device, build_model, student_weights):
    teachers = {}
    for name, t in spec.items():
        model, _ = build_model(a, a.pack_length + 8, path=t["init"])
        weights = student_weights if name == "sft" and not t.get("weights") else t.get("weights")
        if weights:
            state = torch.load(weights, map_location="cpu", weights_only=False)["model"]
            with torch.no_grad():
                for n, p in model.named_parameters(): p.copy_(state[n])
            del state
        teachers[name] = (model, t.get("rows"))
    return teachers


def main(argv=None):
    a = arguments(argv)
    dist = Dist()
    cuda = torch.cuda.is_available()
    if cuda: torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    device = torch.device("cuda" if cuda else "cpu")
    out = Path(a.output); primary = dist.rank == 0
    if primary: out.mkdir(parents=True, exist_ok=True)
    from tokenizers import Tokenizer
    from spark_cpt.train import build_model, build_optimizer
    tok = Tokenizer.from_file(a.tokenizer)
    routes = json.loads(Path(a.routes).read_text())["routes"]
    spec = json.loads(Path(a.teachers).read_text())
    spec = {n: t for n, t in spec.items() if n in set(routes.values())}
    model, recipe = build_model(a, a.pack_length + 8)
    reference, _ = build_model(a, 32768, path=a.init)
    ckpts = sorted(out.glob("ckpt-*.pt"))
    if ckpts and not a.resume: raise ValueError("output holds checkpoints; pass --resume")
    loaded = torch.load(ckpts[-1] if ckpts else a.weights, map_location=device, weights_only=False)
    model.load_state_dict(loaded["model"], strict=True)
    optimizer = build_optimizer(model, SimpleNamespace(train_rows_from=0, peak_lr=a.lr, weight_decay=a.weight_decay))
    teachers = load_teachers(a, spec, device, build_model, a.weights)
    run = OPDRun(a, model, Sampler(reference, eos_ids=(EOS,), pad_id=PAD), tok, optimizer, dist, device, teachers,
                 routes, autocast=None if cuda else contextlib.nullcontext)
    run.load(a.train, a.heldout)
    if ckpts:
        restore_optimizer(optimizer, loaded["optimizer"]); run.state = loaded["rl_state"]
    del loaded
    contract = {"schema": "spark_opd_v1", "args": {k: v for k, v in vars(a).items() if k != "resume"},
                "recipe": recipe, "routes": routes, "teachers": spec,
                "pools": {b: len(v) for b, v in run.pools.items()}, "weights": run.weights,
                "heldout": {p: len(v) for p, v in run.heldout.items()}, "world": dist.world}
    if primary: (out / "contract.json").write_text(json.dumps(contract, indent=1, default=str))
    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append("SIGTERM"))

    def log(row):
        if not primary: return
        with (out / "events.jsonl").open("a") as h: h.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)

    def checkpoint(final=False):
        if primary:
            name = f"ckpt-{run.state['step']:06d}.pt"
            save(out / name, {"model": model.state_dict(), "optimizer": compact_optimizer(optimizer.state_dict()),
                              "rl_state": run.state, "contract": contract})
            for old in sorted(out.glob("ckpt-*.pt"))[:-1]: old.unlink()
            if final: save(out / "model-final.pt", {"model": model.state_dict(), "state": dict(run.state)})
            log({"event": "checkpoint", "file": name, "step": run.state["step"]})
        dist.barrier()

    def evaluate():
        begin = time.time(); report = run.evaluate(); verdict = run.judge(report)
        log({"event": "eval", "step": run.state["step"], "seconds": round(time.time() - begin, 1),
             "verdict": verdict, "report": report})
        if verdict == "best" and primary:
            save(out / "model-best.pt", {"model": model.state_dict(), "state": dict(run.state), "eval": report})
        if verdict == "restore":
            dist.barrier()
            best = torch.load(out / "model-best.pt", map_location=device, weights_only=False)
            model.load_state_dict(best["model"], strict=True); del best
            optimizer.state.clear(); run.state["lr_scale"] *= 0.5
            log({"event": "restore", "step": run.state["step"], "lr_scale": run.state["lr_scale"],
                 "restores": run.state["restores"]})
        return verdict

    started = time.time() - run.state.get("seconds", 0.0)
    log({"event": "start", "step": run.state["step"], "world": dist.world, "pools": contract["pools"],
         "weights": run.weights, "routes": routes})
    if run.state["baseline"] is None:
        evaluate()
    while run.state["step"] < a.max_steps:
        metrics, update, timing, generated = run.step()
        run.state["seconds"] = time.time() - started
        log({"step": run.state["step"], "seconds": {k: round(v, 1) for k, v in timing.items()},
             "generated_tokens_per_rank": generated, "lr": a.lr * run.lr(run.state["step"] - 1),
             "buckets": metrics, "update": update,
             "peak_memory_gib": round(torch.cuda.max_memory_allocated() / 2 ** 30, 1) if cuda else 0.0})
        if primary and (out / "STOP").exists(): stop.append("STOP file")
        late = time.time() - started > a.hours * 3600 or (a.deadline is not None and time.time() > a.deadline)
        halt = dist.sum([float(bool(stop) or late)], device)[0] > 0
        verdict = None
        if run.state["step"] % a.eval_every == 0 or halt or run.state["step"] == a.max_steps:
            verdict = evaluate()
        if halt or verdict == "end" or run.state["step"] % a.checkpoint_every == 0 or run.state["step"] == a.max_steps:
            stopped = dist.sum([float(bool(stop))], device)[0] > 0
            checkpoint(final=(halt and not stopped) or verdict == "end" or run.state["step"] == a.max_steps)
        if halt or verdict == "end":
            log({"event": "stopped", "step": run.state["step"],
                 "reason": stop[:1] or (["rollback limit"] if verdict == "end" else ["time budget"])})
            break
    log({"event": "end", "step": run.state["step"], "best": run.state["best"],
         "hours": round((time.time() - started) / 3600, 2)})
    if dist.on: dist.dist.destroy_process_group()


if __name__ == "__main__":
    sys.exit(main())
