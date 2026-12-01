"""GRPO specialists on the final SFT checkpoint (RL_PLAN §3, §3a).

One run trains one specialist: ``--mix`` names its pools, ``--langs`` keeps some languages
(``en``, ``!en``, ``hi,bn``), ``--modes`` sets the thinking-mode shares inside every pool, and
``--kl`` adds the k3 penalty against a frozen copy of the SFT weights (``--kl-reference``).

Every step each rank draws ``--prompts-per-rank`` problems from the pool mixture, samples
``--group`` rollouts of each with the bf16 rollout sampler (``spark_cpt.rollout``; same weights as
the trainer, refreshed every step), scores them, and drops groups whose rewards are all equal.
The rest are packed into rows of ``--pack-length`` and trained with the DAPO token-mean clipped
surrogate (clip 0.2 / 0.28, optional k3 KL) in ``--minibatches`` optimizer updates. The trainer's FP8 forward
and the bf16 sampler differ slightly, so each token's advantage carries the truncated importance
weight min(p_train_old / p_sampler, ``--tis-cap``).

Rewards (§3a, ``rl_rewards.combine``): correctness x language gate, + tool-call format bonus,
+ the in-group length term (shorter correct answers win; not for translation), - the overlong
cost in the last quarter of each problem's own cap, - the repetition cost; a rollout cut off at its
cap scores -1. Checks: ``math`` (math-verify / boxed), ``letter`` (MCQ), ``tool_calls`` (exact
calls, offered tools only), ``chrf`` (chrF++ against the reference translation), ``ifeval_g`` (share
of IFEvalG constraints followed, ``rl_if``), ``code`` (all kept tests pass in the sandbox, ``rl_code``),
``short_answer`` (best token F1 against the gold answers, ``rl_knowledge``). A thinking-mode answer counts
only after ``</think>``.

Forced close (JET, Just-Enough Thinking): a thinking rollout cut off before ``</think>`` also yields
one variant, the same trace cut at a uniform 25-75% of its length (moved back to a line break),
``</think>`` appended, and the answer sampled in at most a quarter of the cap. The variant joins its
group and is scored like any rollout, so a group in which every rollout rambles still has a gradient:
it pushes ``</think>`` up at the cut and the rambling after it down. The appended token is trained with
importance weight 1. Pool metrics, retirement and the held-out evaluation count natural rollouts only.

A problem that all G rollouts solve cleanly is retired. Every ``--eval-every`` steps the held-out
set is decoded greedily: accuracy, closed rate, loop rate and length per pool. The best composite
(mean pool accuracy) is kept as ``model-best.pt``. Two evaluations in a row that fall 0.03 below
the best, close fewer answers than the SFT model (-0.02), or loop more than max(1%, 2x SFT) restore
the best weights with half the learning rate; the third restore ends the run. ``--hours`` bounds the
wall time; ``touch <output>/STOP`` or SIGTERM checkpoints and exits. Two ranks reduce gradients by
hand (no DDP wrapper), so ranks may hold different numbers of rows.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import contextlib
import hashlib
import json
import math
import os
from pathlib import Path
import random
import signal
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

from spark_cpt import rl_rewards as R
from spark_cpt.rl_loss import grpo_advantages, grpo_token_loss, token_logprobs
from spark_cpt.rl_select import prompt_ids
from spark_cpt.rollout import Sampler, rollout_attention

PAD = 2
EOS = 1
CORRECT = 0.999
CUT_LO, CUT_HI, CUT_REACH = 0.25, 0.75, 64


def arguments(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--init", required=True, help="Spark safetensors directory (architecture and tokenizer rows)")
    p.add_argument("--weights", required=True, help="SFT checkpoint .pt holding 'model'")
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--train", required=True, help="comma-separated item files")
    p.add_argument("--heldout", required=True, help="comma-separated item files")
    p.add_argument("--output", required=True); p.add_argument("--resume", action="store_true")
    p.add_argument("--mix", default="math=0.30,science=0.14,tools=0.14,customer=0.10,translation=0.10,"
                                    "instructions=0.22")
    p.add_argument("--prompts-per-rank", type=int, default=32); p.add_argument("--group", type=int, default=8)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--lr", type=float, default=1e-6); p.add_argument("--warmup-steps", type=int, default=10)
    p.add_argument("--weight-decay", type=float, default=0.0); p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--clip-low", type=float, default=0.2); p.add_argument("--clip-high", type=float, default=0.28)
    p.add_argument("--tis-cap", type=float, default=2.0); p.add_argument("--minibatches", type=int, default=2)
    p.add_argument("--pack-length", type=int, default=16384); p.add_argument("--microbatch", type=int, default=4)
    p.add_argument("--max-steps", type=int, default=100000); p.add_argument("--hours", type=float, default=40.0)
    p.add_argument("--deadline", help="UTC time (2026-12-05T00:00:00Z) after which the run checkpoints and stops")
    p.add_argument("--eval-every", type=int, default=20); p.add_argument("--eval-per-pool", type=int, default=48)
    p.add_argument("--checkpoint-every", type=int, default=20)
    p.add_argument("--drop", type=float, default=0.03, help="composite drop below the best that counts a strike")
    p.add_argument("--seed", default="spark-rl-v1")
    p.add_argument("--precision", choices=("fp8", "bf16"), default="fp8")
    p.add_argument("--portable", action="store_true"); p.add_argument("--activation-checkpointing", action="store_true")
    p.add_argument("--langs", default="", help="keep only these languages: 'en', '!en' (all but English), 'hi,bn'")
    p.add_argument("--modes", default="", help="thinking-mode shares inside each pool, e.g. high=0.5,low=0.3,off=0.2")
    p.add_argument("--kl", type=float, default=0.0, help="k3 KL coefficient against the frozen SFT weights")
    p.add_argument("--kl-reference", help="checkpoint .pt for the KL reference (default --weights)")
    p.add_argument("--exclude", default="", help="comma-separated item files whose ids never train (gate sets)")
    p.add_argument("--forced-close", type=int, default=1,
                   help="1: a forced-close variant of every thinking rollout cut off before </think>; 0: none")
    a = p.parse_args(argv)
    if a.portable: a.precision = "bf16"
    if a.deadline:
        from datetime import datetime
        a.deadline = datetime.fromisoformat(a.deadline.replace("Z", "+00:00")).timestamp()
    a.mix = {k: float(v) for k, v in (part.split("=") for part in a.mix.split(",") if part)}
    a.modes = {k: float(v) for k, v in (part.split("=") for part in a.modes.split(",") if part)}
    return a


def language_filter(spec):
    """Predicate on an item's language for ``--langs``."""
    if not spec: return lambda lang: True
    negate = spec.startswith("!")
    langs = set(spec.lstrip("!").split(","))
    return (lambda lang: lang not in langs) if negate else (lambda lang: lang in langs)


# ---- rewards --------------------------------------------------------------------------------
def _ngrams(items, n):
    return Counter(tuple(items[i:i + n]) for i in range(len(items) - n + 1))


def chrf_pp(hypothesis, reference, char_order=6, word_order=2, beta=2.0):
    """chrF++ in [0, 1]: character 1-6-grams (spaces removed) and word 1-2-grams, precision and recall
    averaged over orders, F-beta with beta 2 (Popovic 2017; sacrebleu's defaults)."""
    hyp_chars, ref_chars = "".join(hypothesis.split()), "".join(reference.split())
    hyp_words, ref_words = hypothesis.split(), reference.split()
    precisions, recalls = [], []
    for items_h, items_r, order in ((hyp_chars, ref_chars, char_order), (hyp_words, ref_words, word_order)):
        for n in range(1, order + 1):
            h, r = _ngrams(items_h, n), _ngrams(items_r, n)
            th, tr = sum(h.values()), sum(r.values())
            if not th or not tr:
                continue
            match = sum(min(c, r[g]) for g, c in h.items())
            precisions.append(match / th); recalls.append(match / tr)
    if not precisions:
        return 0.0
    p, r = sum(precisions) / len(precisions), sum(recalls) / len(recalls)
    return 0.0 if p + r == 0 else (1 + beta ** 2) * p * r / (beta ** 2 * p + r)


def correctness(item, text):
    """(score in [0, 1], format bonus) for one decoded completion. A thinking-mode completion that
    never closes ``</think>`` has no answer and scores 0."""
    check, gold = item["check"], item["gold"]
    if item.get("mode") in ("low", "high") and "</think>" not in text:
        return 0.0, 0.0
    if check == "math":
        return R.math_reward(text, gold), 0.0
    if check == "letter":
        return R.mcq_letter_reward(text, gold), 0.0
    if check == "tool_calls":
        tools = item.get("tools")
        return R.tool_call_reward(R.parse_tool_calls(text), gold, tools=tools), R.parse_bonus(text, tools)
    if check == "chrf":
        return chrf_pp(R.answer_text(text).strip(), gold), 0.0
    if check == "ifeval":
        return R.ifeval_reward(item["user"], text, gold["instruction_id_list"], gold["kwargs"]), 0.0
    if check == "ifeval_g":
        from spark_cpt.rl_if import if_reward
        return if_reward(item["user"], text, gold["instruction_id_list"], gold["kwargs"]), 0.0
    if check == "code":
        from spark_cpt.rl_code import code_reward
        return code_reward(text, gold), 0.0
    if check == "short_answer":
        from spark_cpt.rl_knowledge import closed_book_reward, short_answer_reward
        if item.get("source") == "trivia_qa":
            return closed_book_reward(text, gold["answers"]), 0.0
        return short_answer_reward(text, gold["answers"]), 0.0
    raise ValueError(f"unknown check {check}")


def abstained_item(item, text):
    """True for a closed-book answer that is only "I don't know" (after a closed trace in thinking modes)."""
    if item.get("source") != "trivia_qa" or (item.get("mode") in ("low", "high") and "</think>" not in text):
        return False
    from spark_cpt.rl_knowledge import abstained
    return abstained(text)


def correctness_many(items, texts):
    """``correctness`` for parallel lists; code answers run in concurrent sandboxes."""
    out = [None] * len(texts)
    code = [i for i, it in enumerate(items) if it["check"] == "code"]
    if code:
        from spark_cpt.rl_code import code_rewards
        closed = [i for i in code if items[i].get("mode") not in ("low", "high") or "</think>" in texts[i]]
        for i in code: out[i] = (0.0, 0.0)
        for i, score in zip(closed, code_rewards([(texts[i], items[i]["gold"]) for i in closed])):
            out[i] = (score, 0.0)
    for i, it in enumerate(items):
        if out[i] is None: out[i] = correctness(it, texts[i])
    return out


def score_group(item, texts, results, scores=None):
    """Rewards and per-rollout facts for the G rollouts of one problem."""
    facts = []
    scores = scores or [correctness(item, text) for text in texts]
    for text, result, (score, bonus) in zip(texts, results, scores):
        lang_ok = R.language_gate(text, item.get("target") or item["lang"])
        facts.append({"score": float(score), "bonus": bonus, "lang_ok": lang_ok, "tokens": len(result["ids"]),
                      "finished": bool(result["finished"]), "looped": R.looped(text)})
    corrects = [f["score"] * f["lang_ok"] >= CORRECT and f["finished"] for f in facts]
    lengths = [f["tokens"] for f in facts]
    finished = [f["finished"] for f in facts]
    bonuses = ([0.0] * len(facts) if item["check"] == "chrf"
               else R.length_bonuses(lengths, corrects, finished))
    rewards = []
    for f, ok, length in zip(facts, corrects, bonuses):
        f["correct"] = ok
        rewards.append(R.combine(f["score"], lang_ok=f["lang_ok"], fmt_bonus=f["bonus"],
                                 repetition=R.REPETITION_COST if f["looped"] else 0.0,
                                 truncated=not f["finished"], overlong=R.overlong_penalty(f["tokens"], item["cap"]),
                                 length=length))
    return rewards, facts


def cut_point(ids, rng, breaks, lo=CUT_LO, hi=CUT_HI, reach=CUT_REACH):
    """Where to close a cut-off trace: a uniform share in [lo, hi] of its length, moved back to just after
    the nearest line-break token within ``reach`` tokens when there is one."""
    at = max(1, int(len(ids) * rng.uniform(lo, hi)))
    for j in range(at, max(0, at - reach), -1):
        if ids[j - 1] in breaks:
            return j
    return at


# ---- packing --------------------------------------------------------------------------------
def pack(sequences, length):
    """First-fit-decreasing packing of training sequences into rows of ``length``.

    A sequence is {"ids": prompt + completion, "start": first completion index, "advantage",
    "sampler_logp": per completion token}. Returns rows of numpy arrays: inputs, targets (-100 off the
    completion), positions, segments (-1 padding), mask, advantage and sampler log-prob per position, and
    ``forced`` at the completion index a sequence names under ``"forced"`` (an appended ``</think>``)."""
    order = sorted(range(len(sequences)), key=lambda i: -len(sequences[i]["ids"]))
    bins, room = [], []
    for i in order:
        need = len(sequences[i]["ids"]) - 1
        if need > length:
            raise ValueError(f"sequence of {need + 1} tokens exceeds the pack length {length}")
        for b, free in enumerate(room):
            if free >= need:
                bins[b].append(i); room[b] -= need; break
        else:
            bins.append([i]); room.append(length - need)
    rows = []
    for members in bins:
        row = {"inputs": np.full(length, PAD, np.int64), "targets": np.full(length, -100, np.int64),
               "positions": np.zeros(length, np.int64), "segments": np.full(length, -1, np.int64),
               "mask": np.zeros(length, bool), "advantage": np.zeros(length, np.float32),
               "sampler_logp": np.zeros(length, np.float32), "forced": np.zeros(length, bool), "members": members}
        at = 0
        for segment, i in enumerate(members):
            s = sequences[i]; ids = np.asarray(s["ids"], np.int64); n = len(ids) - 1
            row["inputs"][at:at + n] = ids[:-1]; row["targets"][at:at + n] = ids[1:]
            row["positions"][at:at + n] = np.arange(n); row["segments"][at:at + n] = segment
            lo = at + s["start"] - 1
            row["mask"][lo:at + n] = True
            row["advantage"][lo:at + n] = s["advantage"]
            row["sampler_logp"][lo:at + n] = s["sampler_logp"]
            if s.get("forced") is not None: row["forced"][lo + s["forced"]] = True
            at += n
        rows.append(row)
    return rows


# ---- distributed helpers --------------------------------------------------------------------
class Dist:
    def __init__(self):
        self.world = int(os.environ.get("WORLD_SIZE", 1)); self.rank = int(os.environ.get("RANK", 0))
        self.on = self.world > 1
        if self.on:
            import torch.distributed as dist
            dist.init_process_group("nccl"); self.dist = dist

    def sum(self, values, device):
        t = torch.tensor(values, dtype=torch.float64, device=device)
        if self.on: self.dist.all_reduce(t)
        return t.tolist()

    def grads(self, params, bucket_bytes=256 * 2 ** 20):
        if not self.on: return
        from torch._utils import _flatten_dense_tensors, _unflatten_dense_tensors
        grads = [p.grad for p in params]
        bucket, size = [], 0
        for g in grads + [None]:
            if g is not None:
                bucket.append(g); size += g.numel() * g.element_size()
            if bucket and (g is None or size >= bucket_bytes):
                flat = _flatten_dense_tensors(bucket); self.dist.all_reduce(flat)
                for target, value in zip(bucket, _unflatten_dense_tensors(flat, bucket)): target.copy_(value)
                bucket, size = [], 0

    def gather_objects(self, value):
        if not self.on: return [value]
        out = [None] * self.world; self.dist.all_gather_object(out, value); return out

    def barrier(self):
        if self.on: self.dist.barrier()


# ---- the run --------------------------------------------------------------------------------
class Run:
    def __init__(self, a, model, sampler, tokenizer, optimizer, dist, device, autocast=None, kl_reference=None):
        self.a, self.model, self.sampler, self.tok, self.opt, self.dist = a, model, sampler, tokenizer, optimizer, dist
        self.kl_reference = kl_reference
        self.device = device
        self.think_close = tokenizer.token_to_id("</think>")
        self.breaks = None
        self.autocast = autocast or (lambda: torch.autocast("cuda", dtype=torch.bfloat16))
        self.trained = [p for group in optimizer.param_groups for p in group["params"]]
        from spark_cpt.train import final_hidden
        self.box = final_hidden(model)
        self.kl_box = final_hidden(kl_reference) if kl_reference is not None else None
        self.out = Path(a.output)
        self.state = {"step": 0, "retired": [], "best": None, "baseline": None, "lr_scale": 1.0, "strikes": 0,
                      "restores": 0, "cursor": {}, "seconds": 0.0}

    # data
    def load(self, train_paths, heldout_paths):
        keep_lang = language_filter(getattr(self.a, "langs", ""))
        modes = getattr(self.a, "modes", None) or {}
        excluded = {json.loads(line)["id"] for path in filter(None, getattr(self.a, "exclude", "").split(","))
                    for line in open(path)}

        def items(paths, skip=()):
            for path in str(paths).split(","):
                for line in open(path):
                    item = json.loads(line)
                    if item["pool"] in self.a.mix and keep_lang(item["lang"]) and item["id"] not in skip: yield item
        # With --modes every pool splits into pool/mode buckets that share the pool's weight.
        self.pools = defaultdict(list)
        for item in items(train_paths, excluded):
            mode = item.get("mode", "off")
            if modes and modes.get(mode, 0) <= 0: continue
            self.pools[f"{item['pool']}/{mode}" if modes else item["pool"]].append(item)
        for pool in self.pools:
            self.pools[pool].sort(key=lambda it: hashlib.sha256((self.a.seed + it["id"]).encode()).digest())
        held = defaultdict(list)
        for item in items(heldout_paths): held[item["pool"]].append(item)
        self.heldout = {}
        for pool, items in held.items():
            items.sort(key=lambda it: hashlib.sha256(it["id"].encode()).digest())
            self.heldout[pool] = items[:self.a.eval_per_pool]
        weights = {}
        for bucket in self.pools:
            pool, _, mode = bucket.partition("/")
            if not mode:
                weights[bucket] = self.a.mix[pool]; continue
            present = sum(modes[m] for b in self.pools for m in [b.partition("/")[2]] if b.partition("/")[0] == pool)
            weights[bucket] = self.a.mix[pool] * modes[mode] / present
        total = sum(weights.values())
        self.weights = {p: w / total for p, w in sorted(weights.items())}

    def draw(self, step):
        """This rank's problems for ``step``: pool counts by largest remainder, items in a fixed shuffled
        order per pool, ranks interleaved, retired problems skipped."""
        n = self.a.prompts_per_rank
        quotas = {p: w * n for p, w in self.weights.items()}
        counts = {p: int(q) for p, q in quotas.items()}
        rng = random.Random(f"{self.a.seed}/{step}")
        for p in sorted(quotas, key=lambda p: (quotas[p] - counts[p], rng.random()), reverse=True)[:n - sum(counts.values())]:
            counts[p] += 1
        retired, chosen = set(self.state["retired"]), []
        for pool, count in sorted(counts.items()):
            # Filter before indexing so retirement remains effective after
            # multiple epochs and exhausted pools terminate without a busy loop.
            items = [item for item in self.pools[pool] if item["id"] not in retired]
            if not items:
                continue
            cursor = self.state["cursor"].get(pool, 0)
            for offset in range(count):
                index = ((cursor + offset) * self.dist.world + self.dist.rank) % len(items)
                chosen.append(items[index])
            self.state["cursor"][pool] = cursor + count
        return chosen

    # rollouts
    def rollouts(self, items, step, greedy=False, group=None):
        group = group or self.a.group
        self.sampler.load_from(self.model)
        with rollout_attention():
            results = self.sampler.generate([prompt_ids(it) for it in items], [it["cap"] for it in items],
                                            group=group, temperature=0.0 if greedy else self.a.temperature,
                                            seed=int(hashlib.sha256(f"{self.a.seed}/{step}/{self.dist.rank}".encode())
                                                     .hexdigest()[:12], 16))
        texts = [self.tok.decode(r["ids"][:-1] if r["finished"] else r["ids"], skip_special_tokens=False)
                 for r in results]
        if self.device.type == "cuda": torch.cuda.empty_cache()
        return results, texts

    def close_variants(self, items, results, step):
        """{rollout index: (result, text)} with one forced-close variant of every thinking rollout cut off
        before ``</think>``; the result's ``"forced"`` is the completion index of the appended token. Uses the
        weights ``rollouts`` loaded."""
        g, close = self.a.group, self.think_close
        if self.breaks is None:
            self.breaks = {i for i in range(self.tok.get_vocab_size())
                           if "\n" in self.tok.decode([i], skip_special_tokens=False)}
        rng = random.Random(f"{self.a.seed}/{step}/{self.dist.rank}/close")
        todo = []
        for index, r in enumerate(results):
            item = items[index // g]
            if item.get("mode") not in ("low", "high") or r["finished"] or close in r["ids"] or len(r["ids"]) < 2:
                continue
            cut = cut_point(r["ids"], rng, self.breaks)
            budget = min(item["cap"] - cut - 1, max(1, item["cap"] // 4))
            if budget >= 1:
                todo.append((index, cut, budget))
        if not todo:
            return {}
        with rollout_attention():
            answers = self.sampler.generate([prompt_ids(items[i // g]) + results[i]["ids"][:cut] + [close]
                                             for i, cut, _ in todo], [b for *_, b in todo], group=1,
                                            temperature=self.a.temperature,
                                            seed=int(hashlib.sha256(f"{self.a.seed}/{step}/{self.dist.rank}/close"
                                                                    .encode()).hexdigest()[:12], 16))
        if self.device.type == "cuda": torch.cuda.empty_cache()
        out = {}
        for (i, cut, _), answer in zip(todo, answers):
            r = results[i]
            result = {"ids": r["ids"][:cut] + [close] + answer["ids"], "logp": r["logp"][:cut] + [0.0] + answer["logp"],
                      "finished": answer["finished"], "forced": cut}
            text = self.tok.decode(result["ids"][:-1] if result["finished"] else result["ids"], skip_special_tokens=False)
            out[i] = (result, text)
        return out

    # training
    def _forward_hidden(self, row_batch, model=None, box=None):
        from terminus.document_attention import DocumentLayout
        model, box = (model, box) if model is not None else (self.model, self.box)
        x = torch.from_numpy(np.stack([r["inputs"] for r in row_batch])).to(self.device)
        layout = DocumentLayout.from_cpu(np.stack([r["positions"] for r in row_batch]),
                                         np.stack([r["segments"] for r in row_batch])).to(self.device)
        with self.autocast():
            model(x, None, return_logits=False, document_layout=layout)
        hidden = box[0]; box.clear()
        return hidden

    def _tensor(self, row_batch, key, dtype=None):
        t = torch.from_numpy(np.stack([r[key] for r in row_batch])).to(self.device)
        return t.to(dtype) if dtype is not None else t

    def _chunks(self, rows):
        m = self.a.microbatch
        for lo in range(0, len(rows), m):
            batch = rows[lo:lo + m]
            while len(batch) < m:
                batch = batch + [self._blank()]
            yield batch

    def _blank(self):
        length = self.a.pack_length
        return {"inputs": np.full(length, PAD, np.int64), "targets": np.full(length, -100, np.int64),
                "positions": np.zeros(length, np.int64), "segments": np.full(length, -1, np.int64),
                "mask": np.zeros(length, bool), "advantage": np.zeros(length, np.float32),
                "sampler_logp": np.zeros(length, np.float32), "old_logp": np.zeros(length, np.float32),
                "ref_logp": np.zeros(length, np.float32)}

    @torch.no_grad()
    def old_logprobs(self, rows):
        for batch in self._chunks(rows):
            real = [r for r in batch if "members" in r]
            hidden = self._forward_hidden(batch)
            mask = self._tensor(batch, "mask"); y = self._tensor(batch, "targets").clamp_min(0)
            logp = token_logprobs(hidden, self.model.tok_embeddings.weight, y, mask).float()
            full = torch.zeros(mask.shape, device=self.device); full[mask] = logp
            for r, values in zip(real, full[:len(real)].cpu().numpy()):
                r["old_logp"] = values
                # The appended </think> was never sampled: importance weight 1.
                r["sampler_logp"] = np.where(r["forced"], values, r["sampler_logp"]).astype(np.float32)
            del hidden
            if self.kl_reference is not None:
                hidden = self._forward_hidden(batch, self.kl_reference, self.kl_box)
                logp = token_logprobs(hidden, self.kl_reference.tok_embeddings.weight, y, mask).float()
                full = torch.zeros(mask.shape, device=self.device); full[mask] = logp
                for r, values in zip(real, full[:len(real)].cpu().numpy()):
                    r["ref_logp"] = values
                del hidden
        self.model.clear_fp8_weight_cache()

    def update(self, rows, lr):
        """One optimizer update over ``rows`` (this rank's share); returns detached stats."""
        tokens = self.dist.sum([float(sum(r["mask"].sum() for r in rows))], self.device)[0]
        if tokens == 0:
            # Adam would still move the weights on zero gradients through its moments.
            return {"tokens": 0.0, "skipped": True}
        for g in self.opt.param_groups: g["lr"] = g["base_lr"] * lr
        self.model.zero_grad(set_to_none=False)
        for p in self.trained:
            if p.grad is None: p.grad = torch.zeros_like(p)
        stats = defaultdict(float)
        for batch in self._chunks(rows):
            mask = self._tensor(batch, "mask")
            if not bool(mask.any()): continue
            hidden = self._forward_hidden(batch)
            y = self._tensor(batch, "targets").clamp_min(0)
            old = self._tensor(batch, "old_logp", torch.float32)
            weight = (old - self._tensor(batch, "sampler_logp", torch.float32)).exp().clamp(max=self.a.tis_cap)
            advantage = self._tensor(batch, "advantage", torch.float32) * weight
            ref = self._tensor(batch, "ref_logp", torch.float32) if self.kl_reference is not None else None
            loss, s = grpo_token_loss(hidden, self.model.tok_embeddings.weight, y, mask, old, advantage,
                                      clip_low=self.a.clip_low, clip_high=self.a.clip_high, normalizer=max(tokens, 1.0),
                                      ref_logp=ref, kl_coef=self.a.kl if ref is not None else 0.0)
            loss.backward()
            n = float(s["tokens"])
            stats["tokens"] += n; stats["clip"] += float(s["clip_fraction"]) * n
            stats["ratio"] += float(s["mean_ratio"]) * n; stats["tis"] += float(weight[mask].sum())
            stats["kl"] += float(s["kl"]) * n
            del hidden, loss
        self.dist.grads(self.trained)
        norm = torch.nn.utils.clip_grad_norm_(self.trained, self.a.grad_clip or float("inf"), foreach=True)
        if not torch.isfinite(norm):
            raise RuntimeError(f"non-finite gradient norm at step {self.state['step'] + 1}")
        self.model.clear_fp8_weight_cache()
        self.opt.step()
        self.model.clear_fp8_weight_cache()
        total = self.dist.sum([stats["tokens"], stats["clip"], stats["ratio"], stats["tis"], stats["kl"]], self.device)
        count = max(total[0], 1.0)
        return {"tokens": total[0], "clip_fraction": total[1] / count, "mean_ratio": total[2] / count,
                "tis_weight": total[3] / count, "kl": total[4] / count, "grad_norm": float(norm)}

    def lr(self, step):
        warm = min(1.0, (step + 1) / max(1, self.a.warmup_steps))
        return warm * self.state["lr_scale"]

    def step(self):
        step = self.state["step"]
        timing = {}
        begin = time.time()
        items = self.draw(step)
        results, texts = self.rollouts(items, step)
        timing["rollout"] = time.time() - begin
        begin = time.time()
        g = self.a.group
        variants = self.close_variants(items, results, step) if self.a.forced_close else {}
        timing["close"] = time.time() - begin
        begin = time.time()
        sequences, metrics = [], defaultdict(lambda: defaultdict(float))
        retire = []
        order = sorted(variants)
        scores = correctness_many([it for it in items for _ in range(g)] + [items[i // g] for i in order],
                                  texts + [variants[i][1] for i in order])
        extra = defaultdict(list)
        for i, score in zip(order, scores[len(texts):]):
            extra[i // g].append((variants[i][0], variants[i][1], score))
        for k, item in enumerate(items):
            more = extra[k]
            res = results[k * g:(k + 1) * g] + [v[0] for v in more]
            txt = texts[k * g:(k + 1) * g] + [v[1] for v in more]
            rewards, facts = score_group(item, txt, res, scores[k * g:(k + 1) * g] + [v[2] for v in more])
            adv, keep = grpo_advantages(rewards, len(rewards))
            natural = facts[:g]
            m = metrics[item["pool"]]
            m["groups"] += 1; m["rollouts"] += g
            m["reward"] += sum(rewards[:g]); m["correct"] += sum(f["correct"] for f in natural)
            m["closed"] += sum(f["finished"] for f in natural); m["looped"] += sum(f["looped"] for f in natural)
            m["tokens"] += sum(f["tokens"] for f in natural); m["flat_groups"] += float(not bool(keep[0]))
            m["forced"] += len(more); m["forced_correct"] += sum(f["correct"] for f in facts[g:])
            if all(f["correct"] and f["finished"] and not f["looped"] for f in natural):
                retire.append(item["id"])
            if not bool(keep[0]):
                continue
            prompt = prompt_ids(item)
            for r, a_i in zip(res, adv.tolist()):
                if not r["ids"]: continue
                sequences.append({"ids": prompt + r["ids"], "start": len(prompt), "advantage": a_i,
                                  "sampler_logp": np.asarray(r["logp"], np.float32), "forced": r.get("forced")})
        timing["score"] = time.time() - begin
        begin = time.time()
        minibatches = [sequences[i::self.a.minibatches] for i in range(self.a.minibatches)]
        packed = [pack(mb, self.a.pack_length) if mb else [] for mb in minibatches]
        for rows in packed:
            if rows: self.old_logprobs(rows)
        updates = [self.update(rows, self.lr(step)) for rows in packed]
        timing["train"] = time.time() - begin
        for ids in self.dist.gather_objects(retire): self.state["retired"].extend(ids)
        self.state["step"] = step + 1
        generated = sum(len(r["ids"]) for r in results) + sum(len(v[0]["ids"]) - v[0]["forced"] - 1 for v in variants.values())
        return self.reduce_metrics(metrics), updates, timing, generated

    def reduce_metrics(self, metrics):
        keys = ["groups", "rollouts", "reward", "correct", "closed", "looped", "tokens", "flat_groups", "forced",
                "forced_correct"]
        pools = sorted({b.partition("/")[0] for b in self.weights})
        flat = [metrics[p][k] for p in pools for k in keys]
        total = self.dist.sum(flat, self.device)
        out = {}
        for i, p in enumerate(pools):
            v = dict(zip(keys, total[i * len(keys):(i + 1) * len(keys)]))
            n = max(v["rollouts"], 1.0)
            out[p] = {"reward": round(v["reward"] / n, 4), "accuracy": round(v["correct"] / n, 4),
                      "closed": round(v["closed"] / n, 4), "looped": round(v["looped"] / n, 4),
                      "mean_tokens": round(v["tokens"] / n, 1), "flat_groups": int(v["flat_groups"]),
                      "groups": int(v["groups"]), "forced": int(v["forced"]),
                      "forced_accuracy": round(v["forced_correct"] / max(v["forced"], 1.0), 4)}
        return out

    @torch.no_grad()
    def evaluate(self):
        pools = sorted(self.heldout)
        mine = [it for p in pools for i, it in enumerate(self.heldout[p]) if i % self.dist.world == self.dist.rank]
        sums = defaultdict(float)
        for lo in range(0, len(mine), 64):
            chunk = mine[lo:lo + 64]
            results, texts = self.rollouts(chunk, -1, greedy=True, group=1)
            for item, result, text, (score, _) in zip(chunk, results, texts, correctness_many(chunk, texts)):
                ok = score * R.language_gate(text, item.get("target") or item["lang"])
                p = item["pool"]
                sums[p, "n"] += 1; sums[p, "accuracy"] += ok if item["check"] == "chrf" else float(ok >= CORRECT)
                sums[p, "closed"] += float(result["finished"]); sums[p, "looped"] += float(R.looped(text))
                sums[p, "tokens"] += len(result["ids"]); sums[p, "abstained"] += float(abstained_item(item, text))
        keys = ["n", "accuracy", "closed", "looped", "tokens", "abstained"]
        total = self.dist.sum([sums[p, k] for p in pools for k in keys], self.device)
        report = {}
        for i, p in enumerate(pools):
            v = dict(zip(keys, total[i * len(keys):(i + 1) * len(keys)])); n = max(v["n"], 1.0)
            report[p] = {k: round(v[k] / n, 4) for k in keys if k != "n"} | {"n": int(v["n"])}
        n_all = max(sum(r["n"] for r in report.values()), 1)
        report["_composite"] = round(sum(r["accuracy"] for r in report.values()) / max(len(pools), 1), 4)
        report["_closed"] = round(sum(r["closed"] * r["n"] for k, r in report.items() if not k.startswith("_")) / n_all, 4)
        report["_looped"] = round(sum(r["looped"] * r["n"] for k, r in report.items() if not k.startswith("_")) / n_all, 4)
        return report

    def judge(self, report):
        """'keep', 'best' or 'restore' / 'end' under the rollback rules in the module docstring."""
        s = self.state
        if s["baseline"] is None:
            s["baseline"] = report; s["best"] = {"step": s["step"], "composite": report["_composite"]}
            return "best"
        base = s["baseline"]
        bad = (report["_composite"] < s["best"]["composite"] - self.a.drop
               or report["_closed"] < base["_closed"] - 0.02
               or report["_looped"] > max(0.01, 2 * base["_looped"]))
        if report["_composite"] > s["best"]["composite"] and not bad:
            s["best"] = {"step": s["step"], "composite": report["_composite"]}; s["strikes"] = 0
            return "best"
        s["strikes"] = s["strikes"] + 1 if bad else 0
        if s["strikes"] < 2:
            return "keep"
        s["strikes"] = 0; s["restores"] += 1
        return "end" if s["restores"] > 2 else "restore"


def save(path, payload):
    from spark_cpt.train import save as atomic_save
    atomic_save(Path(path), payload)


def compact_optimizer(state_dict):
    """Optimizer state with the Adam moments in bf16 (half the checkpoint); ``load_state_dict`` casts
    them back to the fp32 parameter dtype."""
    def small(name, value):
        return value.to(torch.bfloat16) if torch.is_tensor(value) and value.is_floating_point() and name != "step" else value
    return {"state": {k: {n: small(n, v) for n, v in s.items()} for k, s in state_dict["state"].items()},
            "param_groups": state_dict["param_groups"]}


def restore_optimizer(optimizer, state_dict):
    optimizer.load_state_dict(state_dict)
    for group in optimizer.param_groups:
        for p in group["params"]:
            for name, value in optimizer.state.get(p, {}).items():
                if torch.is_tensor(value) and value.is_floating_point() and name != "step" and value.dtype != p.dtype:
                    optimizer.state[p][name] = value.to(p.dtype)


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
    length = a.pack_length + 8
    model, recipe = build_model(a, length)
    reference, _ = build_model(a, 32768, path=a.init)
    ckpts = sorted(out.glob("ckpt-*.pt"))
    if ckpts and not a.resume: raise ValueError("output holds checkpoints; pass --resume")
    source = ckpts[-1] if ckpts else Path(a.weights)
    # Fresh RL starts from model weights only. An SFT resume checkpoint also
    # contains its optimizer, which must not be materialized on the GPU.
    if ckpts:
        loaded = torch.load(source, map_location=device, weights_only=False)
    else:
        loaded = torch.load(source, map_location="cpu", mmap=True, weights_only=False)
    model.load_state_dict(loaded["model"], strict=True)
    optimizer = build_optimizer(model, SimpleNamespace(train_rows_from=0, peak_lr=a.lr, weight_decay=a.weight_decay))
    sampler = Sampler(reference, eos_ids=(EOS,), pad_id=PAD)
    kl_reference = None
    if a.kl > 0:
        kl_reference, _ = build_model(a, length, path=a.init)
        frozen = torch.load(a.kl_reference or a.weights, map_location="cpu", mmap=True, weights_only=False)["model"]
        with torch.no_grad():
            for name, parameter in kl_reference.named_parameters(): parameter.copy_(frozen[name])
        del frozen
    run = Run(a, model, sampler, tok, optimizer, dist, device,
              autocast=None if cuda else contextlib.nullcontext, kl_reference=kl_reference)
    run.load(a.train, a.heldout)
    if ckpts:
        restore_optimizer(optimizer, loaded["optimizer"]); run.state = loaded["rl_state"]
    if hasattr(run, "prepare_phase"):
        run.prepare_phase(source)
    del loaded
    contract = {"schema": "spark_rl_v1", "args": {k: v for k, v in vars(a).items() if k != "resume"},
                "recipe": recipe, "pools": {p: len(v) for p, v in run.pools.items()},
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
            # One resume point: the node's disk margin above kubelet eviction is a few checkpoints.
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
         "weights": run.weights})
    if run.state["baseline"] is None:
        evaluate()
    while run.state["step"] < a.max_steps:
        metrics, updates, timing, generated = run.step()
        run.state["seconds"] = time.time() - started
        log({"step": run.state["step"], "seconds": {k: round(v, 1) for k, v in timing.items()},
             "generated_tokens_per_rank": generated, "lr": a.lr * run.lr(run.state["step"] - 1),
             "pools": metrics, "updates": updates, "retired": len(run.state["retired"]),
             "peak_memory_gib": round(torch.cuda.max_memory_allocated() / 2 ** 30, 1) if cuda else 0.0})
        if primary and (out / "STOP").exists(): stop.append("STOP file")
        elapsed = time.time() - started
        late = elapsed > a.hours * 3600 or (a.deadline is not None and time.time() > a.deadline)
        halt = dist.sum([float(bool(stop) or late)], device)[0] > 0
        verdict = None
        if run.state["step"] % a.eval_every == 0 or halt or run.state["step"] == a.max_steps:
            verdict = evaluate()
        if halt or verdict == "end" or run.state["step"] % a.checkpoint_every == 0 or run.state["step"] == a.max_steps:
            # A STOP or SIGTERM (a person, or the disk guard) leaves only the resume checkpoint.
            stopped = dist.sum([float(bool(stop))], device)[0] > 0
            checkpoint(final=(halt and not stopped) or verdict == "end" or run.state["step"] == a.max_steps)
        if halt or verdict == "end":
            log({"event": "stopped", "step": run.state["step"],
                 "reason": stop[:1] or (["rollback limit"] if verdict == "end" else ["time budget"])})
            break
    log({"event": "end", "step": run.state["step"], "best": run.state["best"], "hours": round((time.time() - started) / 3600, 2)})
    if dist.on: dist.dist.destroy_process_group()


if __name__ == "__main__":
    sys.exit(main())
