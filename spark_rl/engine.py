"""Two-GPU MI300X training engine for the 7 Specialists, Multi-Turn Agentic RL, and MOPD."""
from __future__ import annotations

from collections import defaultdict
import contextlib
import copy
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import random
import signal
import time
from types import SimpleNamespace

import numpy as np
import torch

from spark_cpt.rl_train import Dist, pack
from spark_rl.agent_env import (
    fork_failed_episodes,
    gigpo_state_advantages,
    run_agent_episode,
)
from spark_rl.checkpoint import (
    atomic_save,
    rank_zero_io,
    export_hf_safetensors,
    prune_checkpoints,
)
from spark_rl.data import SparkPromptRenderer
from spark_rl.code_learning import code_group_signal
from spark_rl.eval_gate import compare_against_baseline, evaluate_heldout_pools
from spark_rl.harness import shape_group_rewards, select_jet_cuts, verify_many
from spark_rl.losses import (
    group_advantages,
    gspo_sequence_loss,
    output_weight_of,
    rlsd_token_advantages,
    sdpo_self_distill_loss,
    token_logprobs,
)
from spark_rl.mopd import MopdConsolidator, load_teacher_models, pack_distill_sequences
from spark_rl.sampler import build_spark_sampler, rollout_attention
from spark_rl.specialists import specialist_spec
from spark_cpt.model_contract import assert_independent_models
from spark_rl.state_contract import training_contract, bind_recipe, file_sha256, assert_resume_contract, capture_rng, restore_training_state

PAD_ID = 2
EOS_ID = 1
_STOP_REQUESTED = False


def _handle_signal(*_):
    global _STOP_REQUESTED
    _STOP_REQUESTED = True


def _should_stop(dist, deadline, output):
    # All ranks leave at the same update boundary, including SIGTERM and STOP.
    return any(dist.gather_objects(_STOP_REQUESTED or time.time()>=deadline or (Path(output)/'STOP').exists()))


def load_jsonl(path: str | Path) -> list[dict]:
    out = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                out.append(json.loads(line))
    return out


def build_spark_model(init_dir: str | Path, *, length: int, precision: str = "fp8", portable: bool = False, frozen_copy: bool = False):
    """Load SparkBitNetLlama cleanly on either MI300X (`cuda`/ROCm) or CPU tests."""
    from spark_cpt.train import final_hidden

    cuda = torch.cuda.is_available()
    if cuda:
        from spark_cpt.train import build_model
        ns = SimpleNamespace(
            init=str(init_dir),
            precision=precision,
            portable=portable,
            activation_checkpointing=False,
            qat=False,
        )
        model, recipe = build_model(ns, length=length, path=str(init_dir) if frozen_copy else None)
    else:
        from spark_cpt.train import spark_dims
        from terminus.spark import load_spark_x26
        settings = dict(
            linear_backend="torch",
            quantize_activations=False,
            fp8_backward="bf16",
            fp8_quantizer="torch",
            fp8_cache_weights=False,
            fused_pointwise=False,
            fused_qkv=False,
            loss_backend="checkpoint",
        )
        model = load_spark_x26(
            str(init_dir),
            device="cpu",
            dtype=torch.float32,
            attention_backend="sdpa_reference",
            max_seq_len=length,
            vocab_size=65536,
            **spark_dims(init_dir),
            **settings,
        )
        recipe = {"cpu": True}
        if frozen_copy:
            model.eval().requires_grad_(False)
        else:
            model.train()
    box = final_hidden(model)
    return model, box, recipe


def forward_hidden(row_batch: list[dict], *, model, box, device: torch.device, autocast_ctx) -> torch.Tensor:
    from terminus.document_attention import DocumentLayout

    x = torch.from_numpy(np.stack([r["inputs"] for r in row_batch])).to(device)
    layout = DocumentLayout.from_cpu(
        np.stack([r["positions"] for r in row_batch]),
        np.stack([r["segments"] for r in row_batch]),
    ).to(device)
    box.clear()
    with autocast_ctx():
        model(x, None, return_logits=False, document_layout=layout)
    hidden = box[0]
    box.clear()
    return hidden


def build_sdpo_messages(messages: list[dict], feedback: str) -> list[dict]:
    """Attach diagnostic execution/verifier feedback into a cloned prompt for SDPO self-teacher."""
    out = copy.deepcopy(messages)
    note = f"\n\n[Execution Diagnostics from prior attempt — correct these issues strictly]: {feedback}"
    if out and out[0].get("role") == "system":
        out[0]["content"] = str(out[0].get("content", "")) + note
    else:
        out.insert(0, {"role": "system", "content": note.strip()})
    return out


class SpecialistTrainer:
    """Single clean 2-GPU engine running JustRL+GSPO+RLSD/SDPO+Agentic harnesses."""

    def __init__(
        self,
        *,
        domain: str,
        init_dir: str | Path,
        weights_path: str | Path | None,
        train_items: list[dict],
        heldout_items: list[dict],
        output_dir: str | Path,
        hours: float = 16.0,
        deadline: float | None = None,
        max_steps: int = 500,
        prompts_per_rank: int = 16,
        group_size: int | None = None,
        lr: float | None = None,
        pack_length: int = 16384,
        microbatch: int = 2,
        eval_every: int = 20,
        checkpoint_every: int = 20,
        keep_last: int = 3,
        precision: str = "fp8",
        portable: bool = False,
        sdpo_coef: float = 0.25,
        rlsd_alpha: float = 0.25,
        cispo: bool = False,
        kl_coef: float = 0.0,
        resume: bool = False,
        seed: str = "spark-rl-2026",
        contract: dict | None = None,
    ):
        self.spec = specialist_spec(domain)
        self.domain = domain
        self.init_dir = Path(init_dir)
        self.output = Path(output_dir)
        self.output.mkdir(parents=True, exist_ok=True)
        self.hours = hours
        if deadline is not None and (not math.isfinite(deadline) or deadline<=time.time()):
            raise ValueError('future finite campaign deadline required')
        self.absolute_deadline=deadline
        if checkpoint_every<1:raise ValueError('checkpoint interval must be positive')
        self.checkpoint_every=checkpoint_every
        self.max_steps = max_steps
        self.prompts_per_rank = prompts_per_rank
        self.group = group_size or self.spec.group_size
        self.lr_peak = lr if lr is not None else self.spec.lr
        self.pack_length = pack_length
        self.microbatch = microbatch
        self.eval_every = eval_every
        self.keep_last = keep_last
        self.sdpo_coef = sdpo_coef if self.spec.use_sdpo else 0.0
        self.rlsd_alpha = rlsd_alpha
        self.cispo = cispo
        self.kl_coef = kl_coef
        self.seed = f"{seed}/{domain}"
        self.contract = contract
        if resume and contract is None:
            raise ValueError('resume requires a pinned training contract')

        self.code_client = None
        if domain == 'code':
            from spark_rl.remote_verifier import install_from_environment
            self.code_client = install_from_environment()

        self.dist = Dist()
        cuda = torch.cuda.is_available()
        if cuda:
            torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
        self.device = torch.device("cuda" if cuda else "cpu")
        self.autocast = (
            (lambda: torch.autocast("cuda", dtype=torch.bfloat16))
            if cuda
            else contextlib.nullcontext
        )

        self.renderer = SparkPromptRenderer(self.init_dir / "chat_template.jinja", self.init_dir / "tokenizer.json")
        self.tok = self.renderer.tokenizer
        self.think_close = self.tok.token_to_id("</think>")
        self.breaks = {i for i in range(self.tok.get_vocab_size()) if "\n" in self.tok.decode([i], skip_special_tokens=False)}

        # Build trainable student + BF16 frozen reference/self-teacher + untied-aware SparkSampler.
        self.model, self.box, self.recipe = build_spark_model(
            self.init_dir, length=self.pack_length + 8, precision=precision, portable=portable, frozen_copy=False
        )
        self.ref_model, self.ref_box, _ = build_spark_model(
            self.init_dir, length=self.pack_length + 8, precision="bf16", portable=portable, frozen_copy=True
        )
        self.rollout_model, self.feedback_box, _ = build_spark_model(
            self.init_dir, length=self.pack_length + 8, precision="bf16", portable=portable, frozen_copy=True
        )
        assert_independent_models(student=self.model, reference=self.ref_model, rollout=self.rollout_model)
        ckpts = sorted(self.output.glob("ckpt-*.pt"),key=lambda p:p.stat().st_mtime_ns)
        if resume and not ckpts:
            raise ValueError('resume requested but no checkpoint exists')
        if weights_path and not Path(weights_path).is_file():
            raise FileNotFoundError(weights_path)
        load_src = ckpts[-1] if (resume and ckpts) else (Path(weights_path) if weights_path else None)
        self.fresh_parent=load_src is None
        if load_src is not None and load_src.is_file():
            payload = torch.load(load_src, map_location="cpu", mmap=True, weights_only=False)
            state_dict = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
            self.model.load_state_dict(state_dict, strict=True)

        from spark_cpt.train import build_optimizer
        self.opt = build_optimizer(
            self.model, SimpleNamespace(train_rows_from=0, peak_lr=self.lr_peak, weight_decay=0.0)
        )
        self.trained_params = [p for g in self.opt.param_groups for p in g["params"]]
        self.sampler = build_spark_sampler(self.rollout_model, eos_ids=(EOS_ID,), pad_id=PAD_ID)
        self._reference_versions = tuple(p._version for p in self.ref_model.parameters())

        self.state = {
            "step": 0,
            "retired": [],
            "cursor": 0,
            "baseline": None,
            "best": None,
            "lr_scale": 1.0,
            "strikes": 0,
            "restores": 0,
            "seconds": 0.0,
        }
        if resume and load_src is not None:
            assert_resume_contract(payload, self.contract)
            self.state = copy.deepcopy(payload['state'])
            restore_training_state(self.model, self.opt, payload, rank=self.dist.rank,
                                   world=self.dist.world, contract=self.contract)

        self.train_items = sorted(
            train_items,
            key=lambda it: hashlib.sha256(f"{self.seed}/{it['id']}".encode()).hexdigest(),
        )
        self.heldout_items = list(heldout_items)

    def _forward_hidden(self, batch, *, model=None, box=None) -> torch.Tensor:
        return forward_hidden(
            batch,
            model=model if model is not None else self.model,
            box=box if box is not None else self.box,
            device=self.device,
            autocast_ctx=self.autocast,
        )

    def _draw_prompts(self) -> list[dict]:
        retired = set(self.state["retired"])
        active = [it for it in self.train_items if it["id"] not in retired]
        if not active:
            return []
        cur = int(self.state["cursor"])
        chosen = []
        for off in range(self.prompts_per_rank):
            idx = ((cur + off) * self.dist.world + self.dist.rank) % len(active)
            chosen.append(active[idx])
        self.state["cursor"] = cur + self.prompts_per_rank
        if self.domain=='code':
            from spark_rl.code_curriculum import draw
            batch=draw(active,self.state.get('code_curriculum',{}),
                count=self.prompts_per_rank*self.dist.world,seed=self.seed,cursor=cur)
            return batch[self.dist.rank::self.dist.world]
        return chosen

    def _compute_logprobs_over_rows(self, rows: list[dict], *, use_ref: bool = False) -> None:
        m = self.ref_model if use_ref else self.model
        b = self.ref_box if use_ref else self.box
        out_w = output_weight_of(m)
        with torch.no_grad():
            for lo in range(0, len(rows), self.microbatch):
                batch = rows[lo:lo + self.microbatch]
                mask = torch.from_numpy(np.stack([r["mask"] for r in batch])).to(self.device)
                if not bool(mask.any()):
                    for r in batch:
                        r["ref_logp" if use_ref else "old_logp"] = np.zeros(self.pack_length, np.float32)
                    continue
                y = torch.from_numpy(np.stack([r["targets"] for r in batch])).to(self.device).clamp_min(0)
                hidden = self._forward_hidden(batch, model=m, box=b)
                lp = token_logprobs(hidden, out_w, y, mask).float()
                full = torch.zeros(mask.shape, device=self.device, dtype=torch.float32)
                full[mask] = lp
                for r, arr in zip(batch, full.cpu().numpy()):
                    if use_ref:
                        r["ref_logp"] = arr
                    else:
                        r["old_logp"] = arr
                        if "forced" in r and r["forced"].any():
                            r["sampler_logp"] = np.where(r["forced"], arr, r["sampler_logp"]).astype(np.float32)
                del hidden

    def _collect_single_turn(self, items: list[dict], step: int) -> tuple[list[dict], list[tuple[dict, list[int], list[int], str]], dict]:
        pids = [
            it.get("prompt_ids") or self.renderer.render_ids(it["messages"], tools=it.get("tools"), mode=it.get("mode", "low"))
            for it in items
        ]
        caps = [min(int(it["cap"]), self.pack_length - len(p) - 1) for it, p in zip(items, pids)]
        self.sampler.load_from(self.model)
        with rollout_attention():
            results = self.sampler.generate(
                pids,
                caps,
                group=self.group,
                temperature=1.0,
                seed=int(hashlib.sha256(f"{self.seed}/{step}/{self.dist.rank}".encode()).hexdigest()[:12], 16),
            )
        texts = [self.tok.decode(r["ids"][:-1] if r["finished"] else r["ids"], skip_special_tokens=False) for r in results]

        # Optional JET forced-close on truncated reasoning rollouts.
        variants = {}
        if self.spec.use_forced_close and self.think_close is not None:
            cuts = select_jet_cuts(
                items,
                results,
                think_close_id=self.think_close,
                break_ids=self.breaks,
                group=self.group,
                seed_str=f"{self.seed}/jet/{step}/{self.dist.rank}",
            )
            if cuts:
                with rollout_attention():
                    jet_res = self.sampler.generate(
                        [pids[i // self.group] + results[i]["ids"][:c] + [self.think_close] for i, c, _ in cuts],
                        [b for _, _, b in cuts],
                        group=1,
                        temperature=1.0,
                        seed=int(hashlib.sha256(f"{self.seed}/jet2/{step}/{self.dist.rank}".encode()).hexdigest()[:12], 16),
                    )
                for (i, c, _), ans in zip(cuts, jet_res):
                    orig = results[i]
                    res_v = {
                        "ids": orig["ids"][:c] + [self.think_close] + ans["ids"],
                        "logp": orig["logp"][:c] + [0.0] + ans["logp"],
                        "finished": ans["finished"],
                        "forced": c,
                    }
                    txt_v = self.tok.decode(res_v["ids"][:-1] if res_v["finished"] else res_v["ids"], skip_special_tokens=False)
                    variants[i] = (res_v, txt_v)

        flat_items = [it for it in items for _ in range(self.group)] + [items[i // self.group] for i in sorted(variants)]
        flat_texts = texts + [variants[i][1] for i in sorted(variants)]
        flat_fin = [bool(r["finished"]) for r in results] + [bool(variants[i][0]["finished"]) for i in sorted(variants)]
        from spark_rl.remote_verifier import collectively_verify
        v_res = collectively_verify(self.dist,lambda:verify_many(flat_items, flat_texts, flat_fin))

        extra_by_k = defaultdict(list)
        for (i, _), vr in zip(sorted(variants.items()), v_res[len(texts):]):
            extra_by_k[i // self.group].append((variants[i][0], vr))

        sequences = []
        sdpo_pairs = []
        retire = []
        adv_mode = "popo" if self.spec.use_popo else "grpo"
        correct_n, closed_n, total_n, tok_n = 0, 0, 0, 0
        code_signal = defaultdict(int)
        code_observations, repair_requests = [], []

        for k, item in enumerate(items):
            p_ids = pids[k]
            grp_res = results[k * self.group:(k + 1) * self.group]
            grp_vr = v_res[k * self.group:(k + 1) * self.group]
            extras = extra_by_k[k]
            all_res = grp_res + [e[0] for e in extras]
            all_vr = grp_vr + [e[1] for e in extras]
            toks = [len(r["ids"]) for r in all_res]
            rewards = shape_group_rewards(all_vr, toks, caps[k],
                                          length_weight=self.spec.length_weight,
                                          outcome_only=self.domain == 'code')
            adv, keep = group_advantages(rewards, len(rewards), mode=adv_mode)

            total_n += len(grp_res)
            correct_n += sum(int(vr.correct) for vr in grp_vr)
            closed_n += sum(int(vr.finished) for vr in grp_vr)
            tok_n += sum(len(r["ids"]) for r in grp_res)
            if all(vr.correct and vr.finished and not vr.looped for vr in grp_vr):
                retire.append(item["id"])

            if self.domain == 'code':
                from spark_rl.code_curriculum import repair_request
                code_observations.append(dict(id=item['id'],correct=sum(int(v.correct) for v in grp_vr),total=len(grp_vr)))
                signal = code_group_signal(all_vr)
                for key, value in signal.items():
                    code_signal[key] += value
                if not signal['learning_groups']:
                    if signal['all_wrong_groups']:
                        request=repair_request(item,texts[k*self.group],grp_vr[0].feedback,
                            step=step,finished=grp_res[0]['finished'])
                        if request is not None:repair_requests.append(request)
                    continue

            if self.sdpo_coef > 0:
                for r, vr in zip(grp_res, grp_vr):
                    if not vr.correct and vr.feedback and r["ids"] and len(sdpo_pairs) < 8:
                        sdpo_pairs.append((item, p_ids, r["ids"], vr.feedback))

            if not bool(keep[0]):
                continue
            for r, a_i in zip(all_res, adv.tolist()):
                if not r["ids"] or len(p_ids) + len(r["ids"]) - 1 > self.pack_length:
                    continue
                sequences.append(
                    {
                        "ids": p_ids + r["ids"],
                        "start": len(p_ids),
                        "advantage": a_i,
                        "sampler_logp": np.asarray(r["logp"], np.float32),
                        "forced": r.get("forced"),
                    }
                )
        metrics = {
            "retire": retire,
            "accuracy": correct_n / max(total_n, 1),
            "closed": closed_n / max(total_n, 1),
            "mean_tokens": tok_n / max(total_n, 1),
        }
        if self.domain == 'code':
            keys = sorted(code_signal)
            totals = self.dist.sum([float(code_signal[k]) for k in keys], self.device)
            metrics['code_signal'] = {k: int(v) for k, v in zip(keys, totals)}
            metrics['code_observations']=code_observations
            metrics['repair_requests']=repair_requests
        return sequences, sdpo_pairs, metrics

    def _collect_agentic(self, items: list[dict], step: int) -> tuple[list[dict], list[tuple[dict, list[int], list[int], str]], dict]:
        """Multi-turn agentic rollouts + ReTerm forks + GiGPO state grouping + SWE-Lego masking."""
        self.sampler.load_from(self.model)
        roll_count = 0

        def _gen(prompt_ids, cap):
            nonlocal roll_count
            roll_count += 1
            with rollout_attention():
                res = self.sampler.generate(
                    [prompt_ids],
                    [min(cap, max(128, self.pack_length - len(prompt_ids) - 1))],
                    group=1,
                    temperature=1.0,
                    seed=int(hashlib.sha256(f"{self.seed}/ag/{step}/{roll_count}/{self.dist.rank}".encode()).hexdigest()[:12], 16),
                )
            return res[0]

        sequences, sdpo_pairs, retire = [], [], []
        succ_n, total_n, tok_n = 0, 0, 0

        for item in items:
            eps = [
                run_agent_episode(
                    item,
                    render_prompt_fn=lambda msgs, tools: self.renderer.render_ids(msgs, tools=tools, mode=item.get("mode", "low")),
                    generate_fn=_gen,
                    decode_fn=lambda ids: self.tok.decode(ids, skip_special_tokens=False),
                    max_turns=int(item.get("max_turns", self.spec.max_turns)),
                    turn_cap=int(item.get("cap", 2048)),
                )
                for _ in range(self.group)
            ]
            total_n += len(eps)
            succ_n += sum(int(ep.success) for ep in eps)
            tok_n += sum(ep.total_generated_tokens for ep in eps)
            if all(ep.success for ep in eps):
                retire.append(item["id"])

            # ReTerm recovery forks on failed rollouts when at least one sibling or partial trace exists.
            forks = []
            for ep in eps:
                if not ep.success:
                    forks.extend(
                        fork_failed_episodes(
                            item,
                            ep,
                            render_prompt_fn=lambda msgs, tools: self.renderer.render_ids(msgs, tools=tools, mode=item.get("mode", "low")),
                            generate_fn=_gen,
                            decode_fn=lambda ids: self.tok.decode(ids, skip_special_tokens=False),
                            forks=1,
                            turn_cap=int(item.get("cap", 2048)),
                        )
                    )
            all_eps = eps + forks
            rewards = [ep.reward for ep in all_eps]
            if max(rewards) <= min(rewards):
                continue
            turn_adv_maps = gigpo_state_advantages(all_eps)
            for ep, adv_map in zip(all_eps, turn_adv_maps):
                for t in ep.turns:
                    if not t.response_ids:
                        continue
                    if t.error_feedback and self.sdpo_coef > 0 and len(sdpo_pairs) < 8:
                        sdpo_pairs.append(
                            ({"messages": [{"role": "user", "content": self.tok.decode(t.prompt_ids, skip_special_tokens=False)}], "tools": None, "mode": "off"}, t.prompt_ids, t.response_ids, t.error_feedback)
                        )
                    if not t.train_mask or len(t.prompt_ids) + len(t.response_ids) - 1 > self.pack_length:
                        continue
                    sequences.append(
                        {
                            "ids": t.prompt_ids + t.response_ids,
                            "start": len(t.prompt_ids),
                            "advantage": adv_map.get(t.turn_index, 0.0),
                            "sampler_logp": np.asarray(t.response_logp, np.float32),
                            "forced": None,
                        }
                    )
        return sequences, sdpo_pairs, {
            "retire": retire,
            "accuracy": succ_n / max(total_n, 1),
            "closed": 1.0,
            "mean_tokens": tok_n / max(total_n, 1),
        }

    def _apply_sdpo_gradients(self, sdpo_pairs: list[tuple[dict, list[int], list[int], str]]) -> tuple[float, int]:
        """Compute decoupled token-level SDPO reverse-KL loss on error feedback prompts."""
        s_rows, t_rows = [], []
        for item, orig_pids, resp_ids, feedback in sdpo_pairs:
            fb_msgs = build_sdpo_messages(item["messages"], feedback)
            fb_pids = self.renderer.render_ids(fb_msgs, tools=item.get("tools"), mode=item.get("mode", "low"))
            if len(fb_pids) + len(resp_ids) - 1 > self.pack_length or len(orig_pids) + len(resp_ids) - 1 > self.pack_length:
                continue
            s_rows.append({"ids": orig_pids + resp_ids, "start": len(orig_pids), "domain": self.domain})
            t_rows.append({"ids": fb_pids + resp_ids, "start": len(fb_pids), "domain": self.domain})
        if not s_rows:
            return 0.0, 0
        paired_packs = []
        total_tok_local = 0
        for s_item, t_item in zip(s_rows, t_rows):
            sp = pack_distill_sequences([s_item], self.pack_length, pad_id=PAD_ID)[0]
            tp = pack_distill_sequences([t_item], self.pack_length, pad_id=PAD_ID)[0]
            if int(sp["mask"].sum()) != int(tp["mask"].sum()) or int(sp["mask"].sum()) == 0:
                continue
            total_tok_local += int(sp["mask"].sum())
            paired_packs.append((sp, tp))
        if not paired_packs:
            return 0.0, 0

        # Refresh self-teacher once from current student for on-policy self-distillation.
        self.sampler.load_from(self.model)
        total_tok = float(self.dist.sum([float(total_tok_local)], self.device)[0])
        if total_tok == 0:
            return 0.0, 0

        s_out_w = output_weight_of(self.model)
        t_out_w = output_weight_of(self.rollout_model)
        kl_sum, tok_sum = 0.0, 0
        for s_row, t_row in paired_packs:
            s_mask = torch.from_numpy(s_row["mask"])[None].to(self.device)
            t_mask = torch.from_numpy(t_row["mask"])[None].to(self.device)
            targets = torch.from_numpy(s_row["targets"])[None].to(self.device).clamp_min(0)
            with torch.no_grad():
                t_hidden = self._forward_hidden([t_row], model=self.rollout_model, box=self.feedback_box)
            s_hidden = self._forward_hidden([s_row])
            loss, stats = sdpo_self_distill_loss(
                s_hidden,
                s_out_w,
                t_hidden,
                t_out_w,
                s_mask,
                t_mask,
                targets=targets,
                divergence="reverse_kl",
                normalizer=max(total_tok, 1.0),
            )
            (self.sdpo_coef * loss).backward()
            kl_sum += float(stats["sdpo_kl"]) * int(stats["tokens"])
            tok_sum += int(stats["tokens"])
            del s_hidden, t_hidden, loss
        return kl_sum / max(tok_sum, 1), tok_sum

    def step(self, step_idx: int) -> dict:
        items = self._draw_prompts()
        if not items:
            return {"step": step_idx, "done": True}

        if self.domain == "agentic_harness":
            sequences, sdpo_pairs, metrics = self._collect_agentic(items, step_idx)
        else:
            sequences, sdpo_pairs, metrics = self._collect_single_turn(items, step_idx)
            population=len(items)*self.group
            outcomes=self.dist.sum([metrics['accuracy']*population,metrics['closed']*population,population],self.device)
            metrics['accuracy']=outcomes[0]/max(outcomes[2],1.)
            metrics['closed']=outcomes[1]/max(outcomes[2],1.)

        if self.domain=='code':
            from spark_rl.code_curriculum import observe
            observations=[x for batch in self.dist.gather_objects(metrics.pop('code_observations',[])) for x in batch]
            observe(self.state.setdefault('code_curriculum',{}),observations)
            requests=metrics.pop('repair_requests',[])
            seen=self.state.setdefault('repair_requested',{})
            allowed={it['id'] for it in self.train_items}
            written=[]
            with (self.output/f'repair-requests-rank-{self.dist.rank}.jsonl').open('a') as stream:
                for request in requests:
                    key=request['item']['id']
                    if key not in allowed:raise RuntimeError('non-training task entered the repair queue')
                    if seen.get(key,0)>=2:continue
                    stream.write(json.dumps(request,ensure_ascii=False)+'\n');written.append(key)
                stream.flush();os.fsync(stream.fileno())
            for batch in self.dist.gather_objects(written):
                for key in batch:seen[key]=seen.get(key,0)+1

        if tuple(p._version for p in self.ref_model.parameters()) != self._reference_versions:
            raise RuntimeError('immutable reference model was modified')

        rows = pack(sequences, self.pack_length) if sequences else []
        total_tok = float(self.dist.sum([float(sum(r["mask"].sum() for r in rows))], self.device)[0])
        sdpo_kl, sdpo_toks = 0.0, 0
        if total_tok == 0 and not (self.sdpo_coef > 0 and sdpo_pairs):
            for ids in self.dist.gather_objects(metrics["retire"]):
                self.state["retired"].extend(ids)
            return {"step": step_idx, "skipped": True, **metrics}

        if rows:
            self._compute_logprobs_over_rows(rows, use_ref=False)
            if self.spec.use_rlsd or self.kl_coef > 0:
                self._compute_logprobs_over_rows(rows, use_ref=True)

        lr = self.lr_peak * min(1.0, (step_idx + 1) / 10.0) * float(self.state["lr_scale"])
        for g in self.opt.param_groups:
            g["lr"] = lr
        self.model.zero_grad(set_to_none=False)
        for p in self.trained_params:
            if p.grad is None:
                p.grad = torch.zeros_like(p)

        out_w = output_weight_of(self.model)
        gspo_stats = defaultdict(float)
        for lo in range(0, len(rows), self.microbatch):
            batch = rows[lo:lo + self.microbatch]
            mask = torch.from_numpy(np.stack([r["mask"] for r in batch])).to(self.device)
            if not bool(mask.any()):
                continue
            y = torch.from_numpy(np.stack([r["targets"] for r in batch])).to(self.device).clamp_min(0)
            segs = torch.from_numpy(np.stack([r["segments"] for r in batch])).to(self.device)
            old = torch.from_numpy(np.stack([r["old_logp"] for r in batch])).to(self.device)
            samp = torch.from_numpy(np.stack([r["sampler_logp"] for r in batch])).to(self.device)
            adv = torch.from_numpy(np.stack([r["advantage"] for r in batch])).to(self.device)
            ref = torch.from_numpy(np.stack([r["ref_logp"] for r in batch])).to(self.device) if (self.spec.use_rlsd or self.kl_coef > 0) else None

            if self.spec.use_rlsd and ref is not None:
                adv = rlsd_token_advantages(adv, old, ref, mask, alpha=self.rlsd_alpha)

            hidden = self._forward_hidden(batch)
            loss, s = gspo_sequence_loss(
                hidden,
                out_w,
                y,
                segs,
                mask,
                old,
                adv,
                sampler_logp=samp,
                ref_logp=ref if self.kl_coef > 0 else None,
                kl_coef=self.kl_coef,
                cispo=self.cispo,
                normalizer=max(total_tok, 1.0),
            )
            loss.backward()
            nt = float(s["tokens"])
            gspo_stats["tokens"] += nt
            gspo_stats["clip"] += float(s["clip_fraction"]) * nt
            gspo_stats["ratio"] += float(s["mean_seq_ratio"]) * nt
            del hidden, loss

        if self.sdpo_coef > 0 and sdpo_pairs:
            sdpo_kl, sdpo_toks = self._apply_sdpo_gradients(sdpo_pairs)

        self.dist.grads(self.trained_params)
        grad_norm = torch.nn.utils.clip_grad_norm_(self.trained_params, 1.0, foreach=True)
        if not torch.isfinite(grad_norm):
            raise RuntimeError(f"Non-finite gradient norm at specialist {self.domain} step {step_idx}")
        if hasattr(self.model, "clear_fp8_weight_cache"):
            self.model.clear_fp8_weight_cache()
        self.opt.step()
        if hasattr(self.model, "clear_fp8_weight_cache"):
            self.model.clear_fp8_weight_cache()

        for ids in self.dist.gather_objects(metrics["retire"]):
            self.state["retired"].extend(ids)
        self.state["step"] = step_idx + 1
        global_stats=self.dist.sum([gspo_stats['tokens'],gspo_stats['clip'],sdpo_toks],self.device)
        return {
            "step": step_idx + 1,
            "domain": self.domain,
            "accuracy": round(metrics["accuracy"], 4),
            "closed": round(metrics["closed"], 4),
            "tokens": int(global_stats[0]),
            "sdpo_tokens": int(global_stats[2]),
            "sdpo_kl": round(sdpo_kl, 4),
            "clip_fraction": round(global_stats[1] / max(global_stats[0], 1.0), 4),
            "grad_norm": round(float(grad_norm), 4),
            **({'code_signal': metrics['code_signal']} if 'code_signal' in metrics else {}),
        }

    def save_step(self, name: str) -> Path:
        path = self.output / name
        rng_by_rank = self.dist.gather_objects(capture_rng())
        def write():
            atomic_save(
                path,
                {
                    "model": {k: v.detach().cpu() for k, v in self.model.state_dict().items()},
                    "optimizer": self.opt.state_dict(),
                    "state": self.state,
                    "contract": self.contract,
                    "checkpoint_format": "spark_rl_exact_v2",
                    "rng_by_rank": rng_by_rank,
                    "world_size": self.dist.world,
                },
            )
            (self.output / "state.json").write_text(json.dumps(self.state, indent=2) + "\n", encoding="utf-8")
            prune_checkpoints(
                self.output,
                pattern="ckpt-step-*.pt",
                keep_last=self.keep_last,
                pinned=[self.output / "ckpt-best.pt"],
            )
        rank_zero_io(self.dist,write)
        return path

    def evaluate(self, *args, **kwargs):
        from spark_rl.remote_verifier import ScoringUnavailable
        try:return evaluate_heldout_pools(*args, **kwargs)
        except ScoringUnavailable:
            # Evaluation happens after optimizer updates too. Preserve those
            # updates before the supervisor performs a bounded healthy resume.
            self.save_step(f"ckpt-step-{self.state['step']:05d}.pt")
            raise

    def run(self) -> dict:
        signal.signal(signal.SIGTERM, _handle_signal)
        signal.signal(signal.SIGINT, _handle_signal)
        t_start = time.time()
        deadline = min(t_start + self.hours * 3600.0,self.absolute_deadline or float('inf'))
        history = []
        consecutive_skips = 0

        if self.state["baseline"] is None:
            # Always compare against the pinned released parent, including warm starts.
            self.sampler.load_from(self.ref_model)
            with rollout_attention():
                base_rep = self.evaluate(
                    {self.domain: self.heldout_items}, render_prompt_fn=self.renderer.render_ids,
                    sampler=self.sampler, tokenizer=self.tok, dist=self.dist,
                    records_path=self.output/'evaluations'/'parent',checkpoint=self.contract)
            self.state["baseline"] = base_rep
            self.sampler.load_from(self.model)
            parent_state=self.ref_model.state_dict()
            exact_parent=self.fresh_parent and all(torch.equal(v.to(dtype=parent_state[k].dtype),parent_state[k]) for k,v in self.model.state_dict().items())
            if exact_parent:initial=base_rep
            else:
                with rollout_attention():
                    initial = self.evaluate(
                        {self.domain: self.heldout_items}, render_prompt_fn=self.renderer.render_ids,
                        sampler=self.sampler, tokenizer=self.tok, dist=self.dist,
                        records_path=self.output/'evaluations'/'initial',checkpoint=self.contract)
            self.state["best"] = {"step": self.state["step"], "composite": initial["_composite"]}
            self.state['promotion'] = compare_against_baseline(base_rep,initial)
            self.save_step("ckpt-best.pt")
            self.save_step(f"ckpt-step-{self.state['step']:05d}.pt")

        while self.state["step"] < self.max_steps:
            if _should_stop(self.dist,deadline,self.output):
                break
            from spark_rl.remote_verifier import ScoringUnavailable
            cursor_before=self.state['cursor']
            try:info = self.step(self.state["step"])
            except ScoringUnavailable as error:
                self.state['cursor']=cursor_before
                self.state['scoring_pauses']=self.state.get('scoring_pauses',0)+1
                self.save_step(f"ckpt-step-{self.state['step']:05d}.pt")
                if self.dist.rank==0:print(json.dumps(dict(event='scoring_pause',step=self.state['step'],error=str(error),reward_applied=False)),flush=True)
                if self.state['scoring_pauses']>=6:raise
                time.sleep(30);continue
            history.append(info)
            if self.dist.rank == 0:
                print(json.dumps(info), flush=True)
            if info.get("done"):
                break
            if info.get('skipped'):
                consecutive_skips += 1
                if self.domain == 'code' and consecutive_skips >= 3:
                    self.save_step(f"ckpt-step-{self.state['step']:05d}.pt")
                    raise RuntimeError('No code outcome-learning signal in three bounded batches; verified bootstrap or teacher repair is required')
                # A skipped update must not trigger an evaluation/checkpoint
                # merely because the unchanged update counter is divisible.
                continue
            consecutive_skips = 0
            support=None
            if self.domain=='code':
                from spark_rl.code_curriculum import outcome_support_window
                support=outcome_support_window(history)
            repair_required=bool(support and support['repair_required'])
            if self.state["step"] % self.eval_every == 0 or repair_required:
                self.sampler.load_from(self.model)
                with rollout_attention():
                    rep = self.evaluate(
                        {self.domain: self.heldout_items},
                        render_prompt_fn=self.renderer.render_ids,
                        sampler=self.sampler,
                        tokenizer=self.tok,
                        dist=self.dist,
                        records_path=self.output/'evaluations'/f"step-{self.state['step']}-restore-{self.state['restores']}",
                        checkpoint={'step':self.state['step'],'contract':self.contract},
                    )
                gate = compare_against_baseline(self.state["baseline"], rep,purpose='regression')
                promotion = compare_against_baseline(self.state['baseline'],rep)
                if self.dist.rank == 0:
                    print(json.dumps({"eval_step": self.state["step"], "report": rep, "gate": gate,'promotion':promotion}), flush=True)
                if rep["_composite"] >= self.state["best"]["composite"] and gate["passed"]:
                    self.state["best"] = {"step": self.state["step"], "composite": rep["_composite"]}
                    self.state['promotion'] = promotion
                    self.state["strikes"] = 0
                    self.save_step("ckpt-best.pt")
                elif not gate["passed"]:
                    self.state["strikes"] += 1
                    if self.state["strikes"] >= 2:
                        if self.domain == 'code':
                            self.state['phase_ended_reason'] = 'two_failed_full_development_checks'
                            self.save_step(f"ckpt-step-{self.state['step']:05d}.pt")
                            break
                        restores=self.state['restores']+1
                        lr_scale=self.state['lr_scale']*.5
                        best = torch.load(self.output / "ckpt-best.pt", map_location="cpu", weights_only=False)
                        restore_training_state(self.model, self.opt, best, rank=self.dist.rank,
                                               world=self.dist.world, contract=self.contract)
                        self.state=copy.deepcopy(best['state'])
                        self.state.update(strikes=0,restores=restores,lr_scale=lr_scale)
                        if self.state["restores"] > 2:
                            break
                else:
                    self.state['strikes']=0
                self.save_step(f"ckpt-step-{self.state['step']:05d}.pt")
            elif self.state['step']%self.checkpoint_every==0:
                self.save_step(f"ckpt-step-{self.state['step']:05d}.pt")
            if repair_required:
                self.state['phase_ended_reason']='low_outcome_support_in_twenty_updates'
                self.state['outcome_support']=support
                self.save_step(f"ckpt-step-{self.state['step']:05d}.pt")
                break

        # Persist the final cursor/optimizer/RNG even on a requested stop between evaluations.
        self.save_step(f"ckpt-step-{self.state['step']:05d}.pt")
        best_ckpt = self.output / "ckpt-best.pt"
        if not best_ckpt.is_file():
            raise ValueError('best checkpoint missing; refusing an unqualified export')
        best = torch.load(best_ckpt, map_location="cpu", weights_only=False)
        assert_resume_contract(best,self.contract)
        self.model.load_state_dict(best["model"], strict=True)
        def export():
            export_hf_safetensors(
                self.model,
                self.init_dir,
                self.output / "best_hf_model",
                metadata={"domain": self.domain, "best": best['state']['best'],
                          'promotion':best['state'].get('promotion'), 'contract':self.contract,
                          'independent_final_qualification':'required'},
            )
        rank_zero_io(self.dist,export)
        return {"domain": self.domain, "best": self.state["best"], "best_ckpt": str(best_ckpt)}


def train_specialist(**kwargs) -> dict:
    train_path, heldout_path = kwargs.pop('train_path'), kwargs.pop('heldout_path')
    train_items, heldout_items = load_jsonl(train_path), load_jsonl(heldout_path)
    from spark_rl.data_admission import assert_training_data,assert_dataset_receipt
    assert_training_data(train_items, heldout_items, kwargs['domain'])
    receipt_sha=assert_dataset_receipt(train_path,heldout_path,kwargs['domain'])
    effective=inspect.signature(SpecialistTrainer.__init__).bind(None,train_items=train_items,
        heldout_items=heldout_items,**kwargs)
    effective.apply_defaults()
    recipe={k:v for k,v in effective.arguments.items() if k not in (
        'self','contract','train_items','heldout_items','init_dir','output_dir','weights_path','resume','hours','max_steps','deadline')}
    recipe['external_code_verifier_sha256']=os.environ.get('CI1_CODE_VERIFIER_SHA256') if kwargs['domain']=='code' else None
    kwargs['contract'] = bind_recipe(training_contract(kwargs['init_dir'],train_path,heldout_path),
        dict(recipe,dataset_receipt_sha256=receipt_sha),kwargs.get('weights_path'))
    if kwargs.get('resume'):
        candidates=sorted(Path(kwargs['output_dir']).glob('ckpt-*.pt'),key=lambda p:p.stat().st_mtime_ns)
        if not candidates:raise ValueError('resume requested but no checkpoint exists')
        payload=torch.load(candidates[-1],map_location='cpu',weights_only=False,mmap=True)
        assert_resume_contract(payload,kwargs['contract'])
        del payload
    if not kwargs.get('resume') and any(Path(kwargs['output_dir']).glob('ckpt-*.pt')):
        raise ValueError('new runs require an empty output directory; use resume only with an identical contract')
    trainer = SpecialistTrainer(train_items=train_items, heldout_items=heldout_items, **kwargs)
    try:
        return trainer.run()
    finally:
        if trainer.code_client is not None:
            trainer.code_client.http.close()


def run_mopd_consolidation(
    *,
    init_dir: str | Path,
    student_weights: str | Path | None,
    teacher_ckpts: dict[str, str | Path],
    data_root: str | Path,
    output_dir: str | Path,
    export_dir: str | Path,
    hours: float = 36.0,
    deadline: float | None = None,
    max_steps: int = 400,
    prompts_per_rank: int = 8,
    group_size: int = 2,
    lr: float = 1e-6,
    pack_length: int = 16384,
    microbatch: int = 2,
    oprd_weight: float = 0.0,
    kl_cap: float = 6.0,
    top_k: int = 0,
    resident_teachers: bool = True,
    parent_anchor_domains: tuple[str, ...] = (),
    retention_eval_root: str | Path | None = None,
    development_selection: bool = False,
    eval_every: int = 25,
    precision: str = "fp8",
    portable: bool = False,
    resume: bool = False,
) -> dict:
    """Consolidate all resident specialist RL teachers into one unified Spark release model."""
    # CPU-only preflight happens before allocating student/teacher GPU models.
    init_p,out,root=Path(init_dir),Path(output_dir),Path(data_root)
    if deadline is not None and (not math.isfinite(deadline) or deadline<=time.time()):
        raise ValueError('future finite consolidation deadline required')
    if not teacher_ckpts:raise ValueError('no specialist teachers supplied')
    buckets={'agentic' if d in ('tool_calling','agentic_harness','long_context') else d for d in teacher_ckpts}
    if buckets!={'math','code','science','agentic','indic_if'}:
        raise ValueError('the approved five-way allocation requires qualified teachers for all five buckets')
    if not resume and out.exists() and any(out.iterdir()):
        raise ValueError('consolidation requires a new output directory or explicit exact resume')
    if student_weights and not Path(student_weights).is_file():raise FileNotFoundError(student_weights)
    from spark_rl.teacher_admission import require_teacher_admission
    from spark_rl.data_admission import assert_training_data,assert_dataset_receipt
    parent_sha=file_sha256(init_p/'model.safetensors')
    anchors=set(parent_anchor_domains)
    if not anchors.issubset(teacher_ckpts):raise ValueError('parent anchor has no matching domain pool')
    if anchors==set(teacher_ckpts):raise ValueError('MOPD requires at least one independently improved specialist')
    for d in anchors:
        if Path(teacher_ckpts[d]).resolve()!=(init_p/'model.safetensors').resolve():
            raise ValueError('parent anchors must load the selected initialization safetensors')
    teacher_admissions={d:require_teacher_admission(p,d,allow_parent_anchor=d in anchors) for d,p in teacher_ckpts.items()}
    if any((d in anchors)!=(r.get('schema')=='spark_parent_retention_anchor_v1') for d,r in teacher_admissions.items()):
        raise ValueError('teacher improvement and parent-retention roles must be explicit')
    if any(r.get('parent_model_sha256')!=parent_sha for r in teacher_admissions.values()):
        raise ValueError('specialist qualification is not against the selected released parent')
    pools,heldout={},{}
    for domain in teacher_ckpts:
        assert_dataset_receipt(root/domain/'train.jsonl',root/domain/'heldout.jsonl',domain,
            purpose='retention' if domain in anchors else 'learning')
        pools[domain]=load_jsonl(root/domain/'train.jsonl')
        heldout[domain]=load_jsonl(root/domain/'heldout.jsonl')
        receipt=teacher_admissions[domain]
        if receipt.get('train_sha256')!=file_sha256(root/domain/'train.jsonl') or receipt.get('development_sha256')!=file_sha256(root/domain/'heldout.jsonl'):
            raise ValueError('specialist qualification dataset lineage mismatch')
    mopd_pool_path=root/'mopd_pool.jsonl'
    if mopd_pool_path.is_file():
        for row in load_jsonl(mopd_pool_path):
            if row.get('domain') in pools:pools[row['domain']].append(row)
    for domain in pools:
        unique={}
        for row in pools[domain]:
            if row['id'] in unique and unique[row['id']]!=row:
                raise ValueError('conflicting consolidation records with the same ID')
            unique[row['id']]=row
        pools[domain]=list(unique.values())
        assert_training_data(pools[domain],heldout[domain],domain)
    retention_files={}
    if retention_eval_root:
        from spark_rl.data_admission import prompt_fingerprint
        training_prompts={prompt_fingerprint(r) for rows in pools.values() for r in rows}
        training_families={str(r.get('family') or r['id']) for rows in pools.values() for r in rows}
        for p in sorted(Path(retention_eval_root).glob('*/heldout.jsonl')):
            domain=p.parent.name;rows=load_jsonl(p)
            if domain in heldout or len({r.get('family') or r['id'] for r in rows})<20:
                raise ValueError('additional retention development population is empty, too small or duplicated')
            if any(prompt_fingerprint(r) in training_prompts or str(r.get('family') or r['id']) in training_families for r in rows):
                raise ValueError('retention development tasks overlap training')
            heldout[domain]=rows;retention_files[str(p)]=file_sha256(p)
    if 'code' in pools:
        # MOPD uses the same trusted verifier as specialist RL. Never fall back
        # to executing sampled programs inside the trainer.
        from spark_rl.remote_verifier import install_from_environment
        install_from_environment()
    first=sorted(pools)[0]
    contract=training_contract(init_p,root/first/'train.jsonl',root/first/'heldout.jsonl')
    contract['datasets']={d:{s:file_sha256(root/d/(s+'.jsonl')) for s in ('train','heldout')} for d in pools}
    contract['teachers']={d:file_sha256(p) for d,p in teacher_ckpts.items()}
    contract['admissions']=teacher_admissions
    contract['retention_evaluations']=retention_files
    contract['mopd_pool']=file_sha256(mopd_pool_path) if mopd_pool_path.is_file() else None
    contract=bind_recipe(contract,dict(prompts_per_rank=prompts_per_rank,group_size=group_size,lr=lr,
        pack_length=pack_length,microbatch=microbatch,oprd_weight=oprd_weight,top_k=top_k,kl_cap=kl_cap,
        resident_teachers=resident_teachers,parent_anchor_domains=sorted(anchors),development_selection=development_selection,
        eval_every=eval_every,precision=precision,portable=portable),student_weights)
    if resume:
        payload=torch.load(out/'ckpt-latest.pt',map_location='cpu',weights_only=False,mmap=True)
        assert_resume_contract(payload,contract)
        del payload
    dist = Dist()
    cuda = torch.cuda.is_available()
    if cuda:
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    device = torch.device("cuda" if cuda else "cpu")
    autocast = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if cuda else contextlib.nullcontext
    init_p = Path(init_dir)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    renderer = SparkPromptRenderer(init_p / "chat_template.jinja", init_p / "tokenizer.json")

    student, s_box, _ = build_spark_model(init_p, length=pack_length + 8, precision=precision, portable=portable, frozen_copy=False)
    if student_weights and Path(student_weights).is_file():
        pl = torch.load(student_weights, map_location="cpu", mmap=True, weights_only=False)
        student.load_state_dict(pl["model"] if "model" in pl else pl, strict=True)

    sampler_shell, _, _ = build_spark_model(init_p, length=pack_length + 8, precision="bf16", portable=portable, frozen_copy=True)
    sampler = build_spark_sampler(sampler_shell, eos_ids=(EOS_ID,), pad_id=PAD_ID)

    teacher_boxes: dict[int, list] = {}

    def _build_teacher(_path):
        tm, tb, _ = build_spark_model(init_p, length=pack_length + 8, precision="bf16", portable=portable, frozen_copy=True)
        teacher_boxes[id(tm)] = tb
        return tm

    resident_map, cpu_bank, cpu_shell = load_teacher_models(
        teacher_ckpts, build_teacher_fn=_build_teacher, device=device, resident_on_device=resident_teachers,
        parent_anchor_domains=tuple(sorted(anchors))
    )
    from spark_cpt.train import build_optimizer
    opt = build_optimizer(student, SimpleNamespace(train_rows_from=0, peak_lr=lr, weight_decay=0.0))

    def _fwd(batch, *, model):
        box = s_box if model is student else teacher_boxes[id(model)]
        return forward_hidden(batch, model=model, box=box, device=device, autocast_ctx=autocast)

    consolidator = MopdConsolidator(
        student=student,
        teacher_models=resident_map,
        teacher_bank=cpu_bank,
        teacher_shell=cpu_shell,
        sampler=sampler,
        tokenizer=renderer.tokenizer,
        optimizer=opt,
        dist=dist,
        device=device,
        pack_length=pack_length,
        microbatch=microbatch,
        oprd_weight=oprd_weight,
        top_k=top_k,
        kl_cap=kl_cap,
        forward_hidden_fn=_fwd,
        render_prompt_fn=renderer.render_ids,
    )

    best_path = out / "ckpt-best.pt"
    latest_path=out/'ckpt-latest.pt'
    def save_latest(state):
        state['domain_cursors']=dict(consolidator.domain_cursors)
        state['domain_tokens']=dict(consolidator.domain_tokens)
        rng=dist.gather_objects(capture_rng())
        def write():
            atomic_save(latest_path,dict(model={k:v.detach().cpu() for k,v in student.state_dict().items()},
                optimizer=opt.state_dict(),state=state,contract=contract,world_size=dist.world,rng_by_rank=rng,
                checkpoint_format='spark_rl_exact_v2'))
        rank_zero_io(dist,write)
    if resume:
        if not latest_path.is_file() or not best_path.is_file():raise ValueError('consolidation recovery checkpoints missing')
        payload=torch.load(latest_path,map_location='cpu',weights_only=False,mmap=True)
        restore_training_state(student,opt,payload,rank=dist.rank,world=dist.world,contract=contract)
        state=copy.deepcopy(payload['state'])
        consolidator.domain_cursors=dict(state['domain_cursors'])
        consolidator.domain_tokens=dict(state['domain_tokens'])
        base_rep,best_comp=state['baseline'],state['best_composite']
    else:
        # sampler_shell still contains the immutable released parent.
        with rollout_attention():
            base_rep = evaluate_heldout_pools(
                heldout,render_prompt_fn=renderer.render_ids,sampler=sampler,tokenizer=renderer.tokenizer,dist=dist,
                records_path=out/'evaluations'/'parent',checkpoint={'sha256':parent_sha})
        best_comp=base_rep['_composite']
        state=dict(step=0,baseline=base_rep,best_composite=best_comp,promotion=None)
        rank_zero_io(dist,lambda:atomic_save(best_path,dict(
            model={k:v.detach().cpu() for k,v in sampler_shell.state_dict().items()},
            contract=contract,kind='released_parent_fallback')))
        # A code-specialized warm start may already outperform the parent.
        # Preserve it only when it passes the same promotion gate, and require
        # consolidation to retain its domain gains as well as the parent.
        sampler.load_from(student)
        with rollout_attention():
            initial_rep = evaluate_heldout_pools(
                heldout,render_prompt_fn=renderer.render_ids,sampler=sampler,tokenizer=renderer.tokenizer,dist=dist,
                records_path=out/'evaluations'/'initial',checkpoint={'sha256':contract.get('warm_start_sha256') or parent_sha})
        state['initial_report']=initial_rep
        initial_gate=compare_against_baseline(base_rep,initial_rep)
        initial_selection=compare_against_baseline(base_rep,initial_rep,purpose='regression') if development_selection else initial_gate
        if initial_selection['passed']:
            best_comp=initial_rep['_composite']
            state.update(best_composite=best_comp,promotion=initial_gate)
            rank_zero_io(dist,lambda:atomic_save(best_path,dict(
                model={k:v.detach().cpu() for k,v in student.state_dict().items()},
                contract=contract,promotion=initial_gate,step=0)))
        save_latest(state)

    signal.signal(signal.SIGTERM,_handle_signal)
    signal.signal(signal.SIGINT,_handle_signal)
    deadline = min(time.time() + hours * 3600.0,deadline or float('inf'))
    for step in range(state['step'],max_steps):
        if _should_stop(dist,deadline,out):
            break
        metrics = consolidator.step(pools, step=step, prompts_per_rank=prompts_per_rank, group=group_size, lr=1.0)
        state['step']=step+1
        if dist.rank == 0:
            print(json.dumps(metrics), flush=True)
        if (step + 1) % eval_every == 0:
            sampler.load_from(student)
            with rollout_attention():
                rep = evaluate_heldout_pools(
                    heldout, render_prompt_fn=renderer.render_ids, sampler=sampler, tokenizer=renderer.tokenizer, dist=dist,
                    records_path=out/'evaluations'/f'step-{step+1}',checkpoint={'step':step+1}
                )
            gate = compare_against_baseline(base_rep, rep)
            selection_gate=compare_against_baseline(base_rep,rep,purpose='regression') if development_selection else gate
            warm_start_gate = compare_against_baseline(state.get('initial_report',base_rep),rep,purpose='regression')
            if dist.rank == 0:
                print(json.dumps({"mopd_eval": step + 1, "report": rep, "gate": gate,
                                  'warm_start_gate':warm_start_gate}), flush=True)
            if rep["_composite"] > best_comp and selection_gate['passed'] and warm_start_gate['passed']:
                best_comp = rep["_composite"]
                state.update(best_composite=best_comp,promotion=gate)
                rank_zero_io(dist,lambda:atomic_save(best_path,dict(
                    model={k:v.detach().cpu() for k,v in student.state_dict().items()},
                    contract=contract,promotion=gate,step=step+1)))
            dist.barrier()
            save_latest(state)

    save_latest(state)
    if best_path.is_file():
        best = torch.load(best_path, map_location="cpu", weights_only=False)
        student.load_state_dict(best["model"], strict=True)
    def export():
        export_hf_safetensors(student, init_p, export_dir, metadata={"teachers": sorted(teacher_ckpts), 'parent_retention_anchors':sorted(anchors), "oprd_weight": oprd_weight, "best_composite": best_comp,
            'development_selection_only':development_selection,'release_admission':False,
            'contract':contract,'promotion':state['promotion'],'domain_tokens':state['domain_tokens'],
            'independent_final_qualification':'required'})
    rank_zero_io(dist,export)
    return {"export_dir": str(export_dir), "best_composite": best_comp, "resident_teachers": resident_teachers, "oprd_weight": oprd_weight}


def run_eval_gate(
    *,
    init_dir: str | Path,
    weights_path: str | Path | None,
    data_root: str | Path,
    baseline_report_path: str | Path | None,
    output_path: str | Path,
    portable: bool = False,
    precision: str = "bf16",
) -> dict:
    for path in (weights_path,baseline_report_path):
        if path and not Path(path).is_file():raise FileNotFoundError(path)
    if Path(output_path).exists():raise ValueError('evaluation report output must be new')
    dist = Dist()
    cuda = torch.cuda.is_available()
    if cuda:
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    init_p = Path(init_dir)
    renderer = SparkPromptRenderer(init_p / "chat_template.jinja", init_p / "tokenizer.json")
    heldout = {}
    for d in sorted(Path(data_root).iterdir()):
        hp = d / "heldout.jsonl"
        if d.is_dir() and hp.is_file():
            heldout[d.name] = load_jsonl(hp)
    if not heldout or any(not rows for rows in heldout.values()):raise ValueError('nonempty evaluation domains required')
    if 'code' in heldout:
        from spark_rl.remote_verifier import install_from_environment
        install_from_environment()
    length=16384
    for domain,rows in heldout.items():
        for row in rows:
            if row['cap']<=0:raise ValueError('evaluation response cap must be positive')
            if domain!='agentic_harness':
                row['prompt_ids']=row.get('prompt_ids') or renderer.render_ids(row['messages'],tools=row.get('tools'),mode=row.get('mode','low'))
                length=max(length,len(row['prompt_ids'])+int(row['cap'])+8)
    model, _, _ = build_spark_model(init_p, length=length, precision=precision, portable=portable, frozen_copy=True)
    if weights_path:
        pl = torch.load(weights_path, map_location="cpu", weights_only=False)
        model.load_state_dict(pl["model"] if "model" in pl else pl, strict=True)
    sampler = build_spark_sampler(model, eos_ids=(EOS_ID,), pad_id=PAD_ID)
    with rollout_attention():
        report = evaluate_heldout_pools(
            heldout, render_prompt_fn=renderer.render_ids, sampler=sampler, tokenizer=renderer.tokenizer, dist=dist,
            records_path=Path(output_path).with_suffix('.records'),
            checkpoint={'sha256':file_sha256(weights_path or init_p/'model.safetensors')}
        )
    out = {"report": report}
    if baseline_report_path and Path(baseline_report_path).is_file():
        baseline=json.loads(Path(baseline_report_path).read_text(encoding='utf-8'))
        out["gate"] = compare_against_baseline(baseline.get('report',baseline),report)
    def write_report():
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        Path(output_path).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    rank_zero_io(dist,write_report)
    return out
