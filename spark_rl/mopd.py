"""Multi-domain on-policy distillation using the upstream TRL vocabulary loss.

By default, all specialist BF16 teachers (~3.1 GiB each) stay resident directly
in GPU VRAM simultaneously (~22 GiB total even for all 7 specialists on 192 GiB
MI300X -> zero PCIe swap overhead), and OPRD hidden-state alignment is OFF by
default (`oprd_weight=0.0`) so independently diverged RL specialists do not clash
on internal residual-stream representations.
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
from pathlib import Path
import random
import time

import numpy as np
import torch

from spark_rl.agent_env import run_agent_episode
from spark_rl.harness import verify_many
from spark_rl.losses import mopd_consolidation_loss, output_weight_of
from spark_rl.sampler import rollout_attention
from spark_rl.specialists import mopd_sampling_weights


def response_budget(prompt_ids, requested, pack_length):
    """Fit a sampled response without modifying its prompt or sampled tokens."""
    if not prompt_ids or type(requested) is not int or requested < 1:
        raise ValueError('nonempty prompt and positive integer response budget required')
    room = pack_length + 1 - len(prompt_ids)
    if room < 1:
        raise ValueError('MOPD prompt leaves no response capacity; quarantine the input')
    return min(requested, room)


def load_teacher_models(
    teacher_ckpts: dict[str, str | Path],
    *,
    build_teacher_fn,
    device: torch.device,
    resident_on_device: bool = True,
    require_admission: bool = True,
    parent_anchor_domains: tuple[str, ...] = (),
) -> tuple[dict[str, torch.nn.Module] | None, dict[str, dict] | None, torch.nn.Module | None]:
    """Load specialist teachers either resident on GPU (default) or in CPU host RAM."""
    admissions={}
    if require_admission:
        from spark_rl.teacher_admission import require_teacher_admission
        for domain,path in teacher_ckpts.items():
            admissions[domain]=require_teacher_admission(path,domain,allow_parent_anchor=domain in parent_anchor_domains)
    if parent_anchor_domains and (not require_admission or not resident_on_device):
        raise ValueError('parent anchors require certified resident loading')
    if resident_on_device:
        models: dict[str, torch.nn.Module] = {}
        anchor_cache={}
        for domain, path in sorted(teacher_ckpts.items()):
            p = Path(path)
            if not p.exists():
                raise FileNotFoundError(f"Missing specialist teacher checkpoint for {domain}: {p}")
            anchor=admissions.get(domain,{}).get('schema')=='spark_parent_retention_anchor_v1'
            if anchor and admissions[domain]['checkpoint_sha256'] in anchor_cache:
                models[domain]=anchor_cache[admissions[domain]['checkpoint_sha256']]
                continue
            model = build_teacher_fn(p)
            if not anchor:
                payload = torch.load(p, map_location="cpu", mmap=True, weights_only=False)
                raw = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
                model.load_state_dict(raw, strict=True)
            model.to(device=device, dtype=torch.bfloat16 if device.type == "cuda" else torch.float32)
            model.eval().requires_grad_(False)
            models[domain] = model
            if anchor:anchor_cache[admissions[domain]['checkpoint_sha256']]=model
        return models, None, None

    bank: dict[str, dict] = {}
    first_path = None
    for domain, path in sorted(teacher_ckpts.items()):
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Missing specialist teacher checkpoint for {domain}: {p}")
        first_path = first_path or p
        payload = torch.load(p, map_location="cpu", mmap=True, weights_only=False)
        raw = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
        bank[domain] = {
            k: (v.to(torch.bfloat16) if torch.is_tensor(v) and v.is_floating_point() else v)
            for k, v in raw.items()
        }
    shell = build_teacher_fn(first_path).eval().requires_grad_(False)
    return None, bank, shell


def pack_distill_sequences(sequences: list[dict], pack_length: int, *, pad_id: int = 2) -> list[dict]:
    """First-fit-decreasing packer keeping `(inputs, targets, positions, segments, mask, domain)`."""
    if not sequences:
        return []
    if len({s['domain'] for s in sequences}) != 1:
        raise ValueError('one MOPD pack may only contain a single teacher domain')
    if any(not 1 <= s['start'] < len(s['ids']) for s in sequences):
        raise ValueError('MOPD response masks must start after a prompt and contain targets')
    order = sorted(range(len(sequences)), key=lambda i: -len(sequences[i]["ids"]))
    bins, room = [], []
    for i in order:
        need = len(sequences[i]["ids"]) - 1
        if need > pack_length:
            raise ValueError(f"Sequence of length {need + 1} exceeds pack_length={pack_length}")
        for b, free in enumerate(room):
            if free >= need:
                bins[b].append(i)
                room[b] -= need
                break
        else:
            bins.append([i])
            room.append(pack_length - need)

    rows = []
    for members in bins:
        row = {
            "inputs": np.full(pack_length, pad_id, np.int64),
            "targets": np.full(pack_length, -100, np.int64),
            "positions": np.zeros(pack_length, np.int64),
            "segments": np.full(pack_length, -1, np.int64),
            "mask": np.zeros(pack_length, bool),
            "domain": str(sequences[members[0]]["domain"]),
            "members": members,
        }
        at = 0
        for seg_idx, idx in enumerate(members):
            s = sequences[idx]
            ids = np.asarray(s["ids"], np.int64)
            n = len(ids) - 1
            row["inputs"][at:at + n] = ids[:-1]
            row["targets"][at:at + n] = ids[1:]
            row["positions"][at:at + n] = np.arange(n)
            row["segments"][at:at + n] = seg_idx
            lo = at + s["start"] - 1
            row["mask"][lo:at + n] = True
            at += n
        rows.append(row)
    return rows


class MopdConsolidator:
    """Distill independently qualified specialist models into a shared Spark student."""

    def __init__(
        self,
        *,
        student,
        teacher_models: dict[str, torch.nn.Module] | None = None,
        teacher_bank: dict[str, dict] | None = None,
        teacher_shell: torch.nn.Module | None = None,
        sampler,
        tokenizer,
        optimizer,
        dist,
        device: torch.device,
        pack_length: int = 16384,
        microbatch: int = 2,
        logits_kl_weight: float = 1.0,
        oprd_weight: float = 0.0,
        top_k: int = 0,
        kl_cap: float = 6.0,
        divergence: str = "reverse_kl",
        grad_clip: float = 1.0,
        forward_hidden_fn=None,
        render_prompt_fn=None,
        seed: str = "spark-mopd-v1",
    ):
        if not teacher_models and not (teacher_bank and teacher_shell is not None):
            raise ValueError("Provide either VRAM-resident `teacher_models` or CPU `teacher_bank` + `teacher_shell`.")
        self.student = student
        self.teacher_models = teacher_models or {}
        self.teacher_bank = teacher_bank or {}
        self.teacher_shell = teacher_shell
        from spark_cpt.model_contract import assert_independent_models
        for teacher in list(self.teacher_models.values()) + ([teacher_shell] if teacher_shell is not None else []):
            assert_independent_models(student=student, reference=teacher)
            if any(p.requires_grad for p in teacher.parameters()):
                raise ValueError('MOPD teachers must be frozen')
        self.sampler = sampler
        self.tok = tokenizer
        self.opt = optimizer
        self.dist = dist
        self.device = device
        self.pack_length = pack_length
        self.microbatch = microbatch
        self.logits_kl_weight = logits_kl_weight
        self.oprd_weight = oprd_weight
        self.top_k = top_k
        self.kl_cap = kl_cap
        self.divergence = divergence
        self.grad_clip = grad_clip
        self.forward_hidden = forward_hidden_fn
        self.render_prompt = render_prompt_fn
        self.seed = seed
        self._active_shell_domain: str | None = None
        self.domain_cursors: dict[str,int] = {}
        self.domain_tokens: dict[str,int] = {}
        self._epoch_orders: dict[tuple[str,int],list[dict]] = {}
        self.trained_params = [p for g in optimizer.param_groups for p in g["params"]]
        domains = list(self.teacher_models.keys()) if self.teacher_models else list(self.teacher_bank.keys())
        self.weights = mopd_sampling_weights(domains)

    def _teacher_for(self, domain: str) -> torch.nn.Module:
        if domain in self.teacher_models:
            return self.teacher_models[domain]
        if self._active_shell_domain != domain:
            self.teacher_shell.load_state_dict(self.teacher_bank[domain], strict=True)
            self.teacher_shell.eval().requires_grad_(False)
            self._active_shell_domain = domain
        return self.teacher_shell

    def draw_domain_batch(self, pools: dict[str, list[dict]], *, step: int, prompts_per_rank: int) -> tuple[str, list[dict]]:
        known = set(self.teacher_models) if self.teacher_models else set(self.teacher_bank)
        domains = sorted(d for d in known if pools.get(d))
        if not domains:
            raise ValueError("No domains have matching non-empty prompt pools and teacher checkpoints.")
        # Balance actual trained response tokens, rather than step counts: code
        # and long agent turns would otherwise overwhelm short-answer buckets.
        domain=min(domains,key=lambda d:self.domain_tokens.get(d,0)/self.weights[d])
        items = pools[domain]
        cursor=self.domain_cursors.get(domain,0)
        chosen=[]
        for i in range(prompts_per_rank):
            position=cursor+i*self.dist.world+self.dist.rank
            epoch,offset=divmod(position,len(items))
            key=(domain,epoch)
            if key not in self._epoch_orders:
                order=sorted(items,key=lambda r:r['id'])
                random.Random(f'{self.seed}/pool/{domain}/{epoch}').shuffle(order)
                self._epoch_orders[key]=order
            chosen.append(self._epoch_orders[key][offset])
        self.domain_cursors[domain]=cursor+prompts_per_rank*self.dist.world
        self._epoch_orders={k:v for k,v in self._epoch_orders.items()
                            if k[0]!=domain or k[1]>=cursor//len(items)}
        return domain, chosen

    def _rollout_agentic_turns(self, items: list[dict], *, group: int, temperature: float, step: int) -> tuple[list[dict], float]:
        seqs: list[dict] = []
        successes, total = 0, 0
        self.sampler.load_from(self.student)

        def _gen(prompt_ids, cap):
            nonlocal step
            cap = response_budget(prompt_ids, cap, self.pack_length)
            with rollout_attention():
                out = self.sampler.generate(
                    [prompt_ids],
                    [cap],
                    group=1,
                    temperature=temperature,
                    seed=int(hashlib.sha256(f"{self.seed}/ep/{step}/{total}/{self.dist.rank}".encode()).hexdigest()[:12], 16),
                )
            return out[0]

        def _decode(ids):
            return self.tok.decode(ids, skip_special_tokens=False)

        for item in items:
            def _render(msgs, tools):
                return self.render_prompt(msgs, tools=tools, mode=item.get('mode', 'low'))
            for _ in range(group):
                ep = run_agent_episode(
                    item,
                    render_prompt_fn=_render,
                    generate_fn=_gen,
                    decode_fn=_decode,
                    max_turns=int(item.get("max_turns", 6)),
                    turn_cap=int(item.get("cap", 2048)),
                )
                total += 1
                successes += int(ep.success)
                for turn in ep.turns:
                    if not turn.response_ids:
                        continue
                    full = turn.prompt_ids + turn.response_ids
                    if len(full) - 1 <= self.pack_length:
                        seqs.append({"ids": full, "start": len(turn.prompt_ids), "domain": "agentic_harness"})
        return seqs, successes / max(total, 1)

    def step(
        self,
        pools: dict[str, list[dict]],
        *,
        step: int,
        prompts_per_rank: int = 8,
        group: int = 2,
        temperature: float = 1.0,
        lr: float = 1.0,
    ) -> dict:
        t0 = time.time()
        domain, items = self.draw_domain_batch(pools, step=step, prompts_per_rank=prompts_per_rank)

        if domain == "agentic_harness":
            seqs, acc = self._rollout_agentic_turns(items, group=group, temperature=temperature, step=step)
            roll_sec = time.time() - t0
        else:
            prompt_ids_list = [
                it.get("prompt_ids") or self.render_prompt(it["messages"], tools=it.get("tools"), mode=it.get("mode", "low"))
                for it in items
            ]
            caps = [response_budget(p, int(it['cap']), self.pack_length)
                    for it, p in zip(items, prompt_ids_list)]
            self.sampler.load_from(self.student)
            with rollout_attention():
                results = self.sampler.generate(
                    prompt_ids_list,
                    caps,
                    group=group,
                    temperature=temperature,
                    seed=int(hashlib.sha256(f"{self.seed}/{step}/{self.dist.rank}".encode()).hexdigest()[:12], 16),
                )
            roll_sec = time.time() - t0
            texts = [self.tok.decode(r["ids"][:-1] if r["finished"] else r["ids"], skip_special_tokens=False) for r in results]
            expanded = [it for it in items for _ in range(group)]
            expanded_pids = [p for p in prompt_ids_list for _ in range(group)]
            from spark_rl.remote_verifier import collectively_verify
            v_results = collectively_verify(self.dist,lambda:verify_many(expanded, texts, [bool(r["finished"]) for r in results]))
            acc = sum(1 for v in v_results if v.correct) / max(len(v_results), 1)
            seqs = []
            for p_ids, r in zip(expanded_pids, results):
                if not r["ids"]:
                    continue
                full = p_ids + r["ids"]
                if len(full) - 1 > self.pack_length:
                    raise RuntimeError('sampler exceeded the admitted MOPD response budget')
                seqs.append({"ids": full, "start": len(p_ids), "domain": domain})

        packed = pack_distill_sequences(seqs, self.pack_length)
        population = len(items) * group
        accuracy_counts = self.dist.sum([acc * population, population], self.device)
        acc = accuracy_counts[0] / max(accuracy_counts[1], 1.)
        total_tok = float(self.dist.sum([float(sum(r["mask"].sum() for r in packed))], self.device)[0])
        if total_tok == 0:
            raise RuntimeError('consolidation produced no trained response tokens')

        teacher = self._teacher_for(domain)
        teacher_versions = tuple(p._version for p in teacher.parameters())
        for pg in self.opt.param_groups:
            pg["lr"] = pg["base_lr"] * lr
        self.student.zero_grad(set_to_none=False)
        for p in self.trained_params:
            if p.grad is None:
                p.grad = torch.zeros_like(p)

        t1 = time.time()
        stats = defaultdict(float)
        s_out_w = output_weight_of(self.student)
        t_out_w = output_weight_of(teacher)

        for lo in range(0, len(packed), self.microbatch):
            batch = packed[lo:lo + self.microbatch]
            mask = torch.from_numpy(np.stack([r["mask"] for r in batch])).to(self.device)
            if not bool(mask.any()):
                continue
            targets = torch.from_numpy(np.stack([r["targets"] for r in batch])).to(self.device).clamp_min(0)
            with torch.no_grad():
                t_hidden = self.forward_hidden(batch, model=teacher)
            s_hidden = self.forward_hidden(batch, model=self.student)
            loss, s = mopd_consolidation_loss(
                s_hidden,
                s_out_w,
                t_hidden,
                t_out_w,
                targets,
                mask,
                logits_kl_weight=self.logits_kl_weight,
                oprd_weight=self.oprd_weight,
                top_k=self.top_k,
                divergence=self.divergence,
                kl_cap=self.kl_cap,
                normalizer=max(total_tok, 1.0),
            )
            loss.backward()
            nt = float(s["tokens"])
            stats["tokens"] += nt
            stats["kl"] += float(s["kl"]) * nt
            stats["oprd"] += float(s["oprd"]) * nt
            stats['above_kl_threshold'] += float(s.get('above_kl_threshold', 0.)) * nt
            del s_hidden, t_hidden, loss

        if tuple(p._version for p in teacher.parameters()) != teacher_versions:
            raise RuntimeError('immutable MOPD teacher was modified')
        self.dist.grads(self.trained_params)
        grad_norm = torch.nn.utils.clip_grad_norm_(self.trained_params, self.grad_clip or float("inf"), foreach=True)
        if not torch.isfinite(grad_norm):
            raise RuntimeError(f"Non-finite gradient norm in MOPD step {step}")
        if hasattr(self.student, "clear_fp8_weight_cache"):
            self.student.clear_fp8_weight_cache()
        self.opt.step()
        if hasattr(self.student, "clear_fp8_weight_cache"):
            self.student.clear_fp8_weight_cache()

        agg = self.dist.sum([stats["tokens"], stats["kl"], stats["oprd"], stats['above_kl_threshold']], self.device)
        self.domain_tokens[domain]=self.domain_tokens.get(domain,0)+int(agg[0])
        toks = max(agg[0], 1.0)
        return {
            "step": step,
            "domain": domain,
            "tokens": int(agg[0]),
            "kl": round(agg[1] / toks, 4),
            "oprd": round(agg[2] / toks, 4),
            'above_kl_threshold': round(agg[3] / toks, 4),
            "rollout_acc": round(acc, 4),
            "grad_norm": round(float(grad_norm), 4),
            "rollout_sec": round(roll_sec, 2),
            "train_sec": round(time.time() - t1, 2),
        }
