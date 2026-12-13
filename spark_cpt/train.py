"""Continued pretraining of Spark-X2.6-1.7B on packed v5 shards.

One optimizer update is ``--global-slots`` input slots (default 2,097,152 = 512
sequences of 4096; the row length comes from the shard receipts, so SFT shards of
32768 give 64 sequences), drawn from the hierarchical language/source mixture so every
update holds the full language mix. AdamW, linear warmup to the peak learning
rate, constant plateau, optional cosine decay at the end of ``--total-tokens``.

Safety: every artifact is hash-checked before the first step, the loss and the
gradient norm must be finite before the optimizer moves, checkpoints are written
atomically (model + optimizer + cursor) and a resumed run continues on the exact
next sequence. ``touch <output>/STOP`` or SIGTERM checkpoints at the next update
boundary and exits.

``--train-rows-from N`` is the embedding-alignment phase: only tied embedding
rows >= N (the rows added by the tokenizer transplant) move; everything else is
frozen.

``--teacher DIR --teacher-sources a,b`` distills a frozen Spark checkpoint into the
scored tokens of those SFT sources only: there the loss is (1 - w) cross-entropy +
w KL(teacher || student) (w = ``--teacher-weight``); every other token keeps plain
cross-entropy. ``--teacher-rows 44224`` takes the KL over the teacher's own vocabulary
rows only, renormalized: the transplanted rows above it were never trained in the
teacher. The teacher runs in bf16 without the fused FP8 forwards. The logged loss stays
the plain cross-entropy. ``--teacher-all-tokens`` instead distills every scored token, whatever its source.

``--qat`` trains the ternary student of ``spark_cpt/qat.py`` (POSTTRAIN_PLAN section 4): FP32 shadow weights,
every decoder projection forwarded as 128x128 absmean-scaled ternary codes with an identity straight-through
estimator, BF16 GEMMs; the tied embedding/head, norms and g_proj stay high precision. It needs
``--precision bf16 --weight-decay 0``; export with ``python3 -m spark_cpt.qat``.

``--portable`` runs on CUDA without the ROCm kernels: bf16 torch linears, plain
pointwise ops and chunked cross-entropy; attention is flash-attn when installed,
else per-document SDPA.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import contextlib
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import sys
import time

import numpy as np
import torch

from spark_cpt.data import CONTRACT, LENGTH, SparkPackedData, file_sha

FAST = "fp8=1,overlap_o_wgrad=1,atomic_bwd=1,rowwise=1"


def arguments():
    p = argparse.ArgumentParser()
    p.add_argument("--receipts", required=True); p.add_argument("--data-root", required=True)
    p.add_argument("--init", required=True, help="Spark checkpoint directory (safetensors) to start from")
    p.add_argument("--continue-from", help="checkpoint .pt of an earlier data window: keeps weights, optimizer "
                                           "state and the token count; the data cursor starts at zero")
    p.add_argument("--weights-only", action="store_true",
                   help="with --continue-from, take only the weights: fresh optimizer, token count zero (SFT)")
    p.add_argument("--output", required=True); p.add_argument("--resume", action="store_true")
    p.add_argument("--tokenizer", required=True); p.add_argument("--tokenizer-sha256", required=True)
    p.add_argument("--eval-set"); p.add_argument("--eval-interval", type=int, default=240)
    p.add_argument("--eval-docs", type=int, default=0, help="documents per group, 0 = all")
    p.add_argument("--seed", default="spark-v5c4-cpt"); p.add_argument("--block-sequences", type=int, default=512)
    p.add_argument("--global-slots", type=int, default=2097152); p.add_argument("--microbatch", type=int, default=16)
    p.add_argument("--peak-lr", type=float, required=True)
    p.add_argument("--warmup-tokens", type=int, default=1006632960)
    p.add_argument("--warmup-start-tokens", type=int, default=0, help="token count at which this warmup begins")
    p.add_argument("--total-tokens", type=int, default=0); p.add_argument("--decay-tokens", type=int, default=0)
    p.add_argument("--final-lr-fraction", type=float, default=0.1)
    p.add_argument("--weight-decay", type=float, default=0.02)
    p.add_argument("--grad-clip", type=float, default=1.0); p.add_argument("--max-loss", type=float, default=12.0)
    p.add_argument("--train-rows-from", type=int, default=0)
    p.add_argument("--precision", choices=("fp8", "bf16"), default="fp8")
    p.add_argument("--grad-wire", choices=("fp32", "bf16"), default="fp32",
                   help="dtype of the DDP gradient all-reduce; bf16 halves the bytes between ranks")
    p.add_argument("--max-updates", type=int, default=0)
    p.add_argument("--checkpoint-interval", type=int, default=240)
    p.add_argument("--milestone-interval", type=int, default=960)
    p.add_argument("--exact-posttraining", action="store_true",
                   help="MI300X-only posttraining with pinned runtime, rank RNG and reserved checkpoint space")
    p.add_argument("--runtime-receipt", help="external JSON receipt binding source files and data admission")
    p.add_argument("--posttraining-deadline", type=float, default=0,
                   help="absolute UTC Unix timestamp; stop at the next safe update boundary")
    p.add_argument("--keep-continuation-bos-target", action="store_true")
    p.add_argument("--skip-data-hashes", action="store_true")
    p.add_argument("--teacher", help="frozen Spark safetensors directory to distill from")
    p.add_argument("--teacher-sources", default="", help="comma-separated SFT sources that get the teacher term")
    p.add_argument("--teacher-weight", type=float, default=0.5)
    p.add_argument("--teacher-chunk", type=int, default=1024, help="distilled tokens per logits chunk")
    p.add_argument("--teacher-rows", type=int, default=0,
                   help="KL over vocabulary rows below this only (the teacher's trained rows); 0 = all")
    p.add_argument("--teacher-all-tokens", action="store_true",
                   help="distill every scored token instead of the --teacher-sources ones")
    p.add_argument("--qat", action="store_true", help="ternary QAT student (spark_cpt/qat.py)")
    p.add_argument("--portable", action="store_true", help="CUDA without ROCm kernels (implies bf16)")
    p.add_argument("--activation-checkpointing", action="store_true")
    a = p.parse_args()
    if a.portable: a.precision = "bf16"
    if bool(a.teacher) != bool(a.teacher_sources or a.teacher_all_tokens) or not 0 < a.teacher_weight <= 1:
        raise ValueError("--teacher needs --teacher-sources or --teacher-all-tokens and a weight in (0, 1]")
    if a.teacher_sources and a.teacher_all_tokens:
        raise ValueError("--teacher-sources and --teacher-all-tokens exclude each other")
    if a.qat and (a.precision != "bf16" or a.weight_decay):
        raise ValueError("--qat runs BF16 GEMMs with zero weight decay on the ternary weights: "
                         "pass --precision bf16 --weight-decay 0")
    return a


def lr_scale(tokens, a):
    """Linear warmup, plateau, optional cosine decay over the last ``decay_tokens`` of ``total_tokens``."""
    progress = tokens - a.warmup_start_tokens
    if a.warmup_tokens and progress <= a.warmup_tokens:
        return max(0.0, progress / a.warmup_tokens)
    if a.decay_tokens:
        done = min(1.0, max(0.0, (tokens - (a.total_tokens - a.decay_tokens)) / a.decay_tokens))
        return a.final_lr_fraction + (1 - a.final_lr_fraction) * 0.5 * (1 + math.cos(math.pi * done))
    return 1.0


def install_attention(portable=False):
    """Variable-length (per-document) flash attention, as benchmarked. Portable runs use
    flash-attn when present; without it the model keeps its per-document SDPA reference."""
    import terminus.spark as spark
    if portable:
        try:
            from flash_attn import flash_attn_varlen_func
        except ImportError:
            return "sdpa_reference"

        def varlen(q, k, v, cu, longest, window):
            return flash_attn_varlen_func(q, k, v, cu, cu, longest, longest, causal=True, window_size=window)
    else:
        from aiter.ops.mha import flash_attn_varlen_func

        def varlen(q, k, v, cu, longest, window):
            out = flash_attn_varlen_func(q, k, v, cu, cu, longest, longest, causal=True, window_size=window,
                                         return_lse=torch.is_grad_enabled())
            return out[0] if isinstance(out, tuple) else out

    def attention(query, key, value, *, backend, local_window=None, query_position_offset=0, attention_mask=None,
                  dropout_p=0.0, document_layout=None):
        if document_layout is None or attention_mask is not None or dropout_p or query_position_offset:
            raise ValueError("Spark training attention needs a document layout and nothing else")
        window = (-1, -1) if local_window is None else (local_window - 1, 0)
        operands = [x.transpose(1, 2) for x in (query, key, value)]
        operands = [x if x.stride(-1) == 1 else x.contiguous() for x in operands]
        packed = [x.reshape(-1, x.shape[2], x.shape[3]) for x in operands]
        indices = document_layout.token_indices
        full = indices.numel() == query.shape[0] * query.shape[2]
        if not full:
            packed = [x.index_select(0, indices) for x in packed]
        out = varlen(*packed, document_layout.cu_seqlens, document_layout.max_segment_length, window)
        if not full:
            whole = torch.zeros((query.shape[0] * query.shape[2], query.shape[1], query.shape[3]),
                                device=out.device, dtype=out.dtype)
            whole[indices] = out; out = whole
        return out.view(query.shape[0], query.shape[2], query.shape[1], query.shape[3]).transpose(1, 2)

    spark.attention = attention
    return "flash_attn" if portable else "aiter"


def spark_dims(path):
    """Layer sizes from a Spark directory's ``config.json`` (the 1.7B and the 65K-row 4B teacher share the
    architecture); empty for a single safetensors file, which then loads with the 1.7B sizes."""
    config = Path(path) / "config.json"
    if not config.is_file(): return {}
    c = json.loads(config.read_text())
    dims = {"dim": c["hidden_size"], "n_layers": c["num_hidden_layers"], "n_heads": c["num_attention_heads"],
            "n_kv_heads": c["num_key_value_heads"], "ffn_dim": c["intermediate_size"]}
    if c.get("head_dim") and c["head_dim"] * c["num_attention_heads"] != c["hidden_size"]:
        dims["attention_head_dim"] = c["head_dim"]
    return dims


def build_model(a, length=LENGTH, path=None):
    """The student, or with ``path`` a frozen bf16 teacher that never takes the fused FP8 forwards."""
    from terminus.spark import load_spark_x26
    settings = {}
    if path:
        settings = dict(linear_backend="torch", quantize_activations=False, fp8_backward="bf16",
                        fp8_quantizer="torch", fp8_cache_weights=False)
        if a.portable: settings |= dict(fused_pointwise=False, fused_qkv=False, loss_backend="checkpoint")
        recipe = {}
    elif a.portable:
        settings = dict(linear_backend="torch", quantize_activations=False, fp8_backward="bf16",
                        fp8_quantizer="torch", fp8_cache_weights=False, fused_pointwise=False, fused_qkv=False,
                        loss_backend="checkpoint", gradient_checkpointing=a.activation_checkpointing)
        recipe = {"bf16": True, "portable": True, "activation_checkpointing": a.activation_checkpointing}
    elif a.precision == "fp8":
        os.environ.setdefault("SPARK_FUSED", FAST)
        from spark_cpt import fast_spark
        fast_spark.install()
        settings = {"linear_backend": "rocm_fp8_te", "fused_fp8_producers": False}
        recipe = {"fused": dict(fast_spark.FUSED), "bf16_forward_layers": fast_spark.BF16_FORWARD_LAYERS}
    else:
        settings = dict(linear_backend="torch", quantize_activations=False, fp8_backward="bf16",
                        fp8_quantizer="torch", fp8_cache_weights=False)
        recipe = {"bf16": True}
    attention = install_attention(a.portable)
    if a.portable and not path: recipe["attention"] = attention
    model = load_spark_x26(path or a.init, device="cuda", dtype=torch.bfloat16 if path else torch.float32,
                           attention_backend="sdpa_reference", max_seq_len=length, vocab_size=65536,
                           **spark_dims(path or a.init), **settings)
    if path:
        from spark_cpt import fast_spark
        from terminus.spark import SparkAttention, SparkFeedForward
        if fast_spark._REFERENCE:
            for module in model.modules():
                if isinstance(module, (SparkAttention, SparkFeedForward)):
                    kind = "attention" if isinstance(module, SparkAttention) else "ffn"
                    module.forward = fast_spark._REFERENCE[kind].__get__(module)
        return model.eval().requires_grad_(False), recipe
    if getattr(a, "qat", False):
        from spark_cpt.qat import apply_qat
        recipe["qat"] = apply_qat(model)
    return model.train(), recipe


def final_hidden(model):
    """Hook that keeps the last forward's final normalized hidden states in ``box[0]``."""
    box = []
    model.embed_rot_out.register_forward_hook(lambda module, inputs, output: box.__setitem__(slice(None), [output]))
    return box


def _distill_chunk(student_hidden, teacher_hidden, student_weight, teacher_weight, targets, rows):
    logits = torch.nn.functional.linear(student_hidden, student_weight).float()
    ce = -logits.log_softmax(-1).gather(1, targets[:, None]).sum()
    student = logits[:, :rows].log_softmax(-1)
    with torch.no_grad():
        teacher = torch.nn.functional.linear(teacher_hidden, teacher_weight[:rows]).float().log_softmax(-1)
    return (teacher.exp() * (teacher - student)).sum(), ce


def distill_sums(student_hidden, teacher_hidden, student_weight, teacher_weight, targets, teach, chunk, rows=None):
    """Over ``teach`` positions: summed KL(teacher || student) and the student's summed cross-entropy.
    With ``rows`` the KL compares both distributions renormalized over vocabulary rows below it (the teacher's
    trained rows); the cross-entropy always uses the full vocabulary. Logits exist one chunk at a time and are
    recomputed in backward."""
    from torch.utils.checkpoint import checkpoint
    hs, ht, y = student_hidden[teach], teacher_hidden[teach], targets[teach]
    rows = rows or student_weight.shape[0]
    kl = ce = torch.zeros((), device=hs.device)
    for lo in range(0, len(y), chunk):
        part = checkpoint(_distill_chunk, hs[lo:lo + chunk], ht[lo:lo + chunk], student_weight, teacher_weight,
                          y[lo:lo + chunk], rows, use_reentrant=False)
        kl, ce = kl + part[0], ce + part[1]
    return kl, ce


def build_optimizer(model, a):
    from terminus.optim import OptimizerConfig, build_optimizer as build
    if a.train_rows_from:
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(name == "tok_embeddings.weight")
    config = OptimizerConfig(kind="adamw", adamw_lr=a.peak_lr, norm_lr=a.peak_lr, qk_norm_lr=a.peak_lr,
                             weight_decay=a.weight_decay, embedding_weight_decay=0.0, betas=(0.9, 0.95), eps=1e-8)
    optimizer = build(model, config)
    if a.train_rows_from:
        # Frozen parameters still need gradients to flow through them to the input embedding.
        for parameter in model.parameters(): parameter.requires_grad_(True)
    return optimizer


class Evaluation:
    """Held-out bits per byte per language/domain, through the training forward path."""
    def __init__(self, path, tokenizer_path, limit, batch):
        from tokenizers import Tokenizer
        from terminus.document_attention import DocumentLayout
        tokenizer = Tokenizer.from_file(tokenizer_path)
        groups = {}
        for line in open(path, encoding="utf-8"):
            row = json.loads(line); key = row["language"] + "/" + row["domain"]
            if limit and len(groups.get(key, [])) >= limit: continue
            encoding = tokenizer.encode(row["text"], add_special_tokens=False)
            ids = encoding.ids[:LENGTH - 1]
            if len(ids) < 2: continue
            text_bytes = len(row["text"][:encoding.offsets[len(ids) - 1][1]].encode("utf-8"))
            groups.setdefault(key, []).append((ids, text_bytes))
        self.batches = []
        for key, documents in sorted(groups.items()):
            for start in range(0, len(documents), batch):
                inputs = np.full((batch, LENGTH), CONTRACT["pad"], dtype=np.int64)
                targets = np.full((batch, LENGTH), -100, dtype=np.int64)
                positions = np.zeros((batch, LENGTH), dtype=np.int64); segments = np.full((batch, LENGTH), -1, dtype=np.int64)
                size = 0
                for row, (ids, text_bytes) in enumerate(documents[start:start + batch]):
                    inputs[row, 0] = CONTRACT["bos"]; inputs[row, 1:len(ids) + 1] = ids
                    targets[row, :len(ids)] = ids
                    positions[row, :len(ids) + 1] = np.arange(len(ids) + 1); segments[row, :len(ids) + 1] = 0
                    size += text_bytes
                self.batches.append((key, torch.from_numpy(inputs), torch.from_numpy(targets),
                                     DocumentLayout.from_cpu(positions, segments), size))

    @torch.no_grad()
    def run(self, model):
        model.eval(); totals = {}
        try:
            for key, inputs, targets, layout, size in self.batches:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    result = model(inputs.cuda(), targets.cuda(), return_logits=False, document_layout=layout.to("cuda"))
                item = totals.setdefault(key, [0.0, 0, 0])
                item[0] += float(result["loss_sum"]); item[1] += int(result["loss_tokens"]); item[2] += size
        finally:
            model.train(); model.clear_fp8_weight_cache()
        report = {key: {"bits_per_byte": round(n / math.log(2) / b, 4), "nats_per_token": round(n / t, 4), "tokens": t}
                  for key, (n, t, b) in totals.items()}
        def mean(select):
            values = [v["bits_per_byte"] for k, v in report.items() if select(k)]
            return round(sum(values) / len(values), 4) if values else None
        report["_summary"] = {"indic_native": mean(lambda k: k.endswith("/native")),
                              "indic_romanized": mean(lambda k: k.endswith("/romanized")),
                              "indic_translated": mean(lambda k: k.endswith("/translated")),
                              "english": mean(lambda k: k.startswith("en/"))}
        return report


def save(path, payload):
    temporary = path.with_suffix(".tmp")
    with open(temporary, "wb") as stream:
        torch.save(payload, stream); stream.flush(); os.fsync(stream.fileno())
    os.replace(temporary, path)
    descriptor = os.open(path.parent, os.O_RDONLY)
    try: os.fsync(descriptor)
    finally: os.close(descriptor)


def main():
    a = arguments()
    world = int(os.environ.get("WORLD_SIZE", 1)); rank = int(os.environ.get("RANK", 0))
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    distributed = world > 1
    if distributed:
        import torch.distributed as dist
        dist.init_process_group("nccl")
    posttraining = None
    if a.exact_posttraining:
        from spark_rl.posttraining_contract import admit_runtime, require_mi300x, seed_rank
        require_mi300x(torch, torch.cuda.current_device(), world)
        posttraining = admit_runtime(a.runtime_receipt, a.receipts, a.posttraining_deadline)
        seed_rank(a.seed, rank)
    out = Path(a.output); primary = rank == 0
    if a.decay_tokens and not a.total_tokens: raise ValueError("decay needs --total-tokens")
    data = SparkPackedData(a.receipts, a.data_root, seed=a.seed, block_sequences=a.block_sequences,
                           microbatch=a.microbatch, rank=rank, world_size=world, tokenizer_sha256=a.tokenizer_sha256,
                           mask_continuation=not a.keep_continuation_bos_target,
                           teacher_sources=[s for s in a.teacher_sources.split(",") if s])
    sequences = a.global_slots // data.length; accumulation = sequences // (world * a.microbatch)
    if accumulation * world * a.microbatch * data.length != a.global_slots:
        raise ValueError("global slots must be a whole number of micro-batches on every rank")
    if a.block_sequences % sequences and sequences % a.block_sequences:
        raise ValueError("mixing block and update size must nest")
    if file_sha(a.tokenizer) != a.tokenizer_sha256: raise ValueError("tokenizer differs from the packed data")
    if primary:
        out.mkdir(parents=True, exist_ok=True)
        if not a.skip_data_hashes: data.verify_files(out / "verified_files.json")
    updates_available = data.total_sequences // sequences

    model, recipe = build_model(a, data.length)
    teacher = student_box = teacher_box = None
    if a.teacher:
        teacher, _ = build_model(a, data.length, path=a.teacher)
        from spark_cpt.model_contract import assert_independent_models
        assert_independent_models(student=model,reference=teacher)
        student_box, teacher_box = final_hidden(model), final_hidden(teacher)
    optimizer = build_optimizer(model, a)
    trained = [p for group in optimizer.param_groups for p in group["params"]]
    contract = {
        "schema": "spark_cpt_run_v1", "data_identity": data.identity, "data_sequences": data.total_sequences,
        "plan_sha256": plans[0] if len(plans := sorted({s["plan_sha256"] for s in data.shards})) == 1 else plans,
        "tokenizer_sha256": a.tokenizer_sha256,
        "init": a.init, "init_sha256": file_sha(Path(a.init) / "model.safetensors") if primary else None,
        "continue_from": a.continue_from, "weights_only": a.weights_only,
        "global_slots": a.global_slots, "sequence_length": data.length,
        "seed": a.seed,
        "block_sequences": a.block_sequences, "optimizer": {
            "kind": "adamw", "betas": [0.9, 0.95], "eps": 1e-8, "peak_lr": a.peak_lr, "weight_decay": a.weight_decay,
            "embedding_weight_decay": 0.0, "grad_clip": a.grad_clip,
            "groups": {g["name"]: sum(p.numel() for p in g["params"]) for g in optimizer.param_groups}},
        "schedule": {"warmup_tokens": a.warmup_tokens, "warmup_start_tokens": a.warmup_start_tokens,
                     "total_tokens": a.total_tokens, "decay_tokens": a.decay_tokens,
                     "final_lr_fraction": a.final_lr_fraction},
        "train_rows_from": a.train_rows_from, "precision": a.precision, "recipe": recipe,
        **({"teacher": {"path": a.teacher, "sources": sorted(data.teacher_sources), "weight": a.teacher_weight,
                        "rows": a.teacher_rows, **({"all_tokens": True} if a.teacher_all_tokens else {})}}
           if a.teacher else {}),
        "mask_continuation_bos_target": not a.keep_continuation_bos_target,
        "parameters": sum(p.numel() for p in model.parameters()),
        "sources": {name: file_sha(Path(__file__).with_name(name))
                    for name in ("train.py", "data.py", "fast_spark.py") + (("qat.py",) if a.qat else ())},
    }
    if posttraining is not None:
        contract['exact_posttraining'] = posttraining
        contract['continue_from_sha256'] = file_sha(a.continue_from) if a.continue_from else None
        contract['teacher_model_sha256'] = file_sha(Path(a.teacher)/'model.safetensors') if a.teacher else None
    fixed = {k: v for k, v in contract.items() if k != "init_sha256"}
    identity = hashlib.sha256(json.dumps(fixed, sort_keys=True).encode()).hexdigest()

    state = {"update": 0, "tokens": 0, "content_tokens": 0}
    checkpoints = sorted(out.glob("ckpt-*.pt")) if out.exists() else []
    if checkpoints and not a.resume:
        raise ValueError("output already holds checkpoints; pass --resume to continue that run")
    if a.resume and not checkpoints: raise ValueError("--resume given but there is no checkpoint")
    if checkpoints or a.continue_from:
        source = checkpoints[-1] if checkpoints else Path(a.continue_from)
        loaded = torch.load(source, map_location="cuda", weights_only=False)
        if checkpoints and loaded["identity"] != identity:
            changed = [k for k in fixed if loaded["contract"].get(k) != fixed[k]]
            raise ValueError("checkpoint belongs to a different run contract: " + ", ".join(changed))
        model.load_state_dict(loaded["model"], strict=True)
        if checkpoints:
            optimizer.load_state_dict(loaded["optimizer"]); state = dict(loaded["state"])
            if a.exact_posttraining:
                from spark_rl.posttraining_contract import restore_rank_rng
                restore_rank_rng(loaded, rank=rank, world=world, device=torch.device('cuda'))
        elif not a.weights_only:
            if not a.train_rows_from and not loaded["contract"]["train_rows_from"]:
                optimizer.load_state_dict(loaded["optimizer"])
            state = {"update": 0, "tokens": loaded["state"]["tokens"],
                     "content_tokens": loaded["state"]["content_tokens"]}
        if primary: print(json.dumps({"event": "loaded", "checkpoint": str(source), "state": state}), flush=True)
        del loaded
    if primary:
        (out / "contract.json").write_text(json.dumps(contract | {"identity": identity, "world_size": world,
                                                                   "microbatch": a.microbatch, "grad_wire": a.grad_wire},
                                                      indent=1))
    first_tokens = state["tokens"]

    network = model
    if distributed:
        from torch.nn.parallel import DistributedDataParallel
        network = DistributedDataParallel(model, device_ids=[torch.cuda.current_device()], broadcast_buffers=False,
                                          gradient_as_bucket_view=True, bucket_cap_mb=25)
        if a.grad_wire == "bf16":
            from torch.distributed.algorithms.ddp_comm_hooks import default_hooks
            network.register_comm_hook(None, default_hooks.bf16_compress_hook)
    evaluation = Evaluation(a.eval_set, a.tokenizer, a.eval_docs, a.microbatch) if a.eval_set and primary else None
    mask = None
    if a.train_rows_from:
        mask = torch.zeros(65536, 1, device="cuda"); mask[a.train_rows_from:] = 1

    from terminus.document_attention import DocumentLayout

    def taught_mask(b):
        mask = b["targets"] != -100 if a.teacher_all_tokens else b["teach"]
        return torch.from_numpy(mask) if teacher is not None and mask.any() else None

    def prepare(update):
        batches, counts, languages = data.update(update * accumulation, accumulation)
        ready = [(torch.from_numpy(b["inputs"]), torch.from_numpy(b["targets"]),
                  DocumentLayout.from_cpu(b["positions"], b["segment_ids"]), taught_mask(b))
                 for b in batches]
        return ready, counts, languages

    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append("SIGTERM"))
    if a.exact_posttraining:
        signal.signal(signal.SIGINT, lambda *_: stop.append('SIGINT'))

    def log(row):
        with (out / "events.jsonl").open("a") as handle: handle.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)

    def evaluate():
        if evaluation is None: return
        begin = time.time(); report = evaluation.run(model)
        log({"event": "eval", "update": state["update"], "tokens": state["tokens"],
             "seconds": round(time.time() - begin, 1), "summary": report.pop("_summary"), "groups": report})

    def checkpoint(final=False):
        if a.exact_posttraining:
            from spark_rl.posttraining_contract import save_checkpoint
            save_checkpoint(out=out, model=model, optimizer=optimizer, state=state,
                contract=fixed, identity=identity, rank=rank, world=world,
                distributed=dist if distributed else None,
                device=torch.device('cuda'), log=log)
            return
        if not primary: return
        begin = time.time(); name = f"ckpt-{state['update']:07d}.pt"
        save(out / name, {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "state": dict(state),
                          "contract": fixed, "identity": identity})
        if final or a.milestone_interval and state["update"] % a.milestone_interval == 0:
            save(out / f"model-{state['update']:07d}.pt", {"model": model.state_dict(), "state": dict(state),
                                                          "contract": fixed, "identity": identity})
        for old in sorted(out.glob("ckpt-*.pt"))[:-2]: old.unlink()
        log({"event": "checkpoint", "file": name, "update": state["update"], "seconds": round(time.time() - begin, 1)})

    last = min(updates_available, a.max_updates or updates_available)
    if primary:
        log({"event": "start", "update": state["update"], "last_update": last, "updates_available": updates_available,
             "world_size": world, "accumulation": accumulation, "identity": identity})
        if state["update"] == 0: evaluate()
    pool = ThreadPoolExecutor(1)
    pending = pool.submit(prepare, state["update"]) if state["update"] < last else None
    while state["update"] < last:
        begin = time.perf_counter()
        batches, counts, languages = pending.result()
        pending = pool.submit(prepare, state["update"] + 1) if state["update"] + 1 < last else None
        plan = torch.tensor([counts["targets"], counts["content_tokens"], counts["slots"]], device="cuda")
        if distributed: dist.all_reduce(plan)
        targets, content, slots = plan.tolist()
        if slots != a.global_slots: raise RuntimeError("update does not hold the configured number of slots")
        scale = lr_scale(state["tokens"] + targets, a)
        for group in optimizer.param_groups: group["lr"] = group["base_lr"] * scale
        model.zero_grad(set_to_none=True)
        loss_sum = torch.zeros((), device="cuda", dtype=torch.float64); valid = torch.zeros_like(loss_sum)
        kl_sum, taught_sum = torch.zeros_like(loss_sum), torch.zeros_like(loss_sum)
        taught_ce = torch.zeros_like(loss_sum)
        for number, (x, y, layout, teach) in enumerate(batches):
            x, y, layout = x.cuda(non_blocking=True), y.cuda(non_blocking=True), layout.to("cuda")
            sync = contextlib.nullcontext() if not distributed or number + 1 == len(batches) else network.no_sync()
            with sync:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    result = network(x, y, return_logits=False, document_layout=layout)
                    loss = result["loss_sum"]
                    if teach is not None:
                        teach = teach.cuda(non_blocking=True)
                        with torch.no_grad():
                            teacher(x, None, return_logits=False, document_layout=layout)
                        from spark_cpt.model_contract import output_weight_of
                        kl, ce = distill_sums(student_box[0], teacher_box[0], output_weight_of(model),
                                              output_weight_of(teacher), y, teach, a.teacher_chunk,
                                              a.teacher_rows)
                        loss = loss + a.teacher_weight * (kl - ce)
                        kl_sum.add_(kl.detach().double()); taught_sum.add_(teach.sum().double())
                        taught_ce.add_(ce.detach().double())
                        student_box.clear(); teacher_box.clear(); del kl, ce
                    loss = loss * (world / targets)
                loss.backward()
            loss_sum.add_(result["loss_sum"].detach().double()); valid.add_(result["loss_tokens"].detach().double())
            del loss, result, x, y, layout, teach
        summary = torch.stack((loss_sum, valid, kl_sum, taught_sum,taught_ce))
        if distributed: dist.all_reduce(summary)
        total, scored, kl_total, taught_total,taught_ce_total = summary.tolist(); loss_value = total / targets
        source_totals = {}
        if a.exact_posttraining:
            local={k[7:]:int(v) for k,v in counts.items() if k.startswith('source/')}
            gathered=[None]*world
            if distributed:dist.all_gather_object(gathered,local)
            else:gathered=[local]
            merged=Counter()
            for mine in gathered:merged.update(mine)
            if sum(merged.values())!=targets:raise RuntimeError('source target accounting differs from trained masks')
            source_totals=dict(merged)
        if scored != targets: raise RuntimeError("scored targets differ from the data plan")
        if not math.isfinite(loss_value) or loss_value > a.max_loss:
            raise RuntimeError(f"loss {loss_value} at update {state['update'] + 1}: stopping before the optimizer step")
        if mask is not None: model.tok_embeddings.weight.grad.mul_(mask)
        norm = torch.nn.utils.clip_grad_norm_(trained, a.grad_clip or float("inf"), error_if_nonfinite=True, foreach=True)
        model.clear_fp8_weight_cache()
        optimizer.step()
        torch.cuda.synchronize(); seconds = time.perf_counter() - begin
        state["update"] += 1; state["tokens"] += targets; state["content_tokens"] += content
        if a.exact_posttraining:
            cumulative=Counter(state.get('tokens_by_source',{}));cumulative.update(source_totals)
            state['tokens_by_source']=dict(cumulative)
        if primary:
            mix = Counter(data.mixture.locate(i)[0]["leaf"].split("/")[0]
                          for i in range((state["update"] - 1) * sequences, state["update"] * sequences))
            log({"update": state["update"], "loss": round(loss_value, 5), "grad_norm": round(float(norm), 4),
                 "lr": a.peak_lr * scale, "tokens": state["tokens"], "content_tokens": state["content_tokens"],
                 "seconds": round(seconds, 2), "tokens_per_second_per_gpu": round(targets / world / seconds),
                 "sequences_by_language": dict(sorted(mix.items())),
                 **({'targets_by_source':source_totals,'tokens_by_source':state['tokens_by_source']} if a.exact_posttraining else {}),
                 **({"teacher_kl": round(kl_total / max(taught_total, 1), 5),
                     "taught_share": round(taught_total / targets, 4)} if teacher is not None else {}),
                 **({'code_ce':round((total-taught_ce_total)/max(targets-taught_total,1),5),
                      'optimized_loss':round((total+a.teacher_weight*(kl_total-taught_ce_total))/targets,5)}
                    if a.exact_posttraining and teacher is not None else {}),
                 "peak_memory_gib": round(torch.cuda.max_memory_allocated() / 2**30, 1)})
        if primary and (out / "STOP").exists(): stop.append("STOP file")
        if a.exact_posttraining and time.time() >= a.posttraining_deadline:
            stop.append('posttraining deadline')
        halt = torch.tensor(float(bool(stop)), device="cuda")
        if distributed: dist.all_reduce(halt)
        done = state["update"] == last or bool(halt)
        if done or state["update"] % a.checkpoint_interval == 0: checkpoint(final=state["update"] == last)
        if done or state["update"] % a.eval_interval == 0: evaluate()
        if distributed: dist.barrier()
        if halt and state["update"] < last:
            if primary: log({"event": "stopped", "reason": stop[:1], "update": state["update"]})
            break
    if primary:
        log({"event": "end", "update": state["update"], "tokens": state["tokens"],
             "tokens_this_run": state["tokens"] - first_tokens, "data_exhausted": state["update"] == updates_available})
    pool.shutdown(cancel_futures=True)
    if distributed: dist.destroy_process_group()


if __name__ == "__main__":
    sys.exit(main())
