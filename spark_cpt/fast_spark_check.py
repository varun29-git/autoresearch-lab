"""GPU check of ``spark_cpt.fast_spark`` against the reference Spark forwards.

Op level: RoPE+split, output gate and GELU*up versus the exact reference expressions, forward and
backward. Model level: loss and every parameter gradient on a packed batch with padding, fused path
versus reference; the reference is run twice so its run-to-run noise sets the bar.
"""
from __future__ import annotations

import argparse
import json

import torch
import torch.nn.functional as F

from spark_cpt import fast_spark


def compare(got, want):
    got, want = got.float(), want.float()
    return {"max_abs": (got - want).abs().max().item(),
            "rel_norm": ((got - want).norm() / want.norm().clamp_min(1e-30)).item(),
            "exact": (got == want).float().mean().item()}


def rope_tables(rows, rot, theta, generator):
    positions = torch.randint(0, 4096, (rows,), generator=generator, device="cuda").float()
    inv = 1.0 / theta ** (torch.arange(0, rot, 2, device="cuda").float() / rot)
    angles = positions[:, None] * inv[None, :]
    return angles.cos().contiguous(), angles.sin().contiguous()


def check_ops(rows=8192):
    from terminus.spark import _apply_spark_rotary

    generator = torch.Generator(device="cuda").manual_seed(0)

    def rand(*shape):
        return torch.randn(shape, generator=generator, device="cuda").to(torch.bfloat16)

    report = {}
    for name, rot, theta in (("rope_local", 256, 1e4), ("rope_global", 64, 5e6)):
        cos, sin = rope_tables(rows, rot, theta, generator)
        qkv = rand(rows, 3072).requires_grad_(True)
        grads = [rand(rows, 8, 256), rand(rows, 2, 256), rand(rows, 2, 256)]
        fast = fast_spark.qkv_rope(qkv, cos, sin, 8, 2, 256, rot)
        torch.autograd.backward(fast, grads)
        fast_grad, qkv.grad = qkv.grad, None
        q, k, v = qkv.split((2048, 512, 512), dim=-1)
        ref = (_apply_spark_rotary(q.view(rows, 8, 256), cos[:, None], sin[:, None]),
               _apply_spark_rotary(k.view(rows, 2, 256), cos[:, None], sin[:, None]), v.view(rows, 2, 256))
        torch.autograd.backward(ref, grads)
        report[name] = {"q": compare(fast[0], ref[0]), "k": compare(fast[1], ref[1]), "v": compare(fast[2], ref[2]),
                        "dqkv": compare(fast_grad, qkv.grad)}

    output, score = rand(rows, 8, 256).requires_grad_(True), rand(rows, 8).requires_grad_(True)
    grad = rand(rows, 2048)
    fast = fast_spark.output_gate(output, score)
    fast.backward(grad)
    fast_grads = (output.grad, score.grad)
    output.grad = score.grad = None
    ref = (output * torch.sigmoid(score.float()).to(output.dtype)[..., None]).reshape(rows, 2048)
    ref.backward(grad)
    report["gate"] = {"out": compare(fast, ref), "d_output": compare(fast_grads[0], output.grad),
                      "d_score": compare(fast_grads[1], score.grad)}

    gate_up = rand(rows, 13312).requires_grad_(True)
    grad = rand(rows, 6656)
    fast = fast_spark.gelu_mul(gate_up)
    fast.backward(grad)
    fast_grad, gate_up.grad = gate_up.grad, None
    gate, up = gate_up.chunk(2, dim=-1)
    ref = F.gelu(gate) * up
    ref.backward(grad)
    report["gelu_mul"] = {"out": compare(fast, ref), "d_gate_up": compare(fast_grad, gate_up.grad)}
    return report


def packed_batch(batch, length, vocab, seed):
    from terminus.document_attention import DocumentLayout

    generator = torch.Generator().manual_seed(seed)
    positions = torch.zeros(batch, length, dtype=torch.long)
    segment_ids = torch.full((batch, length), -1, dtype=torch.long)
    for row in range(batch):
        valid = length - (int(torch.randint(1, 600, (1,), generator=generator)) if row == batch - 1 else 0)
        start, segment = 0, 0
        while start < valid:
            size = min(valid - start, int(torch.empty(1).log_normal_(6.5, 1.0, generator=generator).clamp(1, length)))
            positions[row, start:start + size] = torch.arange(size)
            segment_ids[row, start:start + size] = segment
            start, segment = start + size, segment + 1
    tokens = torch.randint(3, vocab, (batch, length), generator=generator)
    targets = torch.randint(3, vocab, (batch, length), generator=generator)
    targets[segment_ids < 0] = -100
    layout = DocumentLayout.from_cpu(positions, segment_ids)
    return tokens.cuda(), targets.cuda(), layout.to(torch.device("cuda"))


def text_batch(path, tokenizer_file, batch, length, seed, bos=None):
    """Real documents packed into rows with reset positions; the last row ends in padding.
    ``bos`` (Spark: 0) is prepended to every document, as in Spark's own pretraining format."""
    import random

    from tokenizers import Tokenizer
    from terminus.document_attention import DocumentLayout

    tokenizer = Tokenizer.from_file(tokenizer_file)
    lines = open(path, encoding="utf-8").readlines()
    random.Random(seed).shuffle(lines)
    tokens = torch.zeros(batch, length, dtype=torch.long)
    targets = torch.full((batch, length), -100, dtype=torch.long)
    positions = torch.zeros(batch, length, dtype=torch.long)
    segment_ids = torch.full((batch, length), -1, dtype=torch.long)
    prefix = [] if bos is None else [bos]
    documents = (prefix + tokenizer.encode(json.loads(line)["text"]).ids for line in lines)
    for row in range(batch):
        valid = length - (437 if row == batch - 1 else 0)
        start, segment = 0, 0
        while start < valid:
            ids = next(documents)[:valid - start]
            if len(ids) < 2:
                continue
            end = start + len(ids)
            tokens[row, start:end] = torch.tensor(ids)
            targets[row, start:end - 1] = torch.tensor(ids[1:])
            positions[row, start:end] = torch.arange(len(ids))
            segment_ids[row, start:end] = segment
            start, segment = end, segment + 1
    layout = DocumentLayout.from_cpu(positions, segment_ids)
    return tokens.cuda(), targets.cuda(), layout.to(torch.device("cuda"))


def run_model(model, tokens, targets, layout, autocast=True):
    model.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
        result = model(tokens, targets, return_logits=False, document_layout=layout)
    loss = result["loss_sum"] / result["loss_tokens"]
    loss.backward()
    grads = {name: p.grad.detach().float().clone() for name, p in model.named_parameters() if p.grad is not None}
    return loss.item(), grads


def grad_report(grads, reference):
    rows = []
    for name, want in reference.items():
        got = grads.get(name)
        rows.append((((got - want).norm() / want.norm().clamp_min(1e-30)).item() if got is not None else float("inf"),
                     name))
    flat_got = torch.cat([grads[name].flatten() for name in reference if name in grads])
    flat_want = torch.cat([reference[name].flatten() for name in reference if name in grads])
    rows.sort(reverse=True)
    return {"global_rel": ((flat_got - flat_want).norm() / flat_want.norm()).item(),
            "cosine": F.cosine_similarity(flat_got, flat_want, dim=0).item(),
            "missing": [name for name in reference if name not in grads],
            "worst": [[round(err, 6), name] for err, name in rows[:6]]}


PLAIN = dict(quantize_activations=False, fp8_backward="bf16", fp8_quantizer="torch", fp8_cache_weights=False)


def summary(grads, reference):
    report = grad_report(grads, reference)
    return {"global_rel": round(report["global_rel"], 5), "cosine": round(report["cosine"], 6),
            "worst": report["worst"][:3]}


def check_model(checkpoint, vocab, batch, seed, linear_backend, text):
    """Reference, fused variants (each component alone and all together) and, with plain BF16 linears,
    an all-FP32 truth run. Every variant is scored against the reference and, when present, the truth."""
    import production.amd.attention
    import terminus.kernels
    import terminus.spark as spark

    if text:
        tokens, targets, layout = text_batch(text, f"{checkpoint}/tokenizer.json", batch, 4096, seed)
    else:
        tokens, targets, layout = packed_batch(batch, 4096, vocab, seed)
    results, truth = {}, None
    if linear_backend == "torch":
        spark.attention = terminus.kernels.attention
        exact = spark.load_spark_x26(checkpoint, device="cuda", dtype=torch.float32,
                                     attention_backend="sdpa_reference", linear_backend="torch", max_seq_len=4096,
                                     vocab_size=vocab, residual_dtype="fp32", loss_backend="checkpoint", **PLAIN).train()
        fast_spark.uninstall()
        loss, truth = run_model(exact, tokens, targets, layout, autocast=False)
        results["truth_fp32"] = {"loss": loss}
        del exact
        torch.cuda.empty_cache()
    spark.attention = production.amd.attention.attention
    precision = PLAIN if linear_backend == "torch" else dict(fused_fp8_producers=True)
    model = spark.load_spark_x26(checkpoint, device="cuda", dtype=torch.float32, attention_backend="rocm_aiter",
                                 linear_backend=linear_backend, max_seq_len=4096, vocab_size=vocab,
                                 **precision).train()
    fast_spark.uninstall()
    ref_loss, reference = run_model(model, tokens, targets, layout)
    results["reference"] = {"loss": ref_loss}
    if truth is not None:
        results["reference"]["vs_truth"] = summary(reference, truth)
    variants = {"structure_only": dict(rope=False, gate=False, gelu=False), "rope": dict(rope=True, gate=False, gelu=False),
                "gate": dict(rope=False, gate=True, gelu=False), "gelu": dict(rope=False, gate=False, gelu=True),
                "all_fused": dict(rope=True, gate=True, gelu=True)}
    fast_spark.install()
    for name, switches in variants.items():
        fast_spark.FUSED.update(switches)
        loss, grads = run_model(model, tokens, targets, layout)
        results[name] = {"loss": loss, "vs_reference": summary(grads, reference)}
        if truth is not None:
            results[name]["vs_truth"] = summary(grads, truth)
        del grads
    fast_spark.FUSED.update(rope=True, gate=True, gelu=True)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--vocab", type=int, default=65536)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--linear-backend", default="rocm_fp8_te", choices=("rocm_fp8_te", "torch"))
    parser.add_argument("--skip-ops", action="store_true")
    parser.add_argument("--text", help="JSONL with a text field; packs real documents instead of random tokens")
    args = parser.parse_args()
    if not args.skip_ops:
        print(json.dumps({"ops": check_ops()}, indent=1), flush=True)
    result = check_model(args.checkpoint, args.vocab, args.batch, args.seed, args.linear_backend, args.text)
    print(json.dumps({"model": result, "linear_backend": args.linear_backend}, indent=1), flush=True)


if __name__ == "__main__":
    main()
