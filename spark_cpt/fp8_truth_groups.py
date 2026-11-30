"""Per-parameter-group distance of FP8 (and BF16) Spark gradients from an all-FP32 run on real text.

Groups parameters by role (embedding, final norm, attn/ffn norms, qkv, g_proj, o_proj, gate_up, down)
and reports relative error, cosine and gradient-norm ratio per group, so a single misbehaving group
cannot hide inside a global number.
"""
from __future__ import annotations

import argparse
import json
import re

import torch
import torch.nn.functional as F

from spark_cpt import fast_spark
from spark_cpt.fast_spark_check import PLAIN, run_model, text_batch
from spark_cpt.fp8_fusion_check import fp32_truth


def group(name):
    if name.startswith("layers."):
        return re.sub(r"^layers\.\d+\.", "", name)
    return name


def by_layer(grads, truth):
    layers = {}
    for name, want in truth.items():
        match = re.match(r"^layers\.(\d+)\.", name)
        key = int(match.group(1)) if match else name
        entry = layers.setdefault(key, [0.0, 0.0, 0.0])
        got = grads[name]
        entry[0] += (got - want).square().sum().item()
        entry[1] += got.square().sum().item()
        entry[2] += want.square().sum().item()
    return {str(k): [round((d / w) ** 0.5, 4), round((g / w) ** 0.5, 4)] for k, (d, g, w) in layers.items()}


def by_group(grads, truth):
    groups = {}
    for name, want in truth.items():
        got = grads.get(name)
        if got is None:
            groups.setdefault(group(name), {"missing": 0})["missing"] = groups[group(name)].get("missing", 0) + 1
            continue
        if got.shape != want.shape:
            groups.setdefault(group(name), {})["shape_mismatch"] = [list(got.shape), list(want.shape)]
            continue
        entry = groups.setdefault(group(name), {"diff": 0.0, "got": 0.0, "want": 0.0, "dot": 0.0})
        entry["diff"] += (got - want).square().sum().item()
        entry["got"] += got.square().sum().item()
        entry["want"] += want.square().sum().item()
        entry["dot"] += (got * want).sum().item()
    report = {}
    for key, e in groups.items():
        if "diff" not in e:
            report[key] = e
            continue
        report[key] = {"rel": round((e["diff"] / max(e["want"], 1e-60)) ** 0.5, 5),
                       "cos": round(e["dot"] / max((e["got"] * e["want"]) ** 0.5, 1e-60), 5),
                       "norm_ratio": round((e["got"] / max(e["want"], 1e-60)) ** 0.5, 5),
                       "truth_norm": e["want"] ** 0.5}
    return dict(sorted(report.items(), key=lambda kv: -kv[1].get("rel", 0)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--text", required=True)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--seed", type=int, default=3)
    args = parser.parse_args()
    import production.amd.attention
    import terminus.spark as spark

    tokens, targets, layout = text_batch(args.text, f"{args.checkpoint}/tokenizer.json", args.batch, 4096, args.seed)
    truth_loss, truth = fp32_truth(args.checkpoint, tokens, targets, layout)
    print(json.dumps({"truth_loss": truth_loss, "truth_params": len(truth)}), flush=True)
    spark.attention = production.amd.attention.attention
    for label, kwargs, fused in (
            ("bf16_reference", dict(linear_backend="torch", **PLAIN), False),
            ("fp8_reference", dict(linear_backend="rocm_fp8_te", fused_fp8_producers=True), False)):
        model = spark.load_spark_x26(args.checkpoint, device="cuda", dtype=torch.float32, attention_backend="rocm_aiter",
                                     max_seq_len=4096, vocab_size=65536, **kwargs).train()
        fast_spark.install() if fused else fast_spark.uninstall()
        loss, grads = run_model(model, tokens, targets, layout)
        flat = torch.cat([grads[n].flatten() for n in truth if n in grads])
        want = torch.cat([truth[n].flatten() for n in truth if n in grads])
        print(json.dumps({label: {"loss": loss, "global_rel": ((flat - want).norm() / want.norm()).item(),
                                  "global_cos": F.cosine_similarity(flat, want, dim=0).item(),
                                  "names_only_truth": [n for n in truth if n not in grads][:4],
                                  "names_only_model": [n for n in grads if n not in truth][:4],
                                  "groups": by_group(grads, truth),
                                  "layers_rel_and_norm_ratio": by_layer(grads, truth)}}), flush=True)
        del model, grads, flat, want
        torch.cuda.empty_cache()
    fast_spark.uninstall()


if __name__ == "__main__":
    main()
