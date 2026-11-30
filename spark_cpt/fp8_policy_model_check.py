"""Production Spark FP8 model (rocm_fp8_te + fused producers + fast_spark) against an all-FP32 truth on
BOS-prefixed real text, for several ``BF16_FORWARD_LAYERS`` settings, plus the unfused DenseFP8 reference
(which must match setting 0)."""
from __future__ import annotations

import argparse
import json

import torch
import torch.nn.functional as F

from spark_cpt import fast_spark
from spark_cpt.fast_spark_check import run_model, text_batch
from spark_cpt.fp8_fusion_check import fp32_truth
from spark_cpt.fp8_truth_groups import by_group


def score(loss, grads, truth_loss, truth):
    want = torch.cat([truth[n].flatten() for n in truth])
    got = torch.cat([grads[n].flatten() for n in truth])
    groups = by_group(grads, truth)
    return {"loss_minus_truth": round(loss - truth_loss, 5),
            "cos": round(F.cosine_similarity(got, want, dim=0).item(), 4),
            "rel": round(((got - want).norm() / want.norm()).item(), 4),
            "worst_group_norm_ratio": round(max(v["norm_ratio"] for v in groups.values()), 3)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--text", required=True)
    parser.add_argument("--seeds", default="3,11,19,27,35,43,51,59")
    parser.add_argument("--layers", default="0,2,4,6")
    parser.add_argument("--fused", default="", help="FUSED overrides, e.g. rowwise=1,atomic_bwd=1")
    args = parser.parse_args()
    for item in filter(None, args.fused.split(",")):
        key, _, value = item.partition("=")
        fast_spark.FUSED[key] = value not in ("0", "")
    import production.amd.attention
    import terminus.spark as spark

    settings = [int(n) for n in args.layers.split(",")]
    rows = {n: [] for n in ["dense_fp8_reference", *settings]}
    for seed in map(int, args.seeds.split(",")):
        tokens, targets, layout = text_batch(args.text, f"{args.checkpoint}/tokenizer.json", 2, 4096, seed, bos=0)
        truth_loss, truth = fp32_truth(args.checkpoint, tokens, targets, layout)
        spark.attention = production.amd.attention.attention
        model = spark.load_spark_x26(args.checkpoint, device="cuda", dtype=torch.float32, attention_backend="rocm_aiter",
                                     linear_backend="rocm_fp8_te", max_seq_len=4096, vocab_size=65536,
                                     fused_fp8_producers=True).train()
        loss, reference = run_model(model, tokens, targets, layout)
        rows["dense_fp8_reference"].append(score(loss, reference, truth_loss, truth))
        fast_spark.install()
        fast_spark.mark_layers(model)
        for n in settings:
            fast_spark.BF16_FORWARD_LAYERS = n
            loss, grads = run_model(model, tokens, targets, layout)
            row = score(loss, grads, truth_loss, truth)
            if n == 0 and not fast_spark.FUSED["rowwise"]:
                diff = max((grads[k] - reference[k]).abs().max().item() for k in reference)
                row["max_abs_diff_vs_dense_reference"] = diff
            rows[n].append(row)
            del grads
        fast_spark.uninstall()
        print(json.dumps({"seed": seed, **{str(k): v[-1] for k, v in rows.items()}}), flush=True)
        del model, truth, reference
        torch.cuda.empty_cache()
    for key, values in rows.items():
        print(json.dumps({"summary": str(key), "min_cos": min(v["cos"] for v in values),
                          "mean_cos": round(sum(v["cos"] for v in values) / len(values), 4),
                          "max_worst_group_norm_ratio": max(v["worst_group_norm_ratio"] for v in values),
                          "mean_loss_minus_truth": round(sum(v["loss_minus_truth"] for v in values) / len(values), 5)}),
              flush=True)


if __name__ == "__main__":
    main()
