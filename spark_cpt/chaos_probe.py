"""Is Spark's per-batch gradient well defined? All-FP32 truth versus a rerun and versus copies whose weights are
perturbed by a relative 1e-6 / 1e-4 (a few FP32 ulps / BF16-level), plus the tokens that dominate the
truth gradient and its perturbation sensitivity at the first layer input."""
from __future__ import annotations

import argparse
import json

import torch
import torch.nn.functional as F

from spark_cpt.fast_spark_check import PLAIN, text_batch


def load(checkpoint, scale, seed):
    import terminus.kernels
    import terminus.spark as spark

    spark.attention = terminus.kernels.attention
    model = spark.load_spark_x26(checkpoint, device="cuda", dtype=torch.float32, attention_backend="sdpa_reference",
                                 linear_backend="torch", max_seq_len=4096, vocab_size=65536, residual_dtype="fp32",
                                 loss_backend="checkpoint", **PLAIN).train()
    if scale:
        generator = torch.Generator(device="cuda").manual_seed(seed)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.mul_(1 + scale * torch.randn(parameter.shape, device="cuda", generator=generator))
    return model


def run(model, tokens, targets, layout):
    captured = {}

    def pre(module, args):
        args[0].register_hook(lambda g: captured.__setitem__("layer0", g.detach().float().reshape(-1, g.shape[-1]).clone()))

    hook = model.layers[0].register_forward_pre_hook(pre)
    model.zero_grad(set_to_none=True)
    result = model(tokens, targets, return_logits=False, document_layout=layout)
    loss = result["loss_sum"] / result["loss_tokens"]
    loss.backward()
    hook.remove()
    grads = torch.cat([p.grad.detach().float().flatten() for _, p in model.named_parameters() if p.grad is not None])
    return loss.item(), grads, captured["layer0"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--text", required=True)
    parser.add_argument("--seeds", default="3,11,35,43")
    args = parser.parse_args()
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(f"{args.checkpoint}/tokenizer.json")
    print(json.dumps({"allow_tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
                      "float32_matmul_precision": torch.get_float32_matmul_precision(),
                      "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32}), flush=True)
    for seed in map(int, args.seeds.split(",")):
        tokens, targets, layout = text_batch(args.text, f"{args.checkpoint}/tokenizer.json", 2, 4096, seed)
        flat_tokens = tokens.reshape(-1).tolist()
        runs = {}
        for label, scale in (("truth", 0.0), ("rerun", 0.0), ("perturb_1e-6", 1e-6), ("perturb_1e-4", 1e-4)):
            model = load(args.checkpoint, scale, seed + 1000)
            runs[label] = run(model, tokens, targets, layout)
            del model
            torch.cuda.empty_cache()
        loss, want, layer0 = runs["truth"]
        token_norms = layer0.norm(dim=-1)
        top = token_norms.topk(3)
        row = {"seed": seed, "truth_loss": round(loss, 6), "truth_grad_norm": float(f"{want.norm().item():.4g}"),
               "top_tokens_share_of_layer0_grad": round((top.values.square().sum() / token_norms.square().sum()).item(), 4),
               "top_tokens": [{"flat": i, "piece": tokenizer.decode(flat_tokens[max(0, i - 6):i + 1]), "norm": float(f"{v:.3g}"),
                               "median_norm": float(f"{token_norms.median().item():.3g}")}
                              for v, i in zip(top.values.tolist(), top.indices.tolist())]}
        for label in ("rerun", "perturb_1e-6", "perturb_1e-4"):
            other_loss, got, other0 = runs[label]
            delta = (other0 - layer0).norm(dim=-1)
            worst = int(delta.argmax())
            row[label] = {"loss_delta": float(f"{other_loss - loss:.3g}"),
                          "cos": round(F.cosine_similarity(got, want, dim=0).item(), 4),
                          "rel": round(((got - want).norm() / want.norm()).item(), 4),
                          "norm_ratio": round((got.norm() / want.norm()).item(), 4),
                          "worst_token": worst, "worst_token_share": round((delta[worst] ** 2 / delta.square().sum()).item(), 4)}
        print(json.dumps(row, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
