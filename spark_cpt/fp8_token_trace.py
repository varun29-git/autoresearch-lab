"""Trace one token through Spark: embedding norm, residual RMS and norm-input RMS per layer, truth versus FP8."""
from __future__ import annotations

import argparse
import json

import torch

from spark_cpt import fp8_split_probe as split
from spark_cpt.fast_spark_check import PLAIN, text_batch


def trace(model, tokens, layout, flat, autocast):
    records, hooks = {}, []
    for index, layer in enumerate(model.layers):
        def pre(module, args, index=index):
            hidden = args[0].detach().float().reshape(-1, args[0].shape[-1])
            row = hidden[flat]
            rms = hidden.square().mean(-1).sqrt()
            records.setdefault(index, {}).update(
                resid_rms=float(f"{row.square().mean().sqrt().item():.4g}"), resid_amax=float(f"{row.abs().max().item():.4g}"),
                resid_argmax_dim=int(row.abs().argmax().item()), all_tokens_rms_median=float(f"{rms.median().item():.4g}"),
                all_tokens_rms_max=float(f"{rms.max().item():.4g}"), all_tokens_rms_argmax=int(rms.argmax().item()))
        hooks.append(layer.register_forward_pre_hook(pre))
        for name, module in layer.named_modules():
            if name.endswith(("o_proj", "down_proj")):
                def post(module, inputs, output, index=index, name=name):
                    value = output if not isinstance(output, tuple) else output[0]
                    records.setdefault(index, {})[f"{name}_out_rms"] = float(f"{value.detach().float().reshape(-1, value.shape[-1])[flat].square().mean().sqrt().item():.4g}")
                hooks.append(module.register_forward_hook(post))
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
        model(tokens, return_logits=False, document_layout=layout)
    for hook in hooks:
        hook.remove()
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--text", required=True)
    parser.add_argument("--flat", type=int, default=7317)
    args = parser.parse_args()
    import production.amd.attention
    import terminus.kernels
    import terminus.spark as spark
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(f"{args.checkpoint}/tokenizer.json")
    tokens, targets, layout = text_batch(args.text, f"{args.checkpoint}/tokenizer.json", 2, 4096, 3)
    flat_tokens = tokens.reshape(-1)
    token = int(flat_tokens[args.flat])
    context = flat_tokens[args.flat - 12:args.flat + 3].tolist()
    print(json.dumps({"token": token, "piece": tokenizer.id_to_token(token), "context": tokenizer.decode(context),
                      "context_pieces": [tokenizer.id_to_token(t) for t in context]}, ensure_ascii=False), flush=True)

    spark.attention = terminus.kernels.attention
    exact = spark.load_spark_x26(args.checkpoint, device="cuda", dtype=torch.float32, attention_backend="sdpa_reference",
                                 linear_backend="torch", max_seq_len=4096, vocab_size=65536, residual_dtype="fp32",
                                 loss_backend="checkpoint", **PLAIN).eval()
    embedding = exact.tok_embeddings.weight.detach().float()
    norms = embedding.norm(dim=-1)
    print(json.dumps({"embedding_norm": round(norms[token].item(), 4), "embedding_norm_median": round(norms.median().item(), 4),
                      "embedding_norm_p01": round(norms.quantile(0.01).item(), 4),
                      "rank_from_smallest": int((norms < norms[token]).sum().item()),
                      "norm_eps": getattr(exact.layers[0].attn_norm, "eps", None)}), flush=True)
    truth = trace(exact, tokens, layout, args.flat, autocast=False)
    del exact
    torch.cuda.empty_cache()
    spark.attention = production.amd.attention.attention
    model = spark.load_spark_x26(args.checkpoint, device="cuda", dtype=torch.float32, attention_backend="rocm_aiter",
                                 linear_backend="torch", max_seq_len=4096, vocab_size=65536, **PLAIN).eval()
    split.MODE.update({"fwd": True, "dgrad": True, "wgrad": True})
    split.install(model, 0)
    fp8 = trace(model, tokens, layout, args.flat, autocast=True)
    for index in sorted(truth):
        print(json.dumps({"layer": index, "truth": truth[index], "fp8": fp8[index]}), flush=True)


if __name__ == "__main__":
    main()
