"""Chat-vector merge: CPT weights plus lambda times (Spark post-trained minus Spark base).

Both Spark checkpoints are the 65,536-piece transplants (``base-65k-v5``, ``post-65k-v5``),
so every tensor, embeddings included, lines up with the CPT run: a new token row of each
is the mean of its stock constituents, and its delta is the mean of theirs. Spark
safetensors go through the trainer's own name mapping (renames and a gate/up concat, both
linear), so the delta is taken in the trainer's parameter space.

Writes, per lambda, ``merged-l<lambda>.pt`` (``{"model", "state", "contract"}``; the SFT
trainer starts from it with ``--continue-from ... --weights-only``) and optionally a Spark
safetensors directory (``--hf``) for generation evals and export. ``REPORT.json`` has, per
tensor group, the chat-vector size relative to the weights, and the cosine between the CPT
drift (CPT minus base) and the chat vector: near zero means CPT moved orthogonally to what
post-training changed, strongly negative means CPT undid part of it.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch

from terminus.spark import _map_spark_state_dict, _resolve_checkpoints, spark_x26_1_7b_config

CONFIG = dict(vocab_size=65_536)
HF_FILES = ("config.json", "configuration_spark.py", "modeling_spark.py", "generation_config.json",
            "chat_template.jinja", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")


def spark_state(path):
    from safetensors.torch import load_file
    state = {}
    for checkpoint in _resolve_checkpoints(path):
        state.update(load_file(str(checkpoint)))
    return {k: v.float() for k, v in _map_spark_state_dict(state, spark_x26_1_7b_config(**CONFIG)).items()}


def group_of(name):
    if name == "tok_embeddings.weight":
        return "embeddings"
    if name.startswith("layers."):
        return "norms" if name.endswith("norm.weight") else name.split(".")[2]
    return "final_norm"


def merge(cpt, base, post, lam, skip=(), spark_rows=None):
    """``spark_rows``: embedding rows below it are Spark's own; rows from it on (the grafted
    Indic pieces, trained in CPT) keep their CPT values instead of an averaged delta."""
    out = {}
    for name, weight in cpt.items():
        if name not in base or any(name.startswith(s) for s in skip):
            out[name] = weight.clone()
        else:
            out[name] = weight.float() + lam * (post[name] - base[name])
            if spark_rows is not None and name == "tok_embeddings.weight":
                out[name][spark_rows:] = weight[spark_rows:].float()
    return out


def report(cpt, base, post):
    groups = {}
    for name in base:
        g = groups.setdefault(group_of(name), {"vector": 0.0, "weights": 0.0, "drift": 0.0, "dot": 0.0})
        vector, drift = post[name] - base[name], cpt[name].float() - base[name]
        g["vector"] += float(vector.pow(2).sum()); g["weights"] += float(base[name].pow(2).sum())
        g["drift"] += float(drift.pow(2).sum()); g["dot"] += float((vector * drift).sum())
    return {k: {"chat_vector_relative": round((g["vector"] / g["weights"]) ** .5, 5),
                "cpt_drift_relative": round((g["drift"] / g["weights"]) ** .5, 5),
                "cosine_drift_vs_chat_vector": round(g["dot"] / max((g["vector"] * g["drift"]) ** .5, 1e-30), 4)}
            for k, g in sorted(groups.items())}


def to_spark(state, config):
    """Trainer names back to Spark safetensors names (inverse of ``_map_spark_state_dict``)."""
    out = {"model.embedding.weight": state["tok_embeddings.weight"], "model.norm.weight": state["norm.weight"]}
    for i in range(config.n_layers):
        s, t = f"model.layers.{i}", f"layers.{i}"
        out[f"{s}.self_attn.q_k_v_proj.weight"] = state[f"{t}.attn.qkv_proj.weight"]
        out[f"{s}.self_attn.g_proj.weight"] = state[f"{t}.attn.g_proj.weight"]
        out[f"{s}.self_attn.out_proj.weight"] = state[f"{t}.attn.o_proj.weight"]
        gate, up = state[f"{t}.ffn.gate_up_proj.weight"].chunk(2, dim=0)
        out[f"{s}.mlp.gate_proj.weight"], out[f"{s}.mlp.up_proj.weight"] = gate, up
        out[f"{s}.mlp.down_proj.weight"] = state[f"{t}.ffn.down_proj.weight"]
        out[f"{s}.input_layernorm.weight"] = state[f"{t}.attn_norm.weight"]
        out[f"{s}.post_attention_layernorm.weight"] = state[f"{t}.ffn_norm.weight"]
    return {k: v.to(torch.bfloat16).contiguous() for k, v in out.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cpt", required=True, help="trainer checkpoint (.pt) of the CPT run")
    parser.add_argument("--base", required=True, help="Spark base, 65K transplant directory")
    parser.add_argument("--post", required=True, help="Spark post-trained, 65K transplant directory")
    parser.add_argument("--lambdas", default="0.5,1.0")
    parser.add_argument("--keep-cpt", default="", help="comma-separated name prefixes left at CPT values "
                        "(e.g. tok_embeddings.weight)")
    parser.add_argument("--cpt-new-rows", action="store_true", help="grafted embedding rows (from the "
                        "transplant's kept_rows on) keep CPT values")
    parser.add_argument("--hf", action="store_true", help="also write Spark safetensors directories")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    loaded = torch.load(args.cpt, map_location="cpu", weights_only=False, mmap=True)
    cpt = {k: v.float() for k, v in loaded["model"].items()}
    spark_rows = json.loads((Path(args.base) / "transplant.json").read_text())["kept_rows"] if args.cpt_new_rows else None
    base, post = spark_state(args.base), spark_state(args.post)
    if base.keys() != post.keys() or not set(base) <= set(cpt):
        raise ValueError(f"tensors differ: missing from CPT {sorted(set(base) - set(cpt))[:5]}")
    for name in base:
        if cpt[name].shape != base[name].shape or post[name].shape != base[name].shape:
            raise ValueError(f"shape mismatch at {name}")
    init = (loaded.get("contract") or {}).get("init")
    summary = {"cpt": args.cpt, "cpt_init": init, "base": args.base, "post": args.post,
               "cpt_tokens": loaded.get("state", {}).get("tokens"), "keep_cpt": args.keep_cpt,
               "cpt_new_rows_from": spark_rows,
               "init_matches_base": bool(init) and Path(init).resolve() == Path(args.base).resolve(),
               "groups": report(cpt, base, post), "outputs": {}}
    skip = tuple(s for s in args.keep_cpt.split(",") if s)
    config = spark_x26_1_7b_config(**CONFIG)
    for lam in (float(x) for x in args.lambdas.split(",")):
        merged = merge(cpt, base, post, lam, skip, spark_rows)
        suffix = f"l{lam:g}" + ("-newrows" if spark_rows else "")
        path = out / f"merged-{suffix}.pt"
        torch.save({"model": merged, "state": {"update": 0, "tokens": 0, "content_tokens": 0},
                    "contract": {"train_rows_from": None, "chat_vector": {"lambda": lam, **{k: summary[k] for k in
                                 ("cpt", "base", "post", "keep_cpt")}}}}, path)
        summary["outputs"][suffix] = {"pt": str(path)}
        if args.hf:
            from safetensors.torch import save_file
            directory = out / f"hf-{suffix}"; directory.mkdir(exist_ok=True)
            save_file(to_spark(merged, config), str(directory / "model.safetensors"), metadata={"format": "pt"})
            for name in HF_FILES:
                if (Path(args.post) / name).exists():
                    shutil.copy2(Path(args.post) / name, directory / name)
            summary["outputs"][suffix]["hf"] = str(directory)
        print(json.dumps({"lambda": lam, "written": str(path)}), flush=True)
    report_name = "REPORT-newrows.json" if spark_rows else "REPORT.json"
    (out / report_name).write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary["groups"], indent=1))


if __name__ == "__main__":
    main()
