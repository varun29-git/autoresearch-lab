"""Resize a Spark-X2.6-1.7B checkpoint to the grafted 65,536-piece tokenizer.

Kept Spark rows are copied bit-for-bit. Each new row is the plain mean of the
original Spark rows that stock Spark uses to spell the new piece. Embeddings are
tied, so the output head follows. Every other tensor is copied unchanged.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

EMBEDDING = "model.embedding.weight"
CODE_FILES = ("configuration_spark.py", "modeling_spark.py", "generation_config.json",
              "chat_template.jinja")


def load_state(model_dir):
    index = model_dir / "model.safetensors.index.json"
    if index.exists():
        files = sorted(set(json.loads(index.read_text())["weight_map"].values()))
    else:
        files = ["model.safetensors"]
    state = {}
    for name in files:
        state.update(load_file(str(model_dir / name)))
    return state


def resized_embedding(weight, id_map):
    kept = torch.tensor(id_map["kept_spark_ids"], dtype=torch.long)
    rows = len(id_map["kept_spark_ids"]) + len(id_map["new"])
    out = torch.empty((rows, weight.shape[1]), dtype=weight.dtype)
    out[: len(kept)] = weight[kept]
    source = weight.float()
    for entry in id_map["new"]:
        ids = torch.tensor(entry["constituents"], dtype=torch.long)
        out[entry["id"]] = source[ids].mean(dim=0).to(weight.dtype)
    if not torch.equal(out[: len(kept)], weight[kept]):
        raise RuntimeError("kept rows changed")
    return out


def remap_tokenizer_config(config, old_to_new):
    decoder = config.get("added_tokens_decoder")
    if decoder:
        config["added_tokens_decoder"] = {str(old_to_new[int(k)]): v for k, v in decoder.items()
                                          if int(k) in old_to_new}
    return config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--tokenizer-dir", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    model_dir, tok_dir, out = Path(args.model_dir), Path(args.tokenizer_dir), Path(args.output)
    out.mkdir(parents=True, exist_ok=False)

    id_map = json.loads((tok_dir / "id_map.json").read_text(encoding="utf-8"))
    old_to_new = {old: new for new, old in enumerate(id_map["kept_spark_ids"])}
    state = load_state(model_dir)
    original = state[EMBEDDING]
    state[EMBEDDING] = resized_embedding(original, id_map).contiguous()
    vocab = state[EMBEDDING].shape[0]
    save_file(state, str(out / "model.safetensors"), metadata={"format": "pt"})

    config = json.loads((model_dir / "config.json").read_text())
    config["vocab_size"] = vocab
    for key in ("bos_token_id", "eos_token_id", "pad_token_id"):
        if config.get(key) is not None:
            config[key] = old_to_new[config[key]]
    (out / "config.json").write_text(json.dumps(config, indent=2))
    for name in CODE_FILES:
        if (model_dir / name).exists():
            shutil.copy2(model_dir / name, out / name)
    shutil.copy2(tok_dir / "tokenizer.json", out / "tokenizer.json")
    if (model_dir / "special_tokens_map.json").exists():
        shutil.copy2(model_dir / "special_tokens_map.json", out / "special_tokens_map.json")
    if (model_dir / "tokenizer_config.json").exists():
        tok_config = json.loads((model_dir / "tokenizer_config.json").read_text())
        (out / "tokenizer_config.json").write_text(
            json.dumps(remap_tokenizer_config(tok_config, old_to_new), indent=2, ensure_ascii=False))
    report = {
        "source": str(model_dir),
        "original_rows": original.shape[0],
        "vocab_size": vocab,
        "kept_rows": len(id_map["kept_spark_ids"]),
        "new_rows": len(id_map["new"]),
        "new_row_init": "plain mean of stock Spark constituent rows",
        "kept_rows_bit_exact": True,
        "mean_norm_kept": float(state[EMBEDDING][: len(old_to_new)].float().norm(dim=1).mean()),
        "mean_norm_new": float(state[EMBEDDING][len(old_to_new):].float().norm(dim=1).mean()),
    }
    (out / "transplant.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
