"""Generate machine-readable matrix inventory for the 3 foundation candidates.

Reads config.json + safetensors headers (via HF range requests) — no full weight download.
Outputs per model: model_matrix_inventory.csv, model_parameter_breakdown.json,
model_architecture_audit.md, model_memory_audit.json, model_compute_audit.json.
"""
import csv
import json
import os
import struct
import sys
import urllib.request

MODELS = {
    "qwen3": {
        "repo": "Qwen/Qwen3-1.7B-Base",
        "config": "models/Qwen_Qwen3-1.7B-Base_config.json",
        "weights": "model.safetensors",
    },
    "spark": {
        "repo": "XHToken/Spark-X2.6-1.7B-Base",
        "config": None,  # fetched live
        "weights": "model-00001-of-00002.safetensors,model-00002-of-00002.safetensors",
    },
    "minicpm5": {
        "repo": "openbmb/MiniCPM5-2B-Base",
        "config": "models/openbmb_MiniCPM5-2B-Base_config.json",
        "weights": "model.safetensors",
    },
}
ROOT = "/Users/varundaiya/CI-1/Alternate direction"
OUT = os.path.join(ROOT, "analysis")
os.makedirs(OUT, exist_ok=True)


def hf_get(url, start, end):
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(req) as r:
        return r.read()


def safetensors_header(repo, filename):
    url = f"https://huggingface.co/{repo}/resolve/main/{filename}"
    head = hf_get(url, 0, 7)
    n = struct.unpack("<Q", head)[0]
    raw = hf_get(url, 8, 8 + n - 1)
    return json.loads(raw)


def config_for(model):
    m = MODELS[model]
    if m["config"]:
        return json.load(open(os.path.join(ROOT, m["config"])))
    return json.loads(hf_get(f"https://huggingface.co/{m['repo']}/raw/main/config.json", 0, 20000).decode("utf-8", "replace"))


DTYPE_BYTES = {"F32": 4, "F16": 2, "BF16": 2, "F64": 8, "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1}


def main():
    for model in MODELS:
        cfg = config_for(model)
        header = {}
        for wf in MODELS[model]["weights"].split(","):
            header.update(safetensors_header(MODELS[model]["repo"], wf))
        rows = []
        total_params = 0
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            shape = meta["shape"]
            dtype = meta["dtype"]
            params = 1
            for d in shape:
                params *= d
            total_params += params
            rows.append({
                "name": name,
                "layer": next((int(p) for p in name.split(".") if p.isdigit()), -1),
                "shape": "x".join(map(str, shape)),
                "dtype": dtype,
                "parameters": params,
                "bytes": params * DTYPE_BYTES.get(dtype, 2),
            })
        rows.sort(key=lambda r: (r["layer"], r["name"]))
        csv_path = os.path.join(OUT, f"{model}_matrix_inventory.csv")
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        breakdown = {
            "total_parameters": total_params,
            "total_tensors": len(rows),
            "hidden_size": cfg.get("hidden_size"),
            "num_hidden_layers": cfg.get("num_hidden_layers"),
            "num_attention_heads": cfg.get("num_attention_heads"),
            "num_key_value_heads": cfg.get("num_key_value_heads"),
            "intermediate_size": cfg.get("intermediate_size"),
            "vocab_size": cfg.get("vocab_size"),
            "tie_word_embeddings": cfg.get("tie_word_embeddings"),
            "bytes_total": sum(r["bytes"] for r in rows),
        }
        json.dump(breakdown, open(os.path.join(OUT, f"{model}_parameter_breakdown.json"), "w"), indent=1)
        # compute + memory audits
        h = cfg["hidden_size"]
        L = cfg["num_hidden_layers"]
        V = cfg["vocab_size"]
        inter = cfg["intermediate_size"]
        emb_params = V * h
        non_emb = total_params - emb_params
        flops_tok = 2 * non_emb  # forward FLOPs/token ≈ 2N (non-embedding)
        head_flops = 2 * V * h
        mem = {
            "embedding_params": emb_params,
            "non_embedding_params": non_emb,
            "forward_flops_per_token_non_embedding": flops_tok,
            "forward_flops_per_token_lm_head": head_flops,
            "forward_flops_per_token_total": flops_tok + head_flops,
            "backward_flops_per_token_estimate": 2 * (flops_tok + head_flops),
            "kv_bytes_per_token_per_layer": 2 * cfg["num_key_value_heads"] * cfg.get("head_dim", h // cfg["num_attention_heads"]) * 2,
            "kv_bytes_per_token_all_layers": L * 2 * cfg["num_key_value_heads"] * cfg.get("head_dim", h // cfg["num_attention_heads"]) * 2,
        }
        json.dump(mem, open(os.path.join(OUT, f"{model}_compute_audit.json"), "w"), indent=1)
        mem_audit = {
            "weights_bf16_gb": round(total_params * 2 / 1e9, 3),
            "weights_fp8_gb": round(total_params * 1 / 1e9, 3),
            "weights_ternary_2bit_gb": round(total_params * 0.25 / 1e9, 3),
            "embedding_bf16_gb": round(emb_params * 2 / 1e9, 3),
            "embedding_int8_gb": round(emb_params / 1e9, 3),
            "embedding_int4_gb": round(emb_params * 0.5 / 1e9, 3),
            "kv_per_1k_tokens_gb": round(L * 2 * cfg["num_key_value_heads"] * cfg.get("head_dim", h // cfg["num_attention_heads"]) * 2 * 1000 / 1e9, 4),
            "kv_per_4k_tokens_gb": round(L * 2 * cfg["num_key_value_heads"] * cfg.get("head_dim", h // cfg["num_attention_heads"]) * 2 * 4000 / 1e9, 4),
        }
        json.dump(mem_audit, open(os.path.join(OUT, f"{model}_memory_audit.json"), "w"), indent=1)
        with open(os.path.join(OUT, f"{model}_architecture_audit.md"), "w") as f:
            f.write(f"# {model} architecture audit\n\n```json\n{json.dumps(cfg, indent=1)}\n```\n")
        print(f"{model}: params={total_params/1e9:.3f}B, emb={emb_params/1e6:.0f}M, "
              f"weights={mem_audit['weights_bf16_gb']}GB bf16, kv/1k={mem_audit['kv_per_1k_tokens_gb']}GB")


if __name__ == "__main__":
    main()
