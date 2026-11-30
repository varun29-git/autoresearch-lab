"""Per-language feed-forward neuron activity in Spark, to size dropped-script capacity.

Dropped scripts (Chinese, Japanese, Korean, Russian, Arabic) run through stock
Spark with its 131k tokenizer; English and the seven Indic languages run through
the v5 surgery checkpoint, which shares every transformer weight. For each layer
and neuron we record mean |gelu(gate) * up| (the input to down_proj) and the
fraction of tokens with a positive gate. BOS positions are excluded.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

BOS = 0
DROPPED = ("zh", "ja", "ko", "ru", "ar")
TARGET = ("en", "hi", "bn", "gu", "kn", "mr", "ta", "te")


def documents(path, key):
    groups = defaultdict(list)
    for line in open(path, encoding="utf-8"):
        row = json.loads(line); groups[row[key]].append(row["text"])
    return groups


@torch.no_grad()
def measure(model_dir, texts_by_language, token_budget, max_length):
    tokenizer = Tokenizer.from_file(str(Path(model_dir) / "tokenizer.json"))
    model = AutoModelForCausalLM.from_pretrained(model_dir, trust_remote_code=True,
                                                 dtype=torch.bfloat16).cuda().eval()
    layers = model.model.layers; width = layers[0].mlp.down_proj.in_features
    state = {}

    def hooks(index):
        def gate(_, __, output):
            state["gate"][index] += (output[0, 1:] > 0).sum(0, dtype=torch.float64)
        def down(_, inputs):
            state["energy"][index] += inputs[0][0, 1:].float().abs().sum(0, dtype=torch.float64)
        return gate, down

    handles = []
    for index, layer in enumerate(layers):
        gate, down = hooks(index)
        handles.append(layer.mlp.gate_proj.register_forward_hook(gate))
        handles.append(layer.mlp.down_proj.register_forward_pre_hook(down))
    results = {}
    for language, texts in sorted(texts_by_language.items()):
        state["gate"] = torch.zeros(len(layers), width, dtype=torch.float64, device="cuda")
        state["energy"] = torch.zeros(len(layers), width, dtype=torch.float64, device="cuda")
        tokens = 0; start = time.time()
        for text in texts:
            ids = [BOS] + tokenizer.encode(text, add_special_tokens=False).ids[: max_length - 1]
            if len(ids) < 16: continue
            model(torch.tensor([ids], device="cuda"), use_cache=False)
            tokens += len(ids) - 1
            if tokens >= token_budget: break
        results[language] = {"tokens": tokens, "energy": (state["energy"] / tokens).cpu().numpy(),
                             "positive_gate": (state["gate"] / tokens).cpu().numpy()}
        print(json.dumps({"model": Path(model_dir).name, "language": language, "tokens": tokens,
                          "seconds": round(time.time() - start, 1)}), flush=True)
    for handle in handles: handle.remove()
    del model; torch.cuda.empty_cache()
    return results


def analyse(results):
    energy = {k: v["energy"] for k, v in results.items()}
    layers, width = energy["en"].shape; total = layers * width
    target = np.stack([energy[k] for k in TARGET])
    dropped = np.stack([energy[k] for k in DROPPED])
    target_max = target.max(0); dropped_max = dropped.max(0)
    ratio = dropped_max / np.maximum(target_max, 1e-12)
    median = np.median(target_max, axis=1, keepdims=True)
    idle = target_max < 0.1 * median
    report = {"neurons": int(total), "layers": int(layers), "width": int(width),
              "tokens": {k: v["tokens"] for k, v in results.items()}}
    for threshold in (2, 3, 5, 10):
        mask = ratio > threshold
        report[f"dropped_over_target_gt_{threshold}x"] = {
            "neurons": int(mask.sum()), "share": round(float(mask.mean()), 5),
            "per_layer": mask.sum(1).astype(int).tolist(),
            "share_of_dropped_energy": round(float((dropped_max * mask).sum() / dropped_max.sum()), 4)}
    report["idle_on_all_targets_lt_0.1x_layer_median"] = {
        "neurons": int(idle.sum()), "share": round(float(idle.mean()), 5), "per_layer": idle.sum(1).astype(int).tolist(),
        "of_which_dropped_specific_gt_3x": int((idle & (ratio > 3)).sum())}
    for language in DROPPED:
        own = energy[language] / np.maximum(target_max, 1e-12)
        report[f"{language}_specific_gt_5x"] = int((own > 5).sum())
    probability = np.stack([results[k]["positive_gate"] for k in TARGET + DROPPED])
    normalised = probability / np.maximum(probability.sum(0, keepdims=True), 1e-12)
    entropy = -(normalised * np.log(np.maximum(normalised, 1e-12))).sum(0)
    top = normalised.argmax(0)
    low = entropy < np.quantile(entropy, 0.01)
    report["lape_lowest_1pct_entropy"] = {
        "neurons": int(low.sum()),
        "top_language_counts": {lang: int((low & (top == i)).sum()) for i, lang in enumerate(TARGET + DROPPED)}}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", required=True); parser.add_argument("--surgery", required=True)
    parser.add_argument("--eval-set", required=True); parser.add_argument("--dropped", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--tokens", type=int, default=400_000); parser.add_argument("--max-length", type=int, default=2048)
    args = parser.parse_args()
    dropped = documents(args.dropped, "language")
    target = documents(args.eval_set, "language")
    results = measure(args.original, {k: dropped[k] for k in DROPPED}, args.tokens, args.max_length)
    results |= measure(args.surgery, {k: target[k] for k in TARGET}, args.tokens, args.max_length)
    output = Path(args.output); output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "activity.npz", **{f"{k}_{m}": v[m] for k, v in results.items()
                                                    for m in ("energy", "positive_gate")})
    report = analyse(results)
    (output / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__": main()
