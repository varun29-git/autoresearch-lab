"""Spark-X2.6-4B as a teacher on the 65,536-piece tokenizer (RL_PLAN §2b).

The 4B shares Spark's 131,072-piece tokenizer, so ``transplant.py`` resizes it exactly as it resized
the 1.7B base: the 44,224 kept rows are copied bit for bit and each Indic row is the mean of the stock
rows that spell it. Teacher signal is used only on the kept rows (``rows=44224``); the Indic rows exist
so that the model can read our token ids at all.

Steps, each checked: download the Hub snapshot; require the 4B tokenizer to equal the 1.7B base
tokenizer (vocabulary and merges); transplant; compare our loader against the Hub modeling code on the
real weights (fp32, CPU); require the transplanted model's kept-row logits to equal the original's on a
prompt made only of kept pieces. Writes ``teacher.json`` next to the weights. ``--cleanup`` removes the
downloaded snapshot after a pass (the transplanted copy is all the RL chain needs).

    python -m spark_cpt.teacher_4b --output /data/spark_cpt/ckpt/x26-4b-65k-v5 \
        --tokenizer-dir /data/spark_cpt/tokenizer/v5 --base-snapshot <1.7B-Base snapshot dir>
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import torch

REPO = "XHToken/Spark-X2.6-4B"
KEPT_ROWS = 44224
PROMPT = ("<｜begin▁of▁sentence｜>Solve step by step: a train travels 120 km in 1.5 hours. "
          "What is its average speed in km/h? Then write a Python function that returns it.")


def same_tokenizer(a_dir, b_dir):
    a = json.loads((Path(a_dir) / "tokenizer.json").read_text())
    b = json.loads((Path(b_dir) / "tokenizer.json").read_text())
    return (a["model"]["vocab"] == b["model"]["vocab"] and a["model"]["merges"] == b["model"]["merges"]
            and [t["content"] for t in a["added_tokens"]] == [t["content"] for t in b["added_tokens"]])


def load(path, vocab, dtype=torch.float32):
    from spark_cpt.train import spark_dims
    from terminus.spark import load_spark_x26
    return load_spark_x26(path, dtype=dtype, vocab_size=vocab, attention_backend="sdpa_reference",
                          linear_backend="torch", quantize_activations=False, fp8_backward="bf16",
                          fp8_quantizer="torch", fp8_cache_weights=False, fused_pointwise=False, fused_qkv=False,
                          loss_backend="checkpoint", residual_dtype="fp32", max_seq_len=4096,
                          **spark_dims(path)).eval()


@torch.no_grad()
def forward(model, ids):
    return model(torch.tensor([ids]))["logits"][0].float()


def hub_parity(snapshot, ours_model, ids):
    """Max |logit difference| between our loader and the Hub ``modeling_spark`` on the same weights."""
    from transformers import AutoModelForCausalLM
    hub = AutoModelForCausalLM.from_pretrained(snapshot, trust_remote_code=True, torch_dtype=torch.float32).eval()
    with torch.no_grad():
        reference = hub(torch.tensor([ids]), use_cache=False).logits[0].float()
    del hub
    ours = forward(ours_model, ids)
    return float((ours - reference).abs().max()), float(reference.abs().max()), \
        float((ours.argmax(-1) == reference.argmax(-1)).float().mean())


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True)
    p.add_argument("--tokenizer-dir", required=True, help="directory holding the 65K tokenizer.json and id_map.json")
    p.add_argument("--base-snapshot", required=True, help="Spark-X2.6-1.7B-Base snapshot (tokenizer reference)")
    p.add_argument("--cache-dir", default="/data/models")
    p.add_argument("--revision", default="main")
    p.add_argument("--skip-hub-parity", action="store_true")
    p.add_argument("--cleanup", action="store_true")
    a = p.parse_args(argv)
    out = Path(a.output)
    if (out / "teacher.json").exists():
        print(json.dumps({"exists": str(out)})); return 0
    from huggingface_hub import snapshot_download
    snapshot = Path(snapshot_download(REPO, revision=a.revision, cache_dir=a.cache_dir,
                                      allow_patterns=["*.json", "*.safetensors", "*.py", "*.jinja", "*.txt"]))
    report = {"repo": REPO, "revision": snapshot.name}
    if not same_tokenizer(snapshot, a.base_snapshot):
        raise SystemExit("the 4B tokenizer differs from the 1.7B base tokenizer; the id map does not apply")
    report["tokenizer_matches_base"] = True

    if out.exists(): shutil.rmtree(out)
    subprocess.run([sys.executable, "-m", "spark_cpt.transplant", "--model-dir", str(snapshot),
                    "--tokenizer-dir", a.tokenizer_dir, "--output", str(out)], check=True)
    report["transplant"] = json.loads((out / "transplant.json").read_text())

    from tokenizers import Tokenizer
    stock = Tokenizer.from_file(str(snapshot / "tokenizer.json"))
    ours_tok = Tokenizer.from_file(str(out / "tokenizer.json"))
    id_map = json.loads((Path(a.tokenizer_dir) / "id_map.json").read_text())
    kept = torch.tensor(id_map["kept_spark_ids"])
    # The 65K tokenizer may split English differently (pruned pieces), so both models read the same
    # pieces: our ids, and the stock ids those kept rows came from.
    ours_ids = ours_tok.encode(PROMPT, add_special_tokens=False).ids
    if max(ours_ids) >= KEPT_ROWS:
        raise SystemExit("the parity prompt uses an Indic row")
    stock_ids = [int(id_map["kept_spark_ids"][i]) for i in ours_ids]
    if stock.decode(stock_ids, skip_special_tokens=False) != ours_tok.decode(ours_ids, skip_special_tokens=False):
        raise SystemExit("kept rows do not spell the same text in both tokenizers")

    original = load(snapshot, 131072)
    if not a.skip_hub_parity:
        diff, scale, top1 = hub_parity(snapshot, original, stock_ids)
        report["hub_parity"] = {"max_abs_logit_diff": diff, "max_abs_logit": scale, "top1_agreement": top1}
        if top1 < 0.99 or diff > 1e-2 * max(scale, 1.0):
            raise SystemExit(f"our loader disagrees with the Hub model: {report['hub_parity']}")
    reference = forward(original, stock_ids)[:, kept]
    top_stock = forward(original, stock_ids).argmax(-1)
    del original
    teacher = load(out, 65536)
    resized = forward(teacher, ours_ids)
    kept_diff = float((resized[:, :KEPT_ROWS] - reference).abs().max())
    in_kept = float(torch.isin(top_stock, kept).float().mean())
    report["kept_rows"] = {"max_abs_logit_diff": kept_diff, "stock_top1_in_kept_rows": in_kept,
                           "prompt_tokens": len(ours_ids)}
    if kept_diff > 1e-3:
        raise SystemExit(f"kept-row logits moved in the transplant: {kept_diff}")
    report["load"] = {"vocab_size": 65536, "teacher_rows": KEPT_ROWS}
    (out / "teacher.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    if a.cleanup:
        repo_dir = Path(a.cache_dir) / ("models--" + REPO.replace("/", "--"))
        shutil.rmtree(repo_dir, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
