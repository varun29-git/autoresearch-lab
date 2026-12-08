"""Download the release HF checkpoint and write the parent ``.pt`` for Terminus 1.1.

The release artifact is a Hugging Face directory (``model.safetensors`` plus
config, tokenizer and template). ``train_rft.load_parent`` expects a ``.pt``
with a ``model`` state dict, so this tool downloads the directory, verifies the
published SHA-256, loads the Spark model on CPU, and writes that state dict.
It never trains and never launches a VM.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

BUCKET = "nemotron-training-data-us-east-1"
RELEASE_PREFIX = "spark-cpt/antidoom-opd-20261206/release-format-20261206/model/"
MODEL_SHA256 = "9b342bcbe528c4ad6c0d1736afd8776599379e9a3393589f8084fce0e11e1607"


def download(bucket, prefix, output):
    import boto3
    s3 = boto3.client("s3")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    paginator = s3.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            if key.endswith("/"):
                continue
            name = key[len(prefix):]
            target = output / name
            target.parent.mkdir(parents=True, exist_ok=True)
            s3.download_file(bucket, key, str(target))
    return output


def verify(output):
    path = Path(output) / "model.safetensors"
    if not path.is_file():
        raise ValueError("model.safetensors missing from " + str(output))
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    actual = digest.hexdigest()
    if actual != MODEL_SHA256:
        raise ValueError("model.safetensors sha256 mismatch: " + actual)
    return actual


def convert(init, weights, context=32768):
    import torch
    from spark_cpt.train import spark_dims
    from terminus.spark import load_spark_x26
    # Match ``build_model``'s bf16 construction so the saved state dict has the
    # same keys and buffer shapes as the model that will load it.
    model = load_spark_x26(
        init, device="cpu", dtype=torch.bfloat16,
        attention_backend="sdpa_reference", max_seq_len=context + 8,
        vocab_size=65536, **spark_dims(init),
        linear_backend="torch", quantize_activations=False,
        fp8_backward="bf16", fp8_quantizer="torch", fp8_cache_weights=False)
    payload = {"model": model.state_dict()}
    temporary = Path(weights).with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(weights)
    return weights


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--bucket", default=BUCKET)
    parser.add_argument("--prefix", default=RELEASE_PREFIX)
    parser.add_argument("--init", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--context", type=int, default=32768)
    parser.add_argument("--skip-download", action="store_true")
    args = parser.parse_args(argv)
    if not args.skip_download:
        download(args.bucket, args.prefix, args.init)
    digest = verify(args.init)
    convert(args.init, args.weights, context=args.context)
    print(json.dumps(dict(init=str(args.init), weights=str(args.weights),
                          model_sha256=digest)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
