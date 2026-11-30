#!/bin/bash
# Bodhan FP8 translation on L40S — full 7-language run from S3.
set -x
export HF_TOKEN=$(cat /tmp/hf_token)
python3 -m pip install -q --upgrade pip
python3 -m pip install -q "vllm==0.31.0" "transformers>=5.17" datasets accelerate sentencepiece protobuf awscli
aws s3 cp s3://sias-indic-pipeline/code/pipeline.tar.gz /tmp/pipeline.tar.gz
mkdir -p /tmp/work && tar xzf /tmp/pipeline.tar.gz -C /tmp/work
aws s3 sync s3://sias-indic-pipeline/data/cascade_indic /tmp/work/cascade_indic
python3 /tmp/work/pipeline/translate_worker.py \
  --data-root /tmp/work/cascade_indic \
  --outdir /tmp/work/translated \
  --quant fp8
aws s3 sync /tmp/work/translated s3://sias-indic-pipeline/output/l40s_full
echo "L40S FULL RUN DONE"
