# Terminus 1.1 host-ready checklist

**Status:** the code bundle and pilot data are staged; the 2×MI300X host is not
provisioned yet. This file is the handoff for the moment the host is up.

## Already staged

| Artifact | Location |
|---|---|
| Code bundle (2.0 MB, no data/checkpoints) | `s3://sias-indic-pipeline/scratch/terminus11-20261208/code.tar.gz` |
| Release checkpoint (3.4 GB, 8 files) | `s3://nemotron-training-data-us-east-1/spark-cpt/antidoom-opd-20261206/release-format-20261206/model/` |
| Rendered pilot rows | `s3://nemotron-training-data-us-east-1/spark-cpt/sft-render-20261127*/rows/` |

The release checkpoint SHA-256 is
`9b342bcbe528c4ad6c0d1736afd8776599379e9a3393589f8084fce0e11e1607`.

## When the host is up

1. Confirm exactly two MI300X devices and ROCm PyTorch:

   ```bash
   rocm-smi --showproductname
   python3 -c "import torch; print(torch.__version__, torch.version.hip, torch.cuda.device_count())"
   ```

2. Confirm read access to both S3 buckets (or set `AWS_PROFILE`).

3. Bootstrap and run:

   ```bash
   WORKDIR=/data/terminus11 bash terminus_1_1/bootstrap_host.sh
   ```

   If the repository is already on the host:

   ```bash
   SCALE=2.5 BATCH_RECORDS=8 MAX_RFT_UPDATES=4 \
     WORKDIR=/data/terminus11 bash terminus_1_1/run_mi300x.sh
   ```

4. Watch the run:

   ```bash
   tail -f /data/terminus11/logs/*.log
   cat /data/terminus11/campaign/qualification/native-receipt.json
   cat /data/terminus11/campaign/run/events.jsonl
   ```

## Gates

- The script stops if the host is not exactly 2×MI300X, if the checkpoint SHA
  differs, if pilot admission fails, or if the native receipt fails.
- A failed qualification never produces a passing receipt.
- The human authorizes the paid run; the script never provisions a VM and never
  uses H100.

## Expected first signal

- About 1,094 admitted records: 186 math, 186 repo, 186 agent, 350 Indic,
  186 general.
- Four bounded RFT updates with eight records per update.
- One durable checkpoint and one `events.jsonl` entry per update.

## If the host has no AWS CLI

Use the presigned code URL from the workstation:

```bash
CODE_URL="$(aws s3 presign s3://sias-indic-pipeline/scratch/terminus11-20261208/code.tar.gz --expires-in 604800)"
```

Then on the host:

```bash
curl -fSL -o /data/terminus11/code.tar.gz "$CODE_URL"
```

The checkpoint download still needs S3 read access; set credentials or provide
a local mirror via `--skip-download` after copying the eight files.
