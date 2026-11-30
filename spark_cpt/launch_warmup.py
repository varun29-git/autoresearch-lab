"""Stage and launch the v5 warmup conversion and packing on two CPU VMs.

VM ``a`` (spot) and VM ``b`` (on demand) each convert a share of the planned
raw-text jobs with the v5 content encoder. VM ``a`` also converts textbooks,
waits for ``b``'s completion marker, then packs with the Spark token contract.
Both machines terminate on shutdown and have an independent EventBridge
deadline. Outputs stay under a Spark-only S3 prefix.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import time
import zipfile

import boto3

REPO = Path(__file__).resolve().parents[1]
HOME = Path.home()
WINDOW = HOME / "ci1-external/spark_cpt/window1"
STATE = WINDOW / "vm/LAUNCH_STATE.json"
TOKENIZER = HOME / "ci1-external/spark_cpt/tokenizer/v5_c4/tokenizer.json"
TOKENIZER_SHA256 = "19c2687fd40e400e48eaf0e17a96f831d20f0aef2d9426f3e9b56e3c4083d8b1"
LID = HOME / "terminus-pretraining-readiness/2026-11-07/warmup-shards/lid.176.bin"
LID_SHA256 = "7e69ec5451bc261cc7844e49e4792a85d7f09c06789ec800fc4a44aec362764e"
EXCLUSIONS = HOME / "terminus-pretraining-readiness/2026-11-06/validation/sealed-v2/training-exclusions.jsonl"
EXCLUSIONS_SHA256 = "fc4b4e3e1b3306bbdc07e8c4f3ab02629623600e8e848800be5e6d33271267f3"
BUCKET = "nemotron-training-data-us-east-1"
PREFIX = "spark-cpt/v5c4-warmup10b-20261118"
RUN = "ci1-retok-v2-20261107"
TAG = "spark-v5c4-warmup10b-20261118"
ACCOUNT = "023894314260"
SEED = "spark-v5c4-window1"
TEXTBOOK_LEAF = "en/UltraData-Math / L3-Textbook-Exercise-Synthetic / English"


def token_contract():
    """BOS/EOD/pad plus exactly the tokenizer's added (control) IDs; never a hand-written range."""
    spec = json.loads(TOKENIZER.read_text())
    names = {t["content"]: int(t["id"]) for t in spec["added_tokens"]}
    contract = {"eod": names["<\uff5cend\u2581of\u2581sentence\uff5c>"], "pad": names["<\uff5c\u2581pad\u2581\uff5c>"],
                "bos": names["<\uff5cstart\u2581of\u2581sentence\uff5c>"], "forbidden": sorted(names.values())}
    if (contract["eod"], contract["pad"], contract["bos"]) != (1, 2, 0) or len(contract["forbidden"]) != len(spec["added_tokens"]):
        raise SystemExit("tokenizer control IDs differ from the reviewed Spark contract")
    return contract


VMS = {"a": (("c7a.48xlarge", "c7i.48xlarge", "m7a.48xlarge", "c6a.48xlarge", "m7i.48xlarge", "m6a.48xlarge"), "spot", 192),
       "b": (("c7a.24xlarge", "c7i.24xlarge", "m7a.24xlarge", "c6a.24xlarge"), "on_demand", 96)}
BIG_JOB_OLD_TOKENS = 100_000_000
BIG_THREADS = 24
HF_EXEC = b"""import os, sys, boto3
os.environ["HF_TOKEN"] = boto3.client("ssm", region_name="us-east-1").get_parameter(
    Name="/terminus/retokenization-v2/hf-token", WithDecryption=True)["Parameter"]["Value"]
os.execvp("python3.11", ["python3.11", "-u", *sys.argv[1:]])
"""

BOOTSTRAP = r"""#!/bin/bash
set -Eeuo pipefail
exec > >(tee /var/log/spark-warmup.log) 2>&1
S3=s3://BUCKET/PREFIX
finish() {
 aws s3 cp /var/log/spark-warmup.log $S3/logs/VM-bootstrap.log --region us-east-1 --only-show-errors || true
 shutdown -h now
}
trap finish EXIT
shutdown -h +MINUTES
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ARROW_NUM_THREADS=1 TOKENIZERS_PARALLELISM=true PYTHONUNBUFFERED=1 AWS_DEFAULT_REGION=us-east-1 AWS_METADATA_SERVICE_TIMEOUT=5 AWS_METADATA_SERVICE_NUM_ATTEMPTS=10
ulimit -n 65536
mkdir -p /opt/spark /work && cd /opt/spark
dnf -y -q install python3.11 python3.11-pip unzip
python3.11 -m pip install -q --disable-pip-version-check --no-cache-dir 'boto3==1.40.0' 'pyarrow==22.0.0' 'regex==2026.7.19' 'unicodedata2==16.0.0' 'numpy==1.26.4' 'orjson>=3.10' 'tokenizers==0.23.1' 'fasttext-wheel==0.9.2'
aws s3 cp s3://BUCKET/RUNTIME_KEY runtime.zip --only-show-errors
printf '%s  runtime.zip\n' 'RUNTIME_SHA' | sha256sum -c -
unzip -q runtime.zip
python3.11 -m unittest tests.test_hf_content_encoder tests.test_document_packing
( while sleep 60; do for f in *.log; do aws s3 cp "$f" "$S3/logs/VM-$f" --only-show-errors || true; done; done ) &
mkdir -p /dev/shm/w
codes=()
convert() {
 local rc=0
 for attempt in 1 2 3; do
  rc=0; RAYON_NUM_THREADS=$2 python3.11 hf_exec.py -m production.native_corpus --plan VM-$1.json --work-root /dev/shm/w/$1 >> $1.log 2>&1 || rc=$?
  [ $rc = 0 ] && break
 done
 return $rc
}
convert big BIG_THREADS & big=$!
convert small SMALL_THREADS & small=$!
if [ TEXTBOOKS = 1 ]; then
 RAYON_NUM_THREADS=8 python3.11 -m production.textbook_source --plan textbooks.json --work /dev/shm/w/textbooks > textbooks.log 2>&1 & textbooks=$!
 rc=0; wait $textbooks || rc=$?; codes+=("textbooks=$rc")
fi
rc=0; wait $big || rc=$?; bigrc=$rc; codes+=("big=$rc")
rc=0; wait $small || rc=$?; smallrc=$rc; codes+=("small=$rc")
echo "{\"vm\":\"VM\",\"codes\":\"${codes[*]}\",\"unix\":$(date +%s)}" | aws s3 cp - $S3/markers/VM.json
if [ PACKER = 1 ] && [ "$bigrc" = 0 ] && [ "$smallrc" = 0 ]; then
 end=$(( $(date +%s) + PEER_WAIT ))
 for peer in PEERS; do
  [ -n "$peer" ] || continue
  while ! aws s3 ls $S3/markers/$peer.json > /dev/null; do
   [ "$(date +%s)" -ge "$end" ] && { echo "peer $peer marker missing; packing what is converted"; break; }
   sleep 20
  done
 done
 rc=0; python3.11 -m production.fast_packing_worker --plan packing.json --work /work/pack > packing.log 2>&1 || rc=$?
 for f in *.log; do aws s3 cp "$f" "$S3/logs/VM-$f" --only-show-errors || true; done
 echo "{\"packing_exit\":$rc,\"unix\":$(date +%s)}" | aws s3 cp - $S3/markers/DONE.json
fi
"""


def sha(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""): digest.update(block)
    return digest.hexdigest()


def effective(job):
    train = sum(p["token_snapshot"]["bytes"] // 2 for p in job["parts"] if not p["validation"])
    held = sum(p["token_snapshot"]["bytes"] // 2 for p in job["parts"] if p["validation"])
    return min(train, job.get("index_prefix_train_tokens", train)) + held


def assign(jobs):
    load = {vm: 0 for vm in VMS}; shares = {vm: [] for vm in VMS}
    for job in sorted(jobs, key=effective, reverse=True):
        vm = min(VMS, key=lambda v: (load[v] + effective(job)) / VMS[v][2])
        load[vm] += effective(job); shares[vm].append(job)
    return shares, load


def runtime_zip(files):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for folder in ("production", "terminus", "tests"):
            for path in sorted((REPO / folder).rglob("*.py")):
                archive.write(path, path.relative_to(REPO).as_posix())
        for name, payload in files.items():
            archive.writestr(name, payload)
    return buffer.getvalue()


def main():
    global WINDOW, STATE, PREFIX, TAG, SEED, VMS, BIG_JOB_OLD_TOKENS, BIG_THREADS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hours", type=float, default=3.0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", help="relaunch tag; converts vm/REMAINING_<tag>.json on one on-demand VM, then packs")
    parser.add_argument("--fleet", action="store_true",
                        help="split a resume across one on-demand packer and three spot converters")
    parser.add_argument("--window", type=Path, default=WINDOW)
    parser.add_argument("--prefix", default=PREFIX)
    parser.add_argument("--tag", default=TAG)
    parser.add_argument("--seed", default=SEED)
    parser.add_argument("--peers", help="space-separated fleet VMs whose markers a resume packer waits for")
    parser.add_argument("--packing-suffix", help="packing output suffix (default: the resume tag)")
    parser.add_argument("--quota-key", default="warmup10b")
    parser.add_argument("--on-demand", action="store_true", help="run every VM on demand")
    args = parser.parse_args()
    WINDOW, PREFIX, TAG, SEED = args.window, args.prefix, args.tag, args.seed
    STATE = WINDOW / "vm/LAUNCH_STATE.json"
    if args.on_demand:
        VMS = {vm: (kinds, "on_demand", cpus) for vm, (kinds, _, cpus) in VMS.items()}
    has_textbooks = (WINDOW / "TEXTBOOK_JOBS_A.jsonl").exists()
    small_threads, textbooks, peers, packer = 2, {"a": int(has_textbooks), "b": 0}, {"a": "b", "b": ""}, {"a": 1, "b": 0}
    memory = dict(input_ram_mib=32768, metadata_ram_mib=24576, ledger_memory_mib=65536, ledger_fallback_cache_mib=24576,
                  packing_workers=32, packing_prefetch=32, io_workers=16, metadata_workers=8)
    if args.resume:
        STATE = WINDOW / f"vm/LAUNCH_STATE-{args.resume}.json"; TAG = TAG + "-" + args.resume
        VMS = {args.resume: (("c7a.24xlarge", "c7i.24xlarge", "m7a.24xlarge", "c6a.24xlarge"), "on_demand", 96)}
        BIG_JOB_OLD_TOKENS, BIG_THREADS, small_threads = 300_000_000, 16, 4
        textbooks, peers, packer = {args.resume: 0}, {args.resume: ""}, {args.resume: 1}
        memory = dict(input_ram_mib=24576, metadata_ram_mib=16384, ledger_memory_mib=32768, ledger_fallback_cache_mib=16384,
                      packing_workers=24, packing_prefetch=24, io_workers=12, metadata_workers=6)
        if args.peers:
            peers = {args.resume: args.peers}
            memory = dict(input_ram_mib=32768, metadata_ram_mib=24576, ledger_memory_mib=65536, ledger_fallback_cache_mib=24576,
                          packing_workers=32, packing_prefetch=32, io_workers=16, metadata_workers=8)
    peer_wait = "10800"
    subnets = {}
    if args.fleet:
        if not args.resume: raise SystemExit("--fleet requires --resume")
        # Spot quota is 256 vCPU. 96 + 96 + 64 fills it. On-demand quota holds the packer.
        VMS = {"p": (("c7a.24xlarge", "c7i.24xlarge", "m7a.24xlarge", "c6a.24xlarge", "m7i.24xlarge"), "on_demand", 96),
               "s0": (("c7i.24xlarge", "c6i.24xlarge", "m6i.24xlarge", "c6a.24xlarge", "c5.24xlarge"), "spot", 96),
               "s1": (("c6i.24xlarge", "c7i.24xlarge", "m6i.24xlarge", "m5.24xlarge", "c5.24xlarge"), "spot", 96),
               "s2": (("c6i.16xlarge", "c7i.16xlarge", "m6i.16xlarge", "m5.16xlarge"), "spot", 64)}
        subnets = {"p": "subnet-0e349e2dc3231614a", "s0": "subnet-0ba5bb2cbcc58e3f6",
                   "s1": "subnet-0c53608a624bc6376", "s2": "subnet-02f0d96f050eec254"}
        memory = dict(input_ram_mib=32768, metadata_ram_mib=24576, ledger_memory_mib=65536, ledger_fallback_cache_mib=24576,
                      packing_workers=32, packing_prefetch=32, io_workers=16, metadata_workers=8)
        BIG_THREADS, small_threads = 24, 4
        textbooks = {vm: 0 for vm in VMS}
        peers = {vm: "" for vm in VMS}
        peers["p"] = "s0 s1 s2"
        packer = {vm: int(vm == "p") for vm in VMS}
        peer_wait = "1200"
    if STATE.exists(): raise SystemExit("launch already recorded: " + str(STATE))
    for path, digest in [(TOKENIZER, TOKENIZER_SHA256), (LID, LID_SHA256), (EXCLUSIONS, EXCLUSIONS_SHA256)]:
        if sha(path) != digest: raise SystemExit("input hash differs: " + str(path))
    deadline = int(time.time() + args.hours * 3600)
    jobs = [json.loads(line) for line in (WINDOW / "CONVERSION_JOBS_A.jsonl").read_text().splitlines()]
    if args.resume:
        remaining = set(json.loads((WINDOW / f"vm/REMAINING_{args.resume}.json").read_text()))
        jobs = [j for j in jobs if j["job_id"] in remaining]
    quotas = json.loads((WINDOW / "QUOTAS.json").read_text())[args.quota_key]
    extras_path = WINDOW / "PACKING_EXTRAS.json"
    extras = json.loads(extras_path.read_text()) if extras_path.exists() else {}
    shares, load = assign(jobs)
    base = {"schema": 1, "bucket": BUCKET, "output_prefix": PREFIX + "/convert", "encoder": "hf_content",
            "tokenizer_path": "/opt/spark/tokenizer.json", "tokenizer_sha256": TOKENIZER_SHA256,
            "resume_verified": True, "clean_work": True}
    files = {"hf_exec.py": HF_EXEC, "tokenizer.json": TOKENIZER.read_bytes(), "PACK_JOBS.jsonl": (WINDOW / "PACK_JOBS.jsonl").read_bytes()}
    if has_textbooks:
        files["TEXTBOOK_JOBS.jsonl"] = (WINDOW / "TEXTBOOK_JOBS_A.jsonl").read_bytes()
    layout = {}
    for vm, (_, _, cpus) in VMS.items():
        big = [j for j in shares[vm] if effective(j) >= BIG_JOB_OLD_TOKENS]
        small = [j for j in shares[vm] if effective(j) < BIG_JOB_OLD_TOKENS]
        big_workers = max(1, min(len(big), cpus // 48)); small_workers = 3 * cpus // 8
        files[vm + "-big.json"] = json.dumps(base | {"workers": big_workers, "jobs": big}).encode()
        files[vm + "-small.json"] = json.dumps(base | {"workers": small_workers, "jobs": small}).encode()
        layout[vm] = {"jobs": len(shares[vm]), "old_tokens": load[vm], "big_jobs": len(big),
                      "big_workers": big_workers, "small_workers": small_workers}
    if has_textbooks: files["textbooks.json"] = json.dumps({
        "bucket": BUCKET, "deadline_unix": deadline, "encoder": "hf_content", "encoding_threads": 1,
        "jobs_path": "/opt/spark/TEXTBOOK_JOBS.jsonl", "jobs_sha256": hashlib.sha256(files["TEXTBOOK_JOBS.jsonl"]).hexdigest(),
        "language_model_path": "/opt/spark/lid.176.bin", "language_model_sha256": LID_SHA256,
        "output_prefix": PREFIX + "/textbooks", "seed": SEED + "-textbooks",
        "tokenizer_path": "/opt/spark/tokenizer.json", "tokenizer_sha256": TOKENIZER_SHA256,
        "training_stock_target": math.ceil(quotas[TEXTBOOK_LEAF] * 1.3)}).encode()
    files["packing.json"] = json.dumps({
        "schema": "terminus_warmup_creation_plan_v1", "bucket": BUCKET,
        "output_prefix": PREFIX + "/packing" + (f"-{args.packing_suffix or args.resume}" if args.resume and args.resume != "r1" else ""),
        "conversion_prefixes": [PREFIX + "/convert"] + ([PREFIX + "/textbooks"] if has_textbooks else []),
        "exclusions_path": "/opt/spark/training-exclusions.jsonl", "exclusions_sha256": EXCLUSIONS_SHA256,
        "jobs_path": "/opt/spark/PACK_JOBS.jsonl", "jobs_sha256": hashlib.sha256(files["PACK_JOBS.jsonl"]).hexdigest(),
        "seed": SEED, "allocation_id": "spark_v5c4_" + args.quota_key, "deadline_unix": deadline,
        "sequence_length": 4096, "sequences_per_shard": 32768, "tokenizer_sha256": TOKENIZER_SHA256,
        "token_contract": token_contract(), "source_targets": quotas,
        "source_fallbacks": {TEXTBOOK_LEAF: "en/Math 4+"} if has_textbooks else {},
        "source_stratum_weights": "explicit source_stratum_targets where given, otherwise train token shares of the listed jobs",
        "scratch_directory": "/dev/shm", "metadata_prefetch": 8, "ledger_seen_mib": 8192,
        "packing_buffer_fragments": 8192, "payload_prefetch": 6, "upload_workers": 8, "upload_prefetch": 8} | memory | extras).encode()
    for name, payload in files.items():
        if name.endswith(".json") and name != "tokenizer.json" and not (args.resume and name == "textbooks.json"):
            (WINDOW / "vm").mkdir(exist_ok=True); (WINDOW / "vm" / ((f"{args.resume}-" if args.resume and name == "packing.json" else "") + name)).write_bytes(payload)
    print(json.dumps({"layout": layout, "deadline_unix": deadline}, indent=1))
    if args.dry_run: return
    session = boto3.Session(profile_name="codex-deploy", region_name="us-east-1")
    if session.client("sts").get_caller_identity()["Account"] != ACCOUNT: raise SystemExit("wrong AWS account")
    s3 = session.client("s3"); ec2 = session.client("ec2"); iam = session.client("iam"); scheduler = session.client("scheduler")
    payload = runtime_zip(files); runtime_sha = hashlib.sha256(payload).hexdigest()
    runtime_key = PREFIX + "/runtime/runtime" + (f"-{args.resume}" if args.resume else "") + ".zip"
    s3.put_object(Bucket=BUCKET, Key=runtime_key, Body=payload)
    for name, path in [("lid.176.bin", LID), ("training-exclusions.jsonl", EXCLUSIONS)]:
        if not args.resume: s3.upload_file(str(path), BUCKET, PREFIX + "/runtime/" + name)
    iam.put_role_policy(RoleName=RUN + "-worker", PolicyName=TAG + "-write", PolicyDocument=json.dumps({
        "Version": "2012-10-17", "Statement": [{"Effect": "Allow",
        "Action": ["s3:GetObject", "s3:PutObject", "s3:AbortMultipartUpload"],
        "Resource": f"arn:aws:s3:::{BUCKET}/{PREFIX}/*"}]}))
    state = {"run": TAG, "created_utc": datetime.now(timezone.utc).isoformat(), "deadline_unix": deadline,
             "runtime_sha256": runtime_sha, "layout": layout, "instances": []}
    STATE.write_text(json.dumps(state, indent=2) + "\n")
    try:
        order = [vm for vm in ("s0", "s1", "s2", "p") if vm in VMS] or list(VMS)
        for vm in order:
            kinds, market, _ = VMS[vm]
            script = BOOTSTRAP.replace("cd /opt/spark\n", "cd /opt/spark\naws s3 cp $S3/runtime/lid.176.bin . --only-show-errors\n"
                                       "aws s3 cp $S3/runtime/training-exclusions.jsonl . --only-show-errors\n", 1)
            for key, value in {"RUNTIME_KEY": runtime_key, "BUCKET": BUCKET, "PREFIX": PREFIX, "MINUTES": str(int(args.hours * 60)),
                               "RUNTIME_SHA": runtime_sha, "BIG_THREADS": str(BIG_THREADS), "SMALL_THREADS": str(small_threads),
                               "TEXTBOOKS": str(textbooks[vm]), "PEERS": peers[vm], "PEER_WAIT": peer_wait,
                               "PACKER": str(packer[vm]), "VM": vm}.items():
                script = script.replace(key, value)
            tags = [{"Key": "Name", "Value": TAG + "-" + vm}, {"Key": "Run", "Value": RUN},
                    {"Key": "Project", "Value": "SparkCPT"}, {"Key": "Task", "Value": "SparkV5WarmupTokenization"}]
            request = dict(ImageId="ami-0c230065b91270bc6", MinCount=1, MaxCount=1,
                IamInstanceProfile={"Name": RUN + "-profile"},
                InstanceInitiatedShutdownBehavior="terminate",
                MetadataOptions={"HttpTokens": "required", "HttpEndpoint": "enabled"},
                NetworkInterfaces=[{"DeviceIndex": 0, "SubnetId": subnets.get(vm, "subnet-0e349e2dc3231614a"),
                                    "Groups": ["sg-0a326a8121f46eb6a"], "AssociatePublicIpAddress": True}],
                BlockDeviceMappings=[{"DeviceName": "/dev/xvda", "Ebs": {"VolumeSize": 300, "VolumeType": "gp3",
                    "Iops": 8000, "Throughput": 1000, "DeleteOnTermination": True, "Encrypted": True}}],
                TagSpecifications=[{"ResourceType": r, "Tags": tags} for r in ("instance", "volume", "network-interface")],
                UserData=script)
            if market == "spot":
                request["InstanceMarketOptions"] = {"MarketType": "spot", "SpotOptions": {
                    "SpotInstanceType": "one-time", "InstanceInterruptionBehavior": "terminate"}}
            item = None
            for kind in kinds:
                try:
                    item = ec2.run_instances(**request, InstanceType=kind, ClientToken=TAG + "-" + vm + "-" + kind)["Instances"][0]
                    break
                except ec2.exceptions.ClientError as exc:
                    code = exc.response["Error"]["Code"]
                    if code not in ("InsufficientInstanceCapacity", "Unsupported", "MaxSpotInstanceCountExceeded", "VcpuLimitExceeded"):
                        raise
                    print(vm, kind, code, flush=True)
            if item is None:
                if market == "spot":
                    print("skipped", vm, flush=True)
                    continue
                raise RuntimeError("no capacity for VM " + vm)
            record = {"vm": vm, "id": item["InstanceId"], "type": kind, "market": market,
                      "launched_utc": datetime.now(timezone.utc).isoformat()}
            state["instances"].append(record); STATE.write_text(json.dumps(state, indent=2) + "\n")
        arns = [f"arn:aws:ec2:us-east-1:{ACCOUNT}:instance/{x['id']}" for x in state["instances"]]
        iam.put_role_policy(RoleName=RUN + "-deadline", PolicyName=TAG + "-deadline", PolicyDocument=json.dumps({
            "Version": "2012-10-17", "Statement": [{"Effect": "Allow", "Action": "ec2:TerminateInstances", "Resource": arns}]}))
        when = datetime.fromtimestamp(deadline + 600, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
        scheduler.create_schedule(Name=TAG + "-stop", ScheduleExpression="at(" + when + ")",
            ScheduleExpressionTimezone="UTC", FlexibleTimeWindow={"Mode": "OFF"}, ActionAfterCompletion="DELETE",
            Target={"Arn": "arn:aws:scheduler:::aws-sdk:ec2:terminateInstances",
                    "RoleArn": f"arn:aws:iam::{ACCOUNT}:role/{RUN}-deadline",
                    "Input": json.dumps({"InstanceIds": [x["id"] for x in state["instances"]]}),
                    "RetryPolicy": {"MaximumEventAgeInSeconds": 3600, "MaximumRetryAttempts": 10}})
        state["schedule"] = TAG + "-stop"; STATE.write_text(json.dumps(state, indent=2) + "\n")
        print(json.dumps(state, indent=1))
    except BaseException:
        if state["instances"]:
            ec2.terminate_instances(InstanceIds=[x["id"] for x in state["instances"]])
            state["terminated_due_to_launch_error"] = True; STATE.write_text(json.dumps(state, indent=2) + "\n")
        raise


if __name__ == "__main__": main()
