"""Render the remaining Indic SFT sets on one CPU VM.

Updesh, Hindi Nemotron-SFT-Multilingual-v2, Pralekha train, BPCC wiki and daily,
human Aya, and indic-align Dolly-T and OpenAssistant-T. Rows land in
``sft-render-20261127-indic-rest`` and the VM terminates. Nothing runs on the
training pods. Updesh is Microsoft Research License, non-commercial.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import time
import zipfile

import boto3

from spark_cpt.launch_sft_cpu import ACCOUNT, BUCKET, FAMILIES, RUN
from spark_cpt.launch_sft_render import ASSETS, OFF_SOURCES

REPO = Path(__file__).resolve().parents[1]
FILES = ["spark_cpt/indic_rest.py", "spark_cpt/sft_render.py", "spark_cpt/identity_filter.py"]
USER_DATA_LIMIT = 16384

BOOTSTRAP = r"""#!/bin/bash
exec > /var/log/render.log 2>&1
shutdown -h +MINUTES
OUT=s3://BUCKET/PREFIX
finish() { aws s3 cp /var/log/render.log $OUT/logs/bootstrap.log --only-show-errors
  echo "{\"exit\":$1,\"stage\":\"$2\",\"unix\":$(date +%s)}" | aws s3 cp - $OUT/markers/DONE.json; shutdown -h now; exit; }
dnf install -y -q python3.11 python3.11-pip
mkdir -p /opt/r /data/src /data/records /data/out /data/stats && cd /opt/r
aws s3 cp $OUT/runtime/runtime.zip . --only-show-errors
echo "RUNTIME_SHA  runtime.zip" | sha256sum -c || finish 1 runtime_hash
python3.11 -m zipfile -e runtime.zip .
python3.11 -m pip install -q transformers==4.57.1 tokenizers==0.22.2 jinja2 huggingface_hub pyarrow || finish 1 pip
set +x
HF_TOKEN=$(aws ssm get-parameter --region us-east-1 --name /terminus/retokenization-v2/hf-token --with-decryption --query Parameter.Value --output text) || finish 1 token
export HF_TOKEN
set +x
export HF_HUB_DISABLE_PROGRESS_BARS=1
(while true; do sleep 300; { date -u; echo "done $(wc -l < /data/DONE_PIECES 2>/dev/null) of $(wc -l < /opt/r/pieces.txt 2>/dev/null)";
  echo "failed $(wc -l < /data/FAILED 2>/dev/null)"; df -h /data | tail -1; } > /data/progress.txt
  aws s3 cp /data/progress.txt $OUT/logs/progress.txt --only-show-errors
  aws s3 cp /var/log/render.log $OUT/logs/bootstrap.log --only-show-errors; done) &
python3.11 -m spark_cpt.indic_rest /data/src /data/records --report /data/CONVERT.json || finish 1 convert
aws s3 cp /data/CONVERT.json $OUT/CONVERT.json --only-show-errors || finish 1 convert
rm -rf /data/src
python3.11 - <<'PY' || finish 1 split
import os, subprocess
pieces = []
for name in sorted(os.listdir("/data/records")):
    if not name.endswith(".jsonl"):
        continue
    path = f"/data/records/{name}"
    stem = name[:-len(".jsonl")]
    if os.path.getsize(path) > SPLIT_BYTES:
        subprocess.run(["split", "-C", "SPLIT_BYTES", "-d", "-a", "3", "--additional-suffix=.jsonl", path,
                        f"/data/records/{stem}.p"], check=True)
        os.remove(path)
        parts = sorted(p for p in os.listdir("/data/records") if p.startswith(stem + ".p"))
    else:
        parts = [name]
    pieces.extend(parts)
with open("/opt/r/pieces.txt", "w") as out:
    out.write("\n".join(pieces) + "\n")
print(len(pieces), "pieces", flush=True)
PY
cat > /opt/r/job.sh <<'JOB'
#!/bin/bash
part=$1; stem=${part%.jsonl}
cd /opt/r
if python3.11 -m spark_cpt.sft_render /data/records/$part --template assets/spark_stock.jinja \
     --tokenizer assets/tokenizer.json --off-sources OFF_SOURCES --out /data/out/$part \
     > /data/stats/$stem.json 2> /data/stats/$stem.err \
   && aws s3 cp /data/out/$part OUTURI/rows/indic/$part --only-show-errors \
   && aws s3 cp /data/stats/$stem.json OUTURI/stats/$stem.json --only-show-errors; then
  echo "$part" >> /data/DONE_PIECES
else
  echo "$part" >> /data/FAILED; aws s3 cp /data/stats/$stem.err OUTURI/stats/$stem.err --only-show-errors
fi
rm -f /data/out/$part /data/records/$part
JOB
chmod +x /opt/r/job.sh
xargs -P PROCESSES -L 1 /opt/r/job.sh < /opt/r/pieces.txt
python3.11 - <<'PY' || finish 1 totals
import collections, glob, json
t = collections.Counter()
for path in glob.glob("/data/stats/*.json"):
    t.update({k: v for k, v in json.load(open(path)).items() if not k.startswith("low_cutoff:")})
open("/data/RENDER.json", "w").write(json.dumps(dict(sorted(t.items())), indent=1))
PY
aws s3 cp /data/RENDER.json $OUT/RENDER.json --only-show-errors
aws s3 cp /opt/r/pieces.txt $OUT/logs/pieces.txt --only-show-errors
[ -e /data/FAILED ] && { aws s3 cp /data/FAILED $OUT/logs/FAILED --only-show-errors; finish 1 render; }
finish 0 done
"""


def runtime_zip():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in FILES:
            archive.writestr(zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0)), (REPO / name).read_bytes())
        for name, path in ASSETS.items():
            archive.writestr(zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0)), path.read_bytes())
    return buffer.getvalue()


def script_for(prefix, runtime_sha, hours, processes):
    script = BOOTSTRAP
    for key, value in {"MINUTES": str(int(hours * 60)), "OUTURI": f"s3://{BUCKET}/{prefix}",
                       "BUCKET": BUCKET, "PREFIX": prefix, "RUNTIME_SHA": runtime_sha,
                       "PROCESSES": str(processes), "OFF_SOURCES": OFF_SOURCES,
                       "SPLIT_BYTES": str(256 << 20)}.items():
        if key in value:
            raise SystemExit(f"{key} appears inside its replacement")
        script = script.replace(key, value)
    if len(script.encode()) > USER_DATA_LIMIT:
        raise SystemExit(f"user data is {len(script.encode())} bytes")
    if "set -x" in script or "HF_TOKEN=" not in script:
        raise SystemExit("token tracing is not safe")
    return script


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--prefix", default="spark-cpt/sft-render-20261127-indic-rest")
    parser.add_argument("--tag", default="spark-sft-indic-rest-20261127")
    parser.add_argument("--hours", type=float, default=10)
    parser.add_argument("--size", default="32xlarge")
    parser.add_argument("--processes", type=int, default=96)
    parser.add_argument("--disk-gb", type=int, default=800)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    payload = runtime_zip()
    runtime_sha = hashlib.sha256(payload).hexdigest()
    script = script_for(args.prefix, runtime_sha, args.hours, args.processes)
    if args.dry_run:
        print(script)
        return
    session = boto3.Session(profile_name="codex-deploy", region_name="us-east-1")
    if session.client("sts").get_caller_identity()["Account"] != ACCOUNT:
        raise SystemExit("wrong AWS account")
    running = session.client("ec2").describe_instances(Filters=[{"Name": "instance-state-name",
        "Values": ["pending", "running", "stopping", "shutting-down"]}])
    busy = [item["InstanceId"] for page in running["Reservations"] for item in page["Instances"]]
    if busy:
        raise SystemExit(f"another instance is still up: {busy}")
    s3, ec2, iam = session.client("s3"), session.client("ec2"), session.client("iam")
    scheduler = session.client("scheduler")
    s3.put_object(Bucket=BUCKET, Key=args.prefix + "/runtime/runtime.zip", Body=payload)
    s3.put_object(Bucket=BUCKET, Key=args.prefix + "/MIX.json", Body=json.dumps({
        "rows": args.prefix + "/rows/indic/",
        "updesh_license": "Microsoft Research License, non-commercial",
        "languages": "hi bn ta te kn mr gu",
        "excluded": "Nepali, Sinhala, Pralekha dev/test, BPCC IN22 seed and comparable, indic-align Latn Llama WikiHow",
        "english_answer_rows": "Pralekha and BPCC reverse, and Updesh translation_xxen, stay in this prefix with lang en",
        "off_sources": "these sources are not added; Updesh has no think field and renders off"}, indent=1).encode())
    iam.put_role_policy(RoleName=RUN + "-worker", PolicyName=args.tag + "-access", PolicyDocument=json.dumps({
        "Version": "2012-10-17", "Statement": [
            {"Effect": "Allow", "Action": ["s3:GetObject", "s3:PutObject", "s3:AbortMultipartUpload"],
             "Resource": f"arn:aws:s3:::{BUCKET}/{args.prefix}/*"},
            {"Effect": "Allow", "Action": ["ssm:GetParameter"],
             "Resource": f"arn:aws:ssm:us-east-1:{ACCOUNT}:parameter/terminus/retokenization-v2/hf-token"}]}))
    time.sleep(10)
    tags = [{"Key": "Name", "Value": args.tag}, {"Key": "Run", "Value": RUN},
            {"Key": "Project", "Value": "SparkCPT"}, {"Key": "Task", "Value": "SparkSFTRender"}]
    request = dict(ImageId="ami-0c230065b91270bc6", MinCount=1, MaxCount=1,
                   IamInstanceProfile={"Name": RUN + "-profile"}, InstanceInitiatedShutdownBehavior="terminate",
                   MetadataOptions={"HttpTokens": "required", "HttpEndpoint": "enabled"},
                   NetworkInterfaces=[{"DeviceIndex": 0, "SubnetId": "subnet-0e349e2dc3231614a",
                                       "Groups": ["sg-0a326a8121f46eb6a"], "AssociatePublicIpAddress": True}],
                   BlockDeviceMappings=[{"DeviceName": "/dev/xvda", "Ebs": {"VolumeSize": args.disk_gb, "VolumeType": "gp3",
                                         "Iops": 8000, "Throughput": 1000, "DeleteOnTermination": True, "Encrypted": True}}],
                   TagSpecifications=[{"ResourceType": r, "Tags": tags} for r in ("instance", "volume", "network-interface")])
    vcpus = {"32xlarge": 128, "24xlarge": 96, "16xlarge": 64}
    item = kind = None
    for size in (args.size, "24xlarge", "16xlarge"):
        processes = min(args.processes, vcpus[size] - 8)
        attempt = script_for(args.prefix, runtime_sha, args.hours, processes)
        for kind_name in (f"{family}.{size}" for family in FAMILIES):
            try:
                item = ec2.run_instances(**request, UserData=attempt, InstanceType=kind_name,
                                         ClientToken=args.tag + "-" + kind_name)["Instances"][0]
                kind = kind_name
                break
            except ec2.exceptions.ClientError as exc:
                if exc.response["Error"]["Code"] not in ("InsufficientInstanceCapacity", "Unsupported", "VcpuLimitExceeded"):
                    raise
                print(kind_name, exc.response["Error"]["Code"], flush=True)
        if item is not None:
            break
    if item is None:
        raise SystemExit("no capacity")
    deadline = datetime.fromtimestamp(time.time() + args.hours * 3600 + 600, timezone.utc)
    iam.put_role_policy(RoleName=RUN + "-deadline", PolicyName=args.tag + "-deadline", PolicyDocument=json.dumps({
        "Version": "2012-10-17", "Statement": [{"Effect": "Allow", "Action": "ec2:TerminateInstances",
        "Resource": [f"arn:aws:ec2:us-east-1:{ACCOUNT}:instance/{item['InstanceId']}"]}]}))
    scheduler.create_schedule(Name=args.tag + "-stop", ScheduleExpression="at(" + deadline.strftime("%Y-%m-%dT%H:%M:%S") + ")",
        ScheduleExpressionTimezone="UTC", FlexibleTimeWindow={"Mode": "OFF"}, ActionAfterCompletion="DELETE",
        Target={"Arn": "arn:aws:scheduler:::aws-sdk:ec2:terminateInstances",
                "RoleArn": f"arn:aws:iam::{ACCOUNT}:role/{RUN}-deadline",
                "Input": json.dumps({"InstanceIds": [item["InstanceId"]]}),
                "RetryPolicy": {"MaximumEventAgeInSeconds": 3600, "MaximumRetryAttempts": 10}})
    print(json.dumps({"id": item["InstanceId"], "type": kind, "schedule": args.tag + "-stop",
                      "deadline_utc": deadline.isoformat(), "prefix": args.prefix}, indent=1))


if __name__ == "__main__":
    main()
