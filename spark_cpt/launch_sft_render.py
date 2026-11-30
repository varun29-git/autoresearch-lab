"""Render (tokenize) every SFT record set with ``spark_cpt.sft_render`` on one CPU VM.

Inputs are the English records (``sft-en-20261126/records``) and the rechecked Indic
translations (``recheck2-20261126/train``). Files over ``SPLIT_BYTES`` are split on line
boundaries; every piece is one render process, so effort cutoffs are per piece (a piece is
a contiguous range of one source). Pieces run in order of their source file's index, so the
first files of every source finish first. Rows land in ``<prefix>/rows/{en,indic}/``, per
piece stats in ``<prefix>/stats/``, the totals in ``RENDER.json`` and ``markers/DONE.json``,
then the VM terminates. Nothing runs on the pods.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import re
import time
import zipfile

import boto3

from spark_cpt.launch_sft_cpu import ACCOUNT, BUCKET, FAMILIES, RUN

REPO = Path(__file__).resolve().parents[1]
EXTERNAL = Path.home() / "ci1-external" / "spark_cpt"
INPUTS = {"en": "spark-cpt/sft-en-20261126/records/", "indic": "spark-cpt/bodhan-i5-20261122/recheck2-20261126/train/"}
FILES = ["spark_cpt/sft_render.py", "spark_cpt/identity_filter.py"]
ASSETS = {"assets/spark_stock.jinja": EXTERNAL / "chat_template" / "spark_stock.jinja",
          "assets/tokenizer.json": EXTERNAL / "tokenizer" / "selected" / "tokenizer.json"}
# Indic sources whose unreasoned replies share the reasoned turns' teacher, plus every English agentic source.
OFF_SOURCES = ("agentcs,agentsearch,agentv4,en_agent1,en_agent2tc,en_agent2cs,en_agent2search,en_agent4tc,"
               "en_agent4ka,en_toucan,en_smolagents")
SPLIT_BYTES = 256 << 20

BOOTSTRAP = r"""#!/bin/bash
exec > /var/log/render.log 2>&1
set -x
shutdown -h +MINUTES
OUT=s3://BUCKET/PREFIX
finish() { aws s3 cp /var/log/render.log $OUT/logs/bootstrap.log --only-show-errors
  echo "{\"exit\":$1,\"stage\":\"$2\",\"unix\":$(date +%s)}" | aws s3 cp - $OUT/markers/DONE.json; shutdown -h now; exit; }
dnf install -y -q python3.11 python3.11-pip
mkdir -p /opt/r /data/in /data/out /data/stats && cd /opt/r
aws s3 cp $OUT/runtime/runtime.zip . --only-show-errors
echo "RUNTIME_SHA  runtime.zip" | sha256sum -c || finish 1 runtime_hash
python3.11 -m zipfile -e runtime.zip .
python3.11 -m pip install -q transformers==4.57.1 tokenizers==0.22.2 jinja2 || finish 1 pip
cat manifest.tsv | xargs -P 32 -L 1 sh -c 'mkdir -p /data/in/$1 && aws s3 cp s3://BUCKET/$2 /data/in/$1/$(basename $2) --only-show-errors' _ \
  || finish 1 download
du -sh /data/in/*
python3.11 - <<'PY' || finish 1 split
import collections, os, subprocess
pieces, rank = [], collections.Counter()
for lang in sorted(os.listdir("/data/in")):
    for name in sorted(os.listdir(f"/data/in/{lang}")):
        path = f"/data/in/{lang}/{name}"
        stem = name[:-len(".jsonl")]
        source = stem.rsplit("-", 1)[0] if lang == "en" else stem.split("-")[2]
        if os.path.getsize(path) > SPLIT_BYTES:
            subprocess.run(["split", "-C", "SPLIT_BYTES", "-d", "-a", "3", "--additional-suffix=.jsonl", path,
                            f"/data/in/{lang}/{stem}.p"], check=True)
            os.remove(path)
            parts = sorted(p for p in os.listdir(f"/data/in/{lang}") if p.startswith(stem + ".p"))
        else:
            parts = [name]
        for part in parts:
            pieces.append((rank[lang, source], lang, part)); rank[lang, source] += 1
with open("/opt/r/pieces.txt", "w") as out:
    for _, lang, part in sorted(pieces):
        out.write(f"{lang} {part}\n")
print(len(pieces), "pieces")
PY
cat > /opt/r/job.sh <<'JOB'
#!/bin/bash
lang=$1; part=$2; stem=${part%.jsonl}
cd /opt/r
if python3.11 -m spark_cpt.sft_render /data/in/$lang/$part --template assets/spark_stock.jinja \
     --tokenizer assets/tokenizer.json --off-sources OFF_SOURCES --out /data/out/$part \
     > /data/stats/$stem.json 2> /data/stats/$stem.err \
   && aws s3 cp /data/out/$part OUTURI/rows/$lang/$part --only-show-errors \
   && aws s3 cp /data/stats/$stem.json OUTURI/stats/$lang/$stem.json --only-show-errors; then
  echo "$lang $part" >> /data/DONE_PIECES
else
  echo "$lang $part" >> /data/FAILED; aws s3 cp /data/stats/$stem.err OUTURI/stats/$lang/$stem.err --only-show-errors
fi
rm -f /data/out/$part /data/in/$lang/$part
JOB
chmod +x /opt/r/job.sh
(while true; do sleep 300; { date -u; echo "done $(wc -l < /data/DONE_PIECES 2>/dev/null) of $(wc -l < /opt/r/pieces.txt)";
  echo "failed $(wc -l < /data/FAILED 2>/dev/null)"; uptime; df -h /data | tail -1; } > /data/progress.txt
  aws s3 cp /data/progress.txt $OUT/logs/progress.txt --only-show-errors
  aws s3 cp /var/log/render.log $OUT/logs/bootstrap.log --only-show-errors; done) &
xargs -P PROCESSES -L 1 /opt/r/job.sh < /opt/r/pieces.txt
for lang in en indic; do
  python3.11 -c 'import json, glob, sys, collections; t = collections.Counter()
for p in glob.glob(f"/data/stats/*.json"):
    s = json.load(open(p))
    if (sys.argv[1] == "en") == any(k.startswith(("keep:en_", "drop:en_")) for k in s):
        t.update({k: v for k, v in s.items() if not k.startswith("low_cutoff:")})
print(json.dumps(dict(sorted(t.items())), indent=1))' $lang > /data/RENDER-$lang.json
  aws s3 cp /data/RENDER-$lang.json $OUT/RENDER-$lang.json --only-show-errors
done
aws s3 cp /opt/r/pieces.txt $OUT/logs/pieces.txt --only-show-errors
[ -e /data/FAILED ] && { aws s3 cp /data/FAILED $OUT/logs/FAILED --only-show-errors; finish 1 render; }
finish 0 done
"""


def manifest(s3):
    lines = []
    for lang, prefix in INPUTS.items():
        for page in s3.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=prefix):
            lines += [f"{lang} {o['Key']}" for o in page.get("Contents", []) if o["Key"].endswith(".jsonl")]
    return "\n".join(lines) + "\n"


def runtime_zip(listing):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, path in [(f, REPO / f) for f in FILES] + list(ASSETS.items()):
            archive.writestr(zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0)), path.read_bytes())
        archive.writestr(zipfile.ZipInfo("manifest.tsv", date_time=(2026, 1, 1, 0, 0, 0)), listing)
    return buffer.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--prefix", default="spark-cpt/sft-render-20261127")
    parser.add_argument("--tag", default="spark-sft-render-20261127")
    parser.add_argument("--hours", type=float, default=8)
    parser.add_argument("--size", default="32xlarge", help="128 vCPUs: the whole on-demand standard quota")
    parser.add_argument("--processes", type=int, default=124)
    parser.add_argument("--disk-gb", type=int, default=800)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    session = boto3.Session(profile_name="codex-deploy", region_name="us-east-1")
    if session.client("sts").get_caller_identity()["Account"] != ACCOUNT:
        raise SystemExit("wrong AWS account")
    s3 = session.client("s3")
    listing = manifest(s3)
    payload = runtime_zip(listing); runtime_sha = hashlib.sha256(payload).hexdigest()
    script = BOOTSTRAP
    for key, value in {"MINUTES": str(int(args.hours * 60)), "OUTURI": f"s3://{BUCKET}/{args.prefix}",
                       "BUCKET": BUCKET, "PREFIX": args.prefix, "RUNTIME_SHA": runtime_sha,
                       "PROCESSES": str(args.processes), "OFF_SOURCES": OFF_SOURCES,
                       "SPLIT_BYTES": str(SPLIT_BYTES)}.items():
        script = script.replace(key, value)
    print(script if args.dry_run else json.dumps({"runtime_sha256": runtime_sha, "files": listing.count("\n")}))
    if args.dry_run:
        return
    ec2, iam, scheduler = session.client("ec2"), session.client("iam"), session.client("scheduler")
    s3.put_object(Bucket=BUCKET, Key=args.prefix + "/runtime/runtime.zip", Body=payload)
    iam.put_role_policy(RoleName=RUN + "-worker", PolicyName=args.tag + "-access", PolicyDocument=json.dumps({
        "Version": "2012-10-17", "Statement": [
            {"Effect": "Allow", "Action": ["s3:GetObject", "s3:PutObject", "s3:AbortMultipartUpload"],
             "Resource": f"arn:aws:s3:::{BUCKET}/{args.prefix}/*"},
            {"Effect": "Allow", "Action": ["s3:GetObject"],
             "Resource": [f"arn:aws:s3:::{BUCKET}/{prefix}*" for prefix in INPUTS.values()]}]}))
    time.sleep(10)
    tags = [{"Key": "Name", "Value": args.tag}, {"Key": "Run", "Value": RUN},
            {"Key": "Project", "Value": "SparkCPT"}, {"Key": "Task", "Value": "SparkSFTRender"}]
    request = dict(ImageId="ami-0c230065b91270bc6", MinCount=1, MaxCount=1,
                   IamInstanceProfile={"Name": RUN + "-profile"}, InstanceInitiatedShutdownBehavior="terminate",
                   MetadataOptions={"HttpTokens": "required", "HttpEndpoint": "enabled"},
                   NetworkInterfaces=[{"DeviceIndex": 0, "SubnetId": "subnet-0e349e2dc3231614a",
                                       "Groups": ["sg-0a326a8121f46eb6a"], "AssociatePublicIpAddress": True}],
                   BlockDeviceMappings=[{"DeviceName": "/dev/xvda", "Ebs": {"VolumeSize": args.disk_gb, "VolumeType": "gp3",
                                         "Iops": 8000, "Throughput": 1000, "DeleteOnTermination": True,
                                         "Encrypted": True}}],
                   TagSpecifications=[{"ResourceType": r, "Tags": tags} for r in ("instance", "volume", "network-interface")],
                   UserData=script)
    item = None
    for kind in (f"{family}.{args.size}" for family in FAMILIES):
        try:
            item = ec2.run_instances(**request, InstanceType=kind, ClientToken=args.tag + "-" + kind)["Instances"][0]
            break
        except ec2.exceptions.ClientError as exc:
            if exc.response["Error"]["Code"] not in ("InsufficientInstanceCapacity", "Unsupported", "VcpuLimitExceeded"):
                raise
            print(kind, exc.response["Error"]["Code"], flush=True)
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
                      "deadline_utc": deadline.isoformat()}, indent=1))


if __name__ == "__main__":
    main()
