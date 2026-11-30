"""Score one chat-vector model per GPU VM, in parallel with the merge VM.

Post-trained Spark is read from ``<prefix>/post-65k-v5/``; a merge waits for
``<prefix>/merges/hf-<name>/DONE`` (written by the merge VM after its upload) and takes
that ``model.safetensors`` with the post directory's config and tokenizer files. Results and
log go to ``<prefix>/out/<name>/``; the VM powers off on exit or at ``--hours``.
"""
import argparse
import time

import boto3
import botocore.exceptions

from spark_cpt.launch_chatvec_eval import AMI, BUCKET, KEY, SG, SUBNETS, code_tar

TYPES = ["g6e.xlarge", "g5.xlarge", "g5.2xlarge"]
FILES = ["chat_template.jinja", "config.json", "configuration_spark.py", "generation_config.json",
         "modeling_spark.py", "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json"]

RUNNER = r"""#!/bin/bash
set -u
export HOME=/root
exec >> /var/log/score.log 2>&1
shutdown -h +__MINUTES__
log() { curl -sS -f --retry 5 --retry-all-errors -T /var/log/score.log "__LOG__" -o /dev/null || true; }
results() { cd /root/w && tar czf /tmp/results.tar.gz results 2>/dev/null; curl -sS -f --retry 5 --retry-all-errors -T /tmp/results.tar.gz "__RESULTS__" -o /dev/null || true; }
trap 'results; log; shutdown -h now' EXIT
date -u; nvidia-smi --query-gpu=name,memory.total --format=csv
python3 -m venv /root/venv && . /root/venv/bin/activate
pip install -q --upgrade pip
pip install -q torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124 || exit 1
pip install -q transformers==4.57.1 tokenizers==0.22.2 huggingface_hub==0.36.2 datasets==4.8.5 fsspec==2026.2.0 pyarrow==25.0.1 numpy==2.2.6 safetensors==0.8.0 sentencepiece==0.2.3 protobuf==7.36.2 accelerate==1.15.0 langdetect immutabledict nltk || exit 1
pip install -q --no-deps lm_eval==0.4.13 || exit 1
python -c "import transformers, safetensors, datasets, accelerate, lm_eval; print(transformers.__version__)" || exit 1
mkdir -p /root/w/results /root/w/model && cd /root/w
get() { curl -sS -f --retry 10 --retry-all-errors -o "$2" "$1"; }
get "__CODE__" code.tar.gz && tar xzf code.tar.gz || exit 1
export HF_TOKEN=$(curl -sS -f "__TOKEN__") PYTHONPATH=/root/w
log
until curl -sS -f -o /dev/null "__MARKER__"; do sleep 20; done
date -u; echo "model ready"
__DOWNLOADS__
ls -la model; log
python -u -m spark_cpt.chat_eval --model model --name __NAME__ --out results
date -u; echo ALL_DONE
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("names", nargs="+", help="post, l1, l0.5, l1-newrows ...")
    parser.add_argument("--prefix", default="scratch/chatvec-20261126")
    parser.add_argument("--hours", type=float, default=4)
    args = parser.parse_args()
    session = boto3.Session(profile_name="codex-deploy", region_name="us-east-1")
    s3, ec2 = session.client("s3"), session.client("ec2")
    url = lambda op, key: s3.generate_presigned_url(op, Params={"Bucket": BUCKET, "Key": key}, ExpiresIn=43200)
    s3.put_object(Bucket=BUCKET, Key=f"{args.prefix}/code.tar.gz", Body=code_tar())
    for name in args.names:
        source = "post-65k-v5" if name == "post" else f"merges/hf-{name}"
        marker = f"{args.prefix}/UPLOADED.json" if name == "post" else f"{args.prefix}/{source}/DONE"
        downloads = [f'get "{url("get_object", f"{args.prefix}/post-65k-v5/{f}")}" model/{f}' for f in FILES]
        downloads.append(f'get "{url("get_object", f"{args.prefix}/{source}/model.safetensors")}" model/model.safetensors')
        runner = (RUNNER.replace("__MINUTES__", str(int(args.hours * 60))).replace("__NAME__", name)
                  .replace("__LOG__", url("put_object", f"{args.prefix}/out/{name}/score.log"))
                  .replace("__RESULTS__", url("put_object", f"{args.prefix}/out/{name}/results.tar.gz"))
                  .replace("__CODE__", url("get_object", f"{args.prefix}/code.tar.gz"))
                  .replace("__TOKEN__", url("get_object", "scratch/eval-hf-token"))
                  .replace("__MARKER__", url("get_object", marker))
                  .replace("__DOWNLOADS__", "\n".join(f"{d} || exit 1" for d in downloads)))
        key = f"{args.prefix}/runners/{name}.sh"
        s3.put_object(Bucket=BUCKET, Key=key, Body=runner.encode())
        user_data = f'#!/bin/bash\ncurl -sS -f --retry 10 -o /root/runner.sh "{url("get_object", key)}" && bash /root/runner.sh\n'
        launched = False
        for itype in TYPES:
            for subnet in SUBNETS:
                try:
                    inst = ec2.run_instances(
                        ImageId=AMI, InstanceType=itype, KeyName=KEY, MinCount=1, MaxCount=1,
                        NetworkInterfaces=[{"DeviceIndex": 0, "SubnetId": subnet, "Groups": [SG],
                                            "AssociatePublicIpAddress": True}],
                        BlockDeviceMappings=[{"DeviceName": "/dev/sda1", "Ebs": {"VolumeSize": 100, "VolumeType": "gp3",
                                                                               "DeleteOnTermination": True}}],
                        InstanceInitiatedShutdownBehavior="terminate", UserData=user_data,
                        TagSpecifications=[{"ResourceType": "instance", "Tags": [
                            {"Key": "Name", "Value": f"spark-chatvec-score-{name}"},
                            {"Key": "purpose", "Value": "chat-vector-eval"}]}])["Instances"][0]
                    print(f"{name}: {inst['InstanceId']} {itype} {time.strftime('%H:%M:%SZ', time.gmtime())}", flush=True)
                    launched = True
                    break
                except botocore.exceptions.ClientError as error:
                    if error.response["Error"]["Code"] not in ("InsufficientInstanceCapacity", "Unsupported"):
                        print(f"{name} {itype}: {error.response['Error']['Code']}", flush=True)
                        break
            if launched:
                break
        if not launched:
            print(f"{name}: no capacity", flush=True)


if __name__ == "__main__":
    main()
