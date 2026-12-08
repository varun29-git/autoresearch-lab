"""Launch repaired- and baseline-OPD benchmark scoring on A10G evaluation VMs.

Read-only import of the repository harness (``math500_turbo.launch`` pins AWS,
AMI, key pair, SG, subnets and plugin). No H100 instance type is ever requested.
Each instance has a 12 h shutdown timer and terminates itself on exit; this
controller only ever touches instances tagged with its own prefix and purpose.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import shlex
import sys
import tarfile
import time

import boto3
import botocore.exceptions

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from math500_turbo.launch import AMI, BUCKET, KEY, SG, SUBNETS, session, url  # noqa: E402

# ---------------------------------------------------------------------------
# Checkpoints (read-only sources).
# ---------------------------------------------------------------------------
SRC_BUCKET = "nemotron-training-data-us-east-1"
RELEASE_PREFIX = "spark-cpt/antidoom-opd-20261206/release-format-20261206/model/"
BASELINE_PREFIX = "spark-cpt/antidoom-opd-20261206/model/"
PLUGIN_KEY = "spark-cpt/antidoom-opd-20261206/spark-plugin.tgz"
PLUGIN_SHA256 = "b0651fcb80d1537bd040f2d1926dbf84cc38ca3f11b42aab8b63d81a3ecf455c"

RELEASE = {
    "name": "release",
    "prefix": RELEASE_PREFIX,
    "size": 3415340728,
    "sha": "9b342bcbe528c4ad6c0d1736afd8776599379e9a3393589f8084fce0e11e1607",
    "eval_name": "repaired_opd_antidoom_20261206",
    "files": {
        "config.json": "d6f976aa435028d3a168152badc816f219be975a3cf2fea0b8d44117d5cbbbd1",
        "configuration_spark.py": "02218597240490f490659b184052db940b08163ff9c3af7b7e59323f6f963722",
        "modeling_spark.py": "f6ac9032fc3d172824662f08f70be9d032307b009919bc57494bf1f1918b2491",
        "generation_config.json": "64b2e54fea57061236a5dd79b8288811a13cfa3fd30381610ecc87e8b7b16dd9",
        "chat_template.jinja": "480576bd2ef80726a0dba6406d72ca37f4f4f9ca747c7f1c8d159dbdf40f6929",
        "tokenizer.json": "443af19624d09c11f12c4f8ae79ad7534c152692922e81663541af37ba9eb480",
        "tokenizer_config.json": "77cccc9891b2b93af38bd2010edc8271568f80b53c74ea6fc1b6729945032b85",
    },
}
BASELINE = {
    "name": "baseline",
    "prefix": BASELINE_PREFIX,
    "size": 3146905152,
    "sha": "428f04df18b5ee623fcd9a733e87204672673a7f8068c7b991919524f114e558",
    "eval_name": "baseline_opd_step1415_20261206",
    "files": {
        "config.json": "d185bb4b54dea136f77e64c463b51bd4cff2b01d8e74a3f8f0223ff3daf0bf08",
        "configuration_spark.py": "02218597240490f490659b184052db940b08163ff9c3af7b7e59323f6f963722",
        "modeling_spark.py": "f6ac9032fc3d172824662f08f70be9d032307b009919bc57494bf1f1918b2491",
        "generation_config.json": "a69aaee4159add584476315ac3dc97f6aeb2ffac13803c6f6ad0f3b0048af69a",
        "chat_template.jinja": "480576bd2ef80726a0dba6406d72ca37f4f4f9ca747c7f1c8d159dbdf40f6929",
        "tokenizer.json": "19c2687fd40e400e48eaf0e17a96f831d20f0aef2d9426f3e9b56e3c4083d8b1",
        "tokenizer_config.json": "57b385dcc2ad031aef4a3786e97cd9a832ecb839cb27ed2cd829d627c90e1bfd",
        "special_tokens_map.json": "48a257e3f5f20a004e7c30482a70ae19ae7d9cf713144f2a1394ba20af8c3cb5",
    },
}
MODELS = {"release": RELEASE, "baseline": BASELINE}

ROOT = Path(__file__).resolve().parents[1]
OUT_PREFIX = "scratch/repaired-opd-antidoom-20261207"
DEPLOYMENT = Path(__file__).resolve().parent / "deployments.json"
CONTEXT_SHORT = 16384
CONTEXT_MATH = 32768
INDIC7 = "hi,bn,ta,te,mr,gu,kn"


def src_url(s3src, operation: str, key: str) -> str:
    """Presign a key in the source bucket (the repo helper pins the eval bucket)."""
    return s3src.generate_presigned_url(
        operation, Params={"Bucket": SRC_BUCKET, "Key": key}, ExpiresIn=7 * 24 * 3600)


def specifications():
    """Phase 1 is already running; phase 2 adds math/agentic/Indic/baseline tests."""
    specs = [
        dict(tag="mmlu-a", suite="mmlu", langs="en,hi,bn,ta", cap=CONTEXT_SHORT),
        dict(tag="mmlu-b", suite="mmlu", langs="te,mr,gu,kn", cap=CONTEXT_SHORT),
        dict(tag="gsm-en", suite="gsm", tasks="gsm8k_think", cap=CONTEXT_SHORT),
        dict(tag="gsm-indic-a", suite="gsm", tasks="gsm8k_indic_think",
             indic_langs="hi,bn,ta,te", cap=CONTEXT_SHORT),
        dict(tag="gsm-indic-b", suite="gsm", tasks="gsm8k_indic_think",
             indic_langs="mr,gu,kn,ml", cap=CONTEXT_SHORT),
        dict(tag="math500-32k", suite="math", cap=CONTEXT_MATH),
        # ---- phase 2: math, agentic, Indic, retention, repair A/B -----------
        dict(tag="ifbench-diag", suite="ifbench_diag", cap=CONTEXT_SHORT,
             env={"NEED_IFBENCH": "1", "IFBENCH_N": "100", "IFBENCH_CAP": "4096"}),
        dict(tag="ifbench-16k", suite="ifbench_diag", cap=CONTEXT_SHORT,
             env={"NEED_IFBENCH": "1", "IFBENCH_N": "300", "IFBENCH_CAP": "16384"}),
        dict(tag="bfcl-extra", suite="bfcl_extra", cap=CONTEXT_SHORT),
        dict(tag="bfcl-extra-baseline", suite="bfcl_extra", model="baseline", cap=CONTEXT_SHORT),
        dict(tag="code-a", suite="chat", tasks="humaneval,mbpp", cap=CONTEXT_SHORT),
        dict(tag="reasoning-a", suite="chat",
             tasks="gpqa_diamond,aime2024,aime2025,ifeval,bfcl_simple_think",
             cap=CONTEXT_SHORT),
        dict(tag="reasoning-b", suite="chat",
             tasks="ifbench,indic_ifeval,indic_identity,flores_indic",
             cap=CONTEXT_SHORT, env={"NEED_IFBENCH": "1", "FLORES_N": "128"}),
        dict(tag="math-sample", suite="math_sample", cap=CONTEXT_SHORT,
             env={"MATH_SAMPLES": "4", "MATH_LIMIT": "100"}),
        dict(tag="baseline-core", suite="chat", model="baseline",
             tasks="gsm8k_think,humaneval,mbpp", cap=CONTEXT_SHORT,
             env={"GSM_N": "250"}),
        dict(tag="indic-nlu-a", suite="mmlu", tasks="milu,arc_indic",
             langs="hi,bn,ta,te", cap=CONTEXT_SHORT),
        dict(tag="indic-nlu-b", suite="mmlu", tasks="milu,arc_indic",
             langs="mr,gu,kn", cap=CONTEXT_SHORT),
        dict(tag="belebele-a", suite="mmlu", tasks="belebele_indic",
             langs="hi,bn,ta,te", cap=CONTEXT_SHORT),
        dict(tag="belebele-b", suite="mmlu", tasks="belebele_indic",
             langs="mr,gu,kn", cap=CONTEXT_SHORT),
        dict(tag="baseline-mmlu", suite="mmlu", model="baseline",
             langs="en,hi", cap=CONTEXT_SHORT),
        dict(tag="baseline-math", suite="math_sample", model="baseline",
             cap=CONTEXT_SHORT, env={"MATH_SAMPLES": "1", "MATH_LIMIT": "200"}),
    ]
    return specs


def engine_config(context: int) -> dict:
    config = json.loads((ROOT / "math500_turbo" / "engine_config.json").read_text())
    if context <= CONTEXT_SHORT:
        if context < CONTEXT_SHORT:
            config.update(max_model_len=context, max_num_batched_tokens=context)
        return config
    config.update(max_model_len=context, max_num_batched_tokens=context,
                  max_num_seqs=64, gpu_memory_utilization=0.90)
    config["compilation_config"]["cudagraph_capture_sizes"] = [1, 2, 4, 8, 16, 32, 64]
    return config


CODE_FILES = (
    ("math500_turbo/remote_benchmarks.py", "remote_benchmarks.py"),
    ("math500_turbo/remote_eval.py", "remote_eval.py"),
    ("repaired_opd_score/runner_suite.py", "runner_suite.py"),
    ("repaired_opd_score/sampled_math.py", "sampled_math.py"),
    ("repaired_opd_score/ifbench_diag.py", "ifbench_diag.py"),
    ("repaired_opd_score/bfcl_extra.py", "bfcl_extra.py"),
    ("repaired_opd_score/clean_eval.py", "clean_eval.py"),
    ("repaired_opd_score/run_clean.py", "run_clean.py"),
    ("repaired_opd_score/clean_indic.py", "clean_indic.py"),
    ("repaired_opd_score/run_clean_indic.py", "run_clean_indic.py"),
    ("repaired_opd_score/clean_indic_suite.py", "clean_indic_suite.py"),
    ("repaired_opd_score/run_clean_indic_suite.py", "run_clean_indic_suite.py"),
    ("repaired_opd_score/official_bfcl.py", "official_bfcl.py"),
    ("repaired_opd_score/clean_bfcl.py", "clean_bfcl.py"),
    ("repaired_opd_score/run_clean_bfcl.py", "run_clean_bfcl.py"),
    ("repaired_opd_score/vendor/bfcl_ast_checker.py", "vendor/bfcl_ast_checker.py"),
    ("spark_cpt/chat_eval.py", "spark_cpt/chat_eval.py"),
    ("spark_cpt/indic_letter_eval.py", "spark_cpt/indic_letter_eval.py"),
    ("spark_cpt/i5_recheck.py", "spark_cpt/i5_recheck.py"),
    ("spark_cpt/rl_rewards.py", "spark_cpt/rl_rewards.py"),
    ("spark_cpt/rl_code.py", "spark_cpt/rl_code.py"),
    ("spark_cpt/target_language.py", "spark_cpt/target_language.py"),
    ("spark_cpt/identity_filter.py", "spark_cpt/identity_filter.py"),
    ("Alternate direction/scripts/eval_indic_mcq.py", "indic_scripts/eval_indic_mcq.py"),
)


def code_tar(context: int) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        empty = io.BytesIO(b"")
        info = tarfile.TarInfo("spark_cpt/__init__.py")
        info.size = 0
        archive.addfile(info, empty)
        for source, target in CODE_FILES:
            archive.add(ROOT / source, arcname=target)
        blob = json.dumps(engine_config(context), indent=2).encode()
        info = tarfile.TarInfo("engine_config.json")
        info.size = len(blob)
        archive.addfile(info, io.BytesIO(blob))
    return buffer.getvalue()


RUNNER = r"""#!/bin/bash
set -uo pipefail
export HOME=/root
mkdir -p /root/w/results /root/w/model
exec >> /var/log/repaired-eval.log 2>&1
shutdown -h +720
log() { curl -sS -f --retry 3 --retry-all-errors -T /var/log/repaired-eval.log __LOG_PUT__ -o /dev/null || true; }
results() { cd /root/w && tar czf /tmp/repaired-results.tar.gz results 2>/dev/null || true; curl -sS -f --retry 3 --retry-all-errors -T /tmp/repaired-results.tar.gz __RESULT_PUT__ -o /dev/null || true; if [ -f /root/w/done.json ]; then curl -sS -f --retry 3 --retry-all-errors -T /root/w/done.json __DONE_PUT__ -o /dev/null || true; fi; }
(while sleep 60; do log; done) &
LOGPID=$!
(while sleep 300; do results; done) &
RESPID=$!
cleanup() { trap - EXIT; kill "$LOGPID" "$RESPID" 2>/dev/null || true; results; log; shutdown -h now; }
trap cleanup EXIT

date -u
nvidia-smi || true
while fuser /var/lib/dpkg/lock-frontend >/dev/null 2>&1; do sleep 15; done
export DEBIAN_FRONTEND=noninteractive
apt-get update -y
apt-get install -y aria2 ninja-build curl ca-certificates git || exit 1
curl -LsSf https://astral.sh/uv/install.sh | sh || exit 1
export PATH="$HOME/.local/bin:/opt/vllm/bin:$PATH"
uv python install 3.12 || exit 1
uv venv /opt/vllm --python 3.12 || exit 1

get() { mkdir -p "$(dirname "$2")"; curl -sS -f --retry 10 --retry-all-errors -o "$2" "$1"; }
cd /root/w
get __CODE_URL__ code.tar.gz || exit 1
tar xzf code.tar.gz || exit 1
get __PLUGIN_URL__ plugin.tgz || exit 1
tar xzf plugin.tgz -C /opt || exit 1
uv pip install --python /opt/vllm/bin/python "vllm==0.32.0" || exit 1
uv pip install --python /opt/vllm/bin/python -e /opt/Spark-plugin --no-deps || exit 1
uv pip install --python /opt/vllm/bin/python datasets safetensors immutabledict langdetect nltk absl-py emoji syllapy sacrebleu "math-verify[antlr4_13_2]" || exit 1
uv pip install --python /opt/vllm/bin/python --no-deps "lm_eval==0.4.13" || exit 1
if [ "__NEED_IFBENCH__" = "1" ] && [ ! -d /root/w/IFBench ]; then
  git clone --depth 1 https://github.com/allenai/IFBench.git /root/w/IFBench || exit 1
fi
log

__MODEL_DOWNLOADS__
echo "__MODEL_SHA__  /root/w/model/model.safetensors" | sha256sum -c || exit 1
__CONFIG_CHECKS__
echo "checkpoint verified" | tee /root/w/checkpoint-sha256.txt
log

export HF_TOKEN=$(curl -sS -f __TOKEN_URL__ || true)
export PYTHONPATH=/root/w/IFBench:/root/w
export HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=true OMP_NUM_THREADS=1 VLLM_USE_FLASHINFER_SAMPLER=0
__EVAL_ENV__
/opt/vllm/bin/python -u /root/w/runner_suite.py
echo "suite exit code $?"
results
log
"""


def render_runner(s3, s3src, spec, code_key, plugin_key, token_key):
    tag = spec["tag"]
    prefix = f"{OUT_PREFIX}/{tag}"
    model = MODELS[spec.get("model", "release")]
    context = spec["cap"]
    downloads = []
    for name, sha in model["files"].items():
        downloads.append(
            f"get {shlex.quote(src_url(s3src, 'get_object', model['prefix'] + name))} model/{name} || exit 1")
        downloads.append(f'echo "{sha}  /root/w/model/{name}" | sha256sum -c || exit 1')
    downloads.append(
        "aria2c --allow-overwrite=true --auto-file-renaming=false --max-connection-per-server=16 "
        "--split=16 --min-split-size=16M --summary-interval=30 --console-log-level=warn "
        f"--dir=/root/w/model --out=model.safetensors "
        f"{shlex.quote(src_url(s3src, 'get_object', model['prefix'] + 'model.safetensors'))} || exit 1")

    thinking = spec.get("thinking", "high")
    environment = [
        f"export SUITE={spec['suite']}",
        f"export EVAL_TAG={tag}",
        f"export EVAL_MODEL_NAME={model['eval_name']}",
        f"export EVAL_MODEL_S3=s3://{SRC_BUCKET}/{model['prefix']}",
        f"export EVAL_MODEL_SHA256={model['sha']}",
        f"export EVAL_CODE_HASH={Path(code_key).stem.split('-')[1] if Path(code_key).name.startswith('code-') and len(Path(code_key).stem.split('-')) > 3 else 'legacy'}",
        f"export CHECKPOINT_S3=s3://{SRC_BUCKET}/{model['prefix']}",
        f"export CHECKPOINT_ETAG={model['sha']}",
        "export EXPECTED_UPDATE=1415",
        f"export EVAL_THINKING={thinking}",
        f"export EVAL_CONTEXT={context}",
        f"export EVAL_VLLM_LEN={context}",
        f"export EVAL_VLLM_WAVE={512 if context <= CONTEXT_SHORT else 64}",
        "export GSM_FINISH=0",
        "export GSM_N=1319",
        f"export GSM_THINK_NEW={context}",
        f"export MMLU_REASONING={thinking}",
        f"export EVAL_MMLU_THINKING={'1' if thinking == 'high' else '0'}",
        f"export CLEAN_THINKING={'1' if thinking == 'high' else '0'}",
        f"export MMLU_THINK_NEW={context}",
        f"export MMLU_VLLM_LEN={context}",
        f"export MMLU_VLLM_WAVE={512 if context <= CONTEXT_SHORT else 64}",
    ]
    if spec.get("langs"):
        environment.append(f"export EVAL_LANGS={spec['langs']}")
    tasks = spec.get("tasks")
    if tasks:
        key = "EVAL_MMLU_TASKS" if spec["suite"] == "mmlu" else "EVAL_GSM_TASKS"
        environment.append(f"export {key}={tasks}")
    if spec.get("indic_langs"):
        environment.append(f"export GSM_INDIC_LANGS={spec['indic_langs']}")
    for key, value in spec.get("env", {}).items():
        environment.append(f"export {key}={value}")

    replacements = {
        "__LOG_PUT__": shlex.quote(url(s3, "put_object", f"{prefix}/out/runner.log")),
        "__RESULT_PUT__": shlex.quote(url(s3, "put_object", f"{prefix}/out/results.tar.gz")),
        "__DONE_PUT__": shlex.quote(url(s3, "put_object", f"{prefix}/out/done.json")),
        "__CODE_URL__": shlex.quote(url(s3, "get_object", code_key)),
        "__PLUGIN_URL__": shlex.quote(url(s3, "get_object", plugin_key)),
        "__TOKEN_URL__": shlex.quote(url(s3, "get_object", token_key)),
        "__NEED_IFBENCH__": "1" if spec.get("env", {}).get("NEED_IFBENCH") == "1" else "0",
        "__MODEL_SHA__": model["sha"],
        "__MODEL_DOWNLOADS__": "\n".join(downloads),
        "__CONFIG_CHECKS__": "",
        "__EVAL_ENV__": "\n".join(environment),
    }
    if spec["suite"] in ("math", "math_sample", "bfcl_extra", "clean", "clean_indic", "clean_bfcl"):
        decision = src_url(s3, "get_object", f"{OUT_PREFIX}/math-decision.txt")
        environment.extend([
            f"export DECISION_GET_URL={shlex.quote(decision)}",
            f"export BENCHMARK_PUT_URL={shlex.quote(url(s3, 'put_object', f'{prefix}/out/benchmark.json'))}",
            f"export FINAL_PUT_URL={shlex.quote(url(s3, 'put_object', f'{prefix}/out/final.json'))}",
        ])
        replacements["__EVAL_ENV__"] = "\n".join(environment)

    runner = RUNNER
    for marker, value in replacements.items():
        runner = runner.replace(marker, value)
    unresolved = [word for word in runner.split() if word.startswith("__") and word.endswith("__")]
    if unresolved:
        raise RuntimeError(f"unresolved markers: {unresolved}")
    return runner, prefix


def launch(spec, s3, s3src, ec2, code_key, plugin_key, token_key):
    tag = spec["tag"]
    prefix = f"{OUT_PREFIX}/{tag}"
    active = ec2.describe_instances(Filters=[
        {"Name": "tag:ci1-repaired-prefix", "Values": [prefix]},
        {"Name": "instance-state-name", "Values": ["pending", "running"]},
    ])
    if any(reservation["Instances"] for reservation in active["Reservations"]):
        raise RuntimeError(f"active instance already uses {prefix}")
    runner, _ = render_runner(s3, s3src, spec, code_key, plugin_key, token_key)
    runner_key = f"{prefix}/runner.sh"
    s3.put_object(Bucket=BUCKET, Key=runner_key, Body=runner.encode())
    runner_url = url(s3, "get_object", runner_key)
    user_data = (
        "#!/bin/bash\nshutdown -h +720\n"
        f"curl -sS -f --retry 10 -o /root/runner.sh {shlex.quote(runner_url)} "
        "&& bash /root/runner.sh || shutdown -h now\n")
    model = MODELS[spec.get("model", "release")]
    tags = [
        {"Key": "Name", "Value": f"repaired-opd-{tag}"},
        {"Key": "purpose", "Value": "user-authorized repaired-OPD vLLM scoring; AWS A10G only"},
        {"Key": "ci1-repaired-prefix", "Value": prefix},
        {"Key": "ci1-repaired-suite", "Value": tag},
        {"Key": "checkpoint", "Value": model["name"]},
        {"Key": "model_sha256", "Value": model["sha"]},
    ]
    errors = []
    for instance_type in ("g5.2xlarge", "g5.xlarge"):
        for subnet in SUBNETS:
            try:
                response = ec2.run_instances(
                    ImageId=AMI, InstanceType=instance_type, KeyName=KEY,
                    MinCount=1, MaxCount=1,
                    NetworkInterfaces=[{
                        "DeviceIndex": 0, "SubnetId": subnet, "Groups": [SG],
                        "AssociatePublicIpAddress": True}],
                    BlockDeviceMappings=[{"DeviceName": "/dev/sda1", "Ebs": {
                        "VolumeSize": 120, "VolumeType": "gp3", "DeleteOnTermination": True}}],
                    InstanceInitiatedShutdownBehavior="terminate",
                    MetadataOptions={"HttpEndpoint": "enabled", "HttpTokens": "required"},
                    UserData=user_data,
                    TagSpecifications=[
                        {"ResourceType": "instance", "Tags": tags},
                        {"ResourceType": "volume", "Tags": tags}],
                )
                instance = response["Instances"][0]
                record = {"tag": tag, "suite": spec["suite"], "model": model["name"],
                          "instance_id": instance["InstanceId"],
                          "instance_type": instance["InstanceType"],
                          "az": instance["Placement"]["AvailabilityZone"], "prefix": prefix}
                print(json.dumps({"launched": record}), flush=True)
                return record
            except botocore.exceptions.ClientError as error:
                errors.append({"tag": tag, "instance_type": instance_type,
                               "subnet": subnet, "error": error.response["Error"]["Code"]})
    raise RuntimeError(f"no A10G capacity for {tag}: {errors}")


def prepare(s3, s3src):
    contexts = (8192, CONTEXT_SHORT, CONTEXT_MATH)
    code_blobs = {context: code_tar(context) for context in contexts}
    code_hashes = {context: hashlib.sha256(blob).hexdigest()
                   for context, blob in code_blobs.items()}
    for model in MODELS.values():
        obj = s3src.head_object(Bucket=SRC_BUCKET, Key=model["prefix"] + "model.safetensors")
        if obj["ContentLength"] != model["size"]:
            raise RuntimeError(f"{model['name']} checkpoint size changed")
    plugin = s3src.get_object(Bucket=SRC_BUCKET, Key=PLUGIN_KEY)["Body"].read()
    if hashlib.sha256(plugin).hexdigest() != PLUGIN_SHA256:
        raise RuntimeError("Spark plugin tarball changed")
    plugin_key = f"{OUT_PREFIX}/spark-plugin.tgz"
    s3.put_object(Bucket=BUCKET, Key=plugin_key, Body=plugin)
    code_keys = {}
    for context in contexts:
        key = f"{OUT_PREFIX}/code-{code_hashes[context][:16]}-{context}.tar.gz"
        s3.put_object(Bucket=BUCKET, Key=key, Body=code_blobs[context])
        code_keys[context] = key
    s3.put_object(Bucket=BUCKET, Key=f"{OUT_PREFIX}/math-decision.txt", Body=b"eval\n")
    return code_keys, plugin_key


def main():
    global OUT_PREFIX
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefix", default=OUT_PREFIX)
    subparsers = parser.add_subparsers(dest="command", required=True)
    launch_parser = subparsers.add_parser("launch")
    launch_parser.add_argument("--only", help="comma-separated tags to launch")
    launch_parser.add_argument("--slots", type=int, default=0,
                               help="launch at most N jobs (free A10G slots)")
    subparsers.add_parser("status")
    subparsers.add_parser("terminate")
    args = parser.parse_args()
    OUT_PREFIX = args.prefix

    aws = session()
    s3, s3src, ec2 = aws.client("s3"), aws.client("s3"), aws.client("ec2")

    if args.command == "launch":
        code_keys, plugin_key = prepare(s3, s3src)
        specs = specifications()
        if args.only:
            wanted = set(args.only.split(","))
            specs = [spec for spec in specs if spec["tag"] in wanted]
        if args.slots:
            specs = specs[:args.slots]
        records, errors = [], []
        for spec in specs:
            try:
                records.append(launch(spec, s3, s3src, ec2,
                                      code_keys[spec["cap"]], plugin_key, "scratch/eval-hf-token"))
            except Exception as error:
                errors.append(str(error))
                print(json.dumps({"failed": spec["tag"], "error": str(error)}), flush=True)
        existing = json.loads(DEPLOYMENT.read_text()) if DEPLOYMENT.exists() else {"launches": []}
        existing["launches"] = sorted(existing.get("launches", []) + records,
                                      key=lambda record: record["tag"])
        existing["errors"] = errors
        existing["updated"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        DEPLOYMENT.write_text(json.dumps(existing, indent=2))
        print(json.dumps({"launch_complete": len(records), "errors": errors}, indent=2))
        if errors:
            raise SystemExit(1)

    elif args.command == "status":
        response = ec2.describe_instances(Filters=[
            {"Name": "tag:purpose", "Values": ["user-authorized repaired-OPD vLLM scoring; AWS A10G only"]}])
        found = [
            i for r in response["Reservations"] for i in r["Instances"]
            if {t["Key"]: t["Value"] for t in i.get("Tags", [])}
            .get("ci1-repaired-prefix", "").startswith(OUT_PREFIX)
            and i["State"]["Name"] in {"pending", "running"}
        ]
        instances = []
        for instance in sorted(found, key=lambda i: i["LaunchTime"]):
            tags = {t["Key"]: t["Value"] for t in instance.get("Tags", [])}
            instances.append({"id": instance["InstanceId"], "tag": tags.get("ci1-repaired-suite"),
                              "state": instance["State"]["Name"], "type": instance["InstanceType"],
                              "launched": instance["LaunchTime"].isoformat()})
        objects = s3.list_objects_v2(Bucket=BUCKET, Prefix=OUT_PREFIX)
        artifacts = [
            {"key": item["Key"], "size": item["Size"], "modified": item["LastModified"].isoformat()}
            for item in objects.get("Contents", [])
            if item["Key"].endswith(("done.json", "final.json", "results.tar.gz"))
        ]
        print(json.dumps({"instances": instances, "artifacts": artifacts}, indent=2))

    elif args.command == "terminate":
        response = ec2.describe_instances(Filters=[
            {"Name": "tag:purpose", "Values": ["user-authorized repaired-OPD vLLM scoring; AWS A10G only"]}])
        found = [
            i for r in response["Reservations"] for i in r["Instances"]
            if {t["Key"]: t["Value"] for t in i.get("Tags", [])}
            .get("ci1-repaired-prefix", "").startswith(OUT_PREFIX)]
        ids = [i["InstanceId"] for i in found
               if i["State"]["Name"] in {"pending", "running", "stopping", "stopped"}]
        if ids:
            ec2.terminate_instances(InstanceIds=ids)
        print(json.dumps({"terminated": ids, "prefix": OUT_PREFIX}))


if __name__ == "__main__":
    main()
