"""Render the authorized QAD staging and two-MI300X Kubernetes jobs.

The local command creates only external files. Apply the manifests with kubectl;
this module itself never contacts a cluster or launches hardware.
"""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile

from spark_cpt.data import file_sha
from spark_cpt.qad_prepare import source_files

IMAGE='rocm/pytorch@sha256:cc9b00f90b85c97b015b040fa55c8d1b404b7cacc6ad57d74ee3451c97508da1'
NAME='spark-qad-int2-20261207'
ROOT='/data/spark-qad-int2-20261207'
PACKAGES='numpy==2.2.6 transformers==4.57.1 tokenizers==0.22.2 safetensors==0.6.2 boto3==1.40.76 requests==2.32.5 einops==0.8.1 datasets==4.4.1 pyarrow==22.0.0 orjson==3.11.4 gguf==0.17.1 evalplus==0.3.1 lm_eval==0.4.13 nltk==3.9.2 sentencepiece==0.2.1 mistral-common==1.9.1 protobuf==5.29.6 pytest'


def job(name,script,gpu,source_digest):
    return dict(apiVersion='batch/v1',kind='Job',metadata=dict(name=name,namespace='sias',
        labels=dict(app='spark-qad-int2',hardware='mi300x')),
      spec=dict(backoffLimit=0,completions=1,parallelism=1,ttlSecondsAfterFinished=604800,
        activeDeadlineSeconds=345600,template=dict(metadata=dict(labels=dict(app='spark-qad-int2')),
        spec=dict(restartPolicy='Never',automountServiceAccountToken=False,
          nodeSelector={'kubernetes.io/hostname':'kube-gpu'},terminationGracePeriodSeconds=900,
          containers=[dict(name='qad',image=IMAGE,imagePullPolicy='IfNotPresent',
            command=['bash','-eu','-o','pipefail','-c',script],
            env=[dict(name='CAMPAIGN_ROOT',value=ROOT),dict(name='PYTHONPATH',value=ROOT+'/source'),
              dict(name='OMP_NUM_THREADS',value='4'),dict(name='OPENBLAS_NUM_THREADS',value='1'),
              dict(name='PYTHONUNBUFFERED',value='1'),dict(name='PYTORCH_ROCM_ARCH',value='gfx942'),
              dict(name='GPU_ARCHS',value='gfx942'),dict(name='AITER_USE_SYSTEM_TRITON',value='1'),
              dict(name='MAX_JOBS',value='8'),dict(name='AITER_MAX_JOBS',value='8'),
              dict(name='AWS_ACCESS_KEY_ID',valueFrom=dict(secretKeyRef=dict(name='translation-aws',key='access_key_id'))),
              dict(name='AWS_SECRET_ACCESS_KEY',valueFrom=dict(secretKeyRef=dict(name='translation-aws',key='secret_access_key'))),
              dict(name='AWS_DEFAULT_REGION',value='us-east-1'),
              dict(name='AITER_JIT_DIR',value=ROOT+'/runtime/cache/aiter'),
              dict(name='TRITON_CACHE_DIR',value=ROOT+'/runtime/cache/triton'),
              dict(name='QAD_SOURCE_SHA256',value=source_digest)],
            resources=dict(requests={'amd.com/gpu':str(gpu),'cpu':'8','memory':('32Gi' if gpu==0 else '128Gi')},
              limits={'amd.com/gpu':str(gpu),'cpu':('8' if gpu==0 else '16'),'memory':('64Gi' if gpu==0 else '256Gi')}),
            volumeMounts=[dict(name='data',mountPath='/data'),dict(name='shm',mountPath='/dev/shm')],
            securityContext=dict(allowPrivilegeEscalation=False,capabilities=dict(add=['IPC_LOCK'])))],
          volumes=[dict(name='data',hostPath=dict(path='/var/lib/sias-ci1',type='Directory')),
            dict(name='shm',emptyDir=dict(medium='Memory',sizeLimit='4Gi'))]))))


STAGE=r'''
export HOME="$CAMPAIGN_ROOT/runtime/home" TMPDIR="$CAMPAIGN_ROOT/runtime/tmp" PIP_CACHE_DIR="$CAMPAIGN_ROOT/runtime/pip-cache"
mkdir -p "$HOME" "$TMPDIR" "$PIP_CACHE_DIR"
root="$CAMPAIGN_ROOT"
mkdir -p "$root/source" "$root/private" "$root/runtime/cache/aiter" "$root/runtime/cache/triton" /opt/qad
ln -sfn "$root/runtime/aiter" /opt/qad/aiter
ln -sfn "$root/runtime/llama.cpp" /opt/qad/llama.cpp
ln -sfn "$root/runtime/llama-build" /opt/qad/llama-build
apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends git cmake ninja-build build-essential libcurl4-openssl-dev
python -m pip install --no-cache-dir numpy==2.2.6 transformers==4.57.1 tokenizers==0.22.2 safetensors==0.6.2 boto3==1.40.76 requests==2.32.5 einops==0.8.1 datasets==4.4.1 pyarrow==22.0.0 orjson==3.11.4 gguf==0.17.1 evalplus==0.3.1 lm_eval==0.4.13 nltk==3.9.2 sentencepiece==0.2.1 mistral-common==1.9.1 protobuf==5.29.6 pytest
python - <<'PY'
from pathlib import Path
import boto3,hashlib,tarfile,io
s3=boto3.client('s3',region_name='us-east-1')
response=s3.get_object(Bucket='nemotron-training-data-us-east-1',Key='spark-cpt/qad-ready-20261207/controls.tgz')
data=response['Body'].read();response['Body'].close()
assert hashlib.sha256(data).hexdigest()=='__CONTROLS_ARCHIVE_SHA256__'
with tarfile.open(fileobj=io.BytesIO(data),mode='r:gz') as archive:
    for member in archive.getmembers():
        path=Path(member.name)
        if path.is_absolute() or '..' in path.parts or member.issym() or member.islnk():
            raise ValueError('unsafe controls archive')
    archive.extractall('/data/spark-qad-int2-20261207')
PY
python - <<'PY'
from pathlib import Path
import boto3,hashlib,tarfile
s3=boto3.client('s3',region_name='us-east-1')
response=s3.get_object(Bucket='nemotron-training-data-us-east-1',Key='spark-cpt/qad-ready-20261207/source.tgz')
data=response['Body'].read();response['Body'].close()
assert hashlib.sha256(data).hexdigest()=='__SOURCE_ARCHIVE_SHA256__'
with tarfile.open(fileobj=__import__('io').BytesIO(data),mode='r:gz') as source:
    for member in source.getmembers():
        path=Path(member.name)
        if path.is_absolute() or '..' in path.parts or member.issym() or member.islnk():
            raise ValueError('unsafe source archive')
    source.extractall('/data/spark-qad-int2-20261207/source')
PY
actual=$(python -c 'from spark_cpt.qad_prepare import source_files; import hashlib,json; print(hashlib.sha256(json.dumps(source_files("/data/spark-qad-int2-20261207/source"),sort_keys=True).encode()).hexdigest())')
[[ "$actual" == "$QAD_SOURCE_SHA256" ]]
python -m spark_cpt.qad_issue --root "$root"
python -m spark_cpt.qad_campaign stage --root "$root"
# The pinned base image does not include the reviewed AITER/llama.cpp build.
if [[ ! -d "$root/runtime/aiter" ]]; then
  git clone https://github.com/ROCm/aiter.git /opt/qad/aiter
  git -C /opt/qad/aiter checkout --detach ddf072fc3b3ab9e65ff3ddd745d5dd33c9775dc3
  git -C /opt/qad/aiter submodule update --init --recursive
  python -m pip install --no-cache-dir -r /opt/qad/aiter/requirements.txt
  PREBUILD_KERNELS=0 python -m pip install --no-deps --no-build-isolation /opt/qad/aiter
fi
if [[ ! -d "$root/runtime/llama.cpp" ]]; then
  git clone https://github.com/ggml-org/llama.cpp.git /opt/qad/llama.cpp
  git -C /opt/qad/llama.cpp checkout --detach 5fdfa6282936576d2f352d4b97f397a109f207a6
  cmake -S /opt/qad/llama.cpp -B /opt/qad/llama-build -G Ninja -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx942 -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=OFF -DLLAMA_OPENSSL=OFF
  cmake --build /opt/qad/llama-build --target llama-server llama-tokenize --parallel 8
fi
ln -sfn /opt/qad/llama.cpp "$root/runtime/llama.cpp"
ln -sfn /opt/qad/llama-build "$root/runtime/llama-build"
python -m spark_cpt.qad_prepare bind-template --root "$root" --llama-cpp /opt/qad/llama.cpp --reserve-gib 440
python -m spark_cpt.qad_prepare audit --root "$root" --llama-cpp "$root/runtime/llama.cpp"
'''

ADMIT=r'''
root="$CAMPAIGN_ROOT"
python -m spark_cpt.qad_prepare audit --root "$root" --llama-cpp /opt/qad/llama.cpp
python - <<'PY'
import torch
assert torch.cuda.is_available() and torch.cuda.device_count()==2
assert torch.version.hip
for i in range(2):
    name=torch.cuda.get_device_name(i).upper()
    assert 'MI300X' in name and 'H100' not in name,name
    print(i,name,flush=True)
PY
exec python -u -m spark_cpt.qad_campaign start --root "$root"
'''


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',required=True);parser.add_argument('--output',required=True)
    parser.add_argument('--campaign',required=True)
    args=parser.parse_args();output=Path(args.output).resolve();output.mkdir(parents=True,exist_ok=True)
    files=source_files(args.source);digest=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
    with tarfile.open(output/'source.tgz','w:gz') as archive:
        for name in sorted(files):archive.add(Path(args.source)/name,arcname=name)
    archive_sha=hashlib.sha256((output/'source.tgz').read_bytes()).hexdigest()
    campaign=Path(args.campaign)
    with tarfile.open(output/'controls.tgz','w:gz') as archive:
        for name in ('campaign.json','teacher-repair-admission.json','PREPARATION_STATUS.json','tokenizer-identity-check.json'):
            archive.add(campaign/name,arcname=('teacher/'+name if name=='tokenizer-identity-check.json' else name))
    controls_sha=hashlib.sha256((output/'controls.tgz').read_bytes()).hexdigest()
    stage=STAGE.replace('__SOURCE_ARCHIVE_SHA256__',archive_sha).replace('__CONTROLS_ARCHIVE_SHA256__',controls_sha)
    (output/'stage-job.json').write_text(json.dumps(job(NAME+'-stage',stage,0,digest),indent=2)+'\n')
    (output/'campaign-job.json').write_text(json.dumps(job(NAME,ADMIT,2,digest),indent=2)+'\n')
    print(json.dumps(dict(output=str(output),source_sha256=digest,source_files=len(files),
        staging_gpu=0,campaign_gpu=2,hardware='MI300X',next='Upload source.tgz, create the access secret, and apply stage-job.json'),indent=2))


if __name__=='__main__':main()
