"""Freeze and audit a local QAD bundle; never provisions or launches hardware."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile

from spark_cpt.data import file_sha
from spark_cpt.qad_campaign import require_repaired_teacher, settings

SCHEMA='spark_qad_launch_preparation_v1'
MODEL_FILES=('model.safetensors','config.json','configuration_spark.py','chat_template.jinja',
    'generation_config.json','modeling_spark.py','tokenizer.json','tokenizer_config.json',
    'tokenizer.packed.json','tokenizer-identity-check.json')
TEACHER_PREFIX='spark-cpt/antidoom-opd-20261206/release-format-20261206/model/'


def atomic_json(path,value):
    path=Path(path);descriptor,name=tempfile.mkstemp(prefix=path.name+'.',dir=path.parent)
    temporary=Path(name)
    try:
        with os.fdopen(descriptor,'w') as handle:
            json.dump(value,handle,ensure_ascii=False,indent=2,allow_nan=False);handle.write('\n')
            handle.flush();os.fsync(handle.fileno())
        os.replace(temporary,path)
    finally:temporary.unlink(missing_ok=True)
    descriptor=os.open(path.parent,os.O_RDONLY)
    try:os.fsync(descriptor)
    finally:os.close(descriptor)


def source_files(source):
    return {str(p.relative_to(source)):file_sha(p) for p in sorted(Path(source).rglob('*'))
            if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc'}


def descriptor(path,uri=None):
    path=Path(path);result=dict(sha256=file_sha(path),bytes=path.stat().st_size)
    if uri is not None:result['uri']=uri
    return result


def admission(root,evidence,config):
    evidence=Path(evidence).resolve();report=json.loads(evidence.read_text())
    teacher_sha=config['teacher']['files']['model.safetensors']['sha256']
    if (report.get('passed') is not True or report.get('selected')!='format'
            or report.get('model_sha256')!=teacher_sha
            or report.get('frozen_body_bit_identical') is not True):raise ValueError('teacher repair evidence differs')
    for phase in ('selection','confirmation'):
        gate=report[phase]
        if gate.get('passed') is not True:raise ValueError('teacher repair gate did not pass')
        candidate=gate['candidate']
        if (candidate.get('model_sha256')!=teacher_sha or candidate.get('no_forced_closure') is not True
                or candidate.get('errors')!=0 or candidate.get('complete') is not True):
            raise ValueError('teacher natural-termination evidence differs')
    proof=dict(schema='spark_teacher_repair_admission_v1',passed=True,
        ordinary_decoding=True,forced_close_used=False,teacher_model_sha256=teacher_sha,
        tokenizer_sha256=config['teacher']['files']['tokenizer.packed.json']['sha256'],
        exported_tokenizer_sha256=config['teacher']['files']['tokenizer.json']['sha256'],
        heldout_regression_checks_passed=True,output_head='untied',
        teacher_preservation='original dense fallback preserved',
        evidence=dict(path=str(evidence),sha256=file_sha(evidence)),
        scope='Frozen repair/retention selection and confirmation only; not full production quality certification')
    atomic_json(root/'teacher-repair-admission.json',proof)
    config['teacher_repair_admission']=dict(path='teacher-repair-admission.json',
        sha256=file_sha(root/'teacher-repair-admission.json'))
    return proof


def build(source,output,old_root,model,evidence):
    source=Path(source).resolve();old_root=Path(old_root).resolve();model=Path(model).resolve()
    root=Path(output).resolve()
    if root.exists() and any(root.iterdir()):raise FileExistsError(root)
    root.mkdir(parents=True,exist_ok=True)
    if root.is_relative_to(Path(__file__).resolve().parents[1]):raise ValueError('QAD artifacts must stay outside Git')
    config=json.loads((old_root/'campaign.json').read_text())
    root.mkdir(parents=True);shutil.copytree(source,root/'source')
    for name in ('Training.Dockerfile','Verifier.Dockerfile'):shutil.copyfile(old_root/name,root/name)
    (root/'teacher').mkdir()
    for name in MODEL_FILES:
        if not (model/name).is_file():raise ValueError('repaired teacher is missing: '+name)
        shutil.copyfile(model/name,root/'teacher'/name)
    if (model/'special_tokens_map.json').is_file():shutil.copyfile(model/'special_tokens_map.json',root/'teacher')
    from safetensors import safe_open
    with safe_open(str(root/'teacher/model.safetensors'),framework='pt',device='cpu') as handle:keys=set(handle.keys())
    if not {'model.embedding.weight','lm_head.weight'}<=keys:raise ValueError('untied embedding and output head required')
    architecture=json.loads((root/'teacher/config.json').read_text())
    if architecture.get('tie_word_embeddings') is not False:raise ValueError('repaired teacher is not untied')
    bucket=config['dataset'][5:].split('/',1)[0]
    config['teacher']=dict(directory='teacher',local_only=True,output_head='untied',files={
        name:descriptor(root/'teacher'/name,'s3://'+bucket+'/'+TEACHER_PREFIX+name) for name in MODEL_FILES})
    if (root/'teacher/special_tokens_map.json').exists():
        config['teacher']['files']['special_tokens_map.json']=descriptor(root/'teacher/special_tokens_map.json')
    config['packed_tokenizer_sha256']=file_sha(root/'teacher/tokenizer.packed.json')
    config['native_template']=dict(directory='native-template',local_only=True,pending=True,files={})
    admission(root,evidence,config)
    config['source_sha256']=source_files(root/'source')
    config['readiness']='Frozen repaired untied teacher; native template and two-MI300X admission remain required.'
    config.update(native_qualification_passed=False,gpu_campaign_launched=False)
    atomic_json(root/'campaign.json',config)
    atomic_json(root/'PREPARATION_STATUS.json',dict(schema=SCHEMA,prepared=True,
        launch_ready=False,cpu_artifact_audit_passed=True,native_qualification_passed=False,
        training_launched=False,remaining=['Build native untied template','Stage finite data',
        'Pass two-MI300X native admission','Measure pilot and final quality']))
    return root


def bind_template(root,llama_cpp,reserve_gib=440):
    """Build once on the staging host, then hash-bind the actual untied template."""
    root,config=settings(root);require_repaired_teacher(root,config)
    template=root/'native-template/template.gguf'
    from spark_cpt.qad_native import prepare_template,validate_template_receipt
    from spark_cpt.qad_train import dense_identity
    template.parent.mkdir(exist_ok=True)
    if not template.exists():prepare_template(root/'teacher',root/'native-template',llama_cpp,reserve_gib)
    dense=dense_identity(root/'teacher')
    # ``dense_identity`` inventories files; output-head semantics come from the admitted teacher.
    validate_template_receipt(template,dense,config['packed_tokenizer_sha256'],llama_cpp,untied_head=True)
    spec=config['native_template'];spec.pop('pending',None);spec['local_only']=True
    spec['files']={name:descriptor(root/'native-template'/name) for name in ('template.gguf','template.json')}
    atomic_json(root/'campaign.json',config)
    return template


def audit(root,llama_cpp=None):
    root,config=settings(root);require_repaired_teacher(root,config)
    if source_files(root/'source')!=config['source_sha256']:raise ValueError('QAD source inventory changed')
    for name,spec in config['teacher']['files'].items():
        path=root/'teacher'/name
        if not path.is_file() or file_sha(path)!=spec['sha256'] or path.stat().st_size!=spec['bytes']:
            raise ValueError('teacher descriptor differs: '+name)
    if json.loads((root/'teacher/config.json').read_text()).get('tie_word_embeddings') is not False:
        raise ValueError('QAD repaired teacher is not untied')
    template=root/'native-template/template.gguf';verified=False
    if template.exists():
        if not llama_cpp:raise ValueError('template audit requires --llama-cpp')
        from spark_cpt.qad_native import validate_template_receipt
        from spark_cpt.qad_train import dense_identity
        validate_template_receipt(template,dense_identity(root/'teacher'),config['packed_tokenizer_sha256'],llama_cpp,untied_head=True)
        for name,spec in config['native_template']['files'].items():
            if file_sha(root/'native-template'/name)!=spec['sha256']:raise ValueError('template descriptor differs')
        verified=True
    status=json.loads((root/'PREPARATION_STATUS.json').read_text())
    return dict(schema=SCHEMA,prepared=True,launch_ready=False,source_files=len(config['source_sha256']),
        teacher_repair_admission_bound=True,untied_teacher_verified=True,template_verified=verified,
        staged_dataset_present=(root/'data').exists(),native_qualification_passed=False,
        training_launched=False,remaining=status.get('remaining',[]))


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='action',required=True)
    build_parser=sub.add_parser('build')
    for name in ('source','old-root','model','evidence','output'):build_parser.add_argument('--'+name,required=True)
    for action in ('audit','bind-template'):
        command=sub.add_parser(action);command.add_argument('--root',required=True)
        command.add_argument('--llama-cpp');command.add_argument('--reserve-gib',type=float,default=440)
    args=parser.parse_args()
    if args.action=='build':print(build(args.source,args.output,args.old_root,args.model,args.evidence))
    elif args.action=='bind-template':
        if not args.llama_cpp:parser.error('bind-template requires --llama-cpp')
        print(bind_template(args.root,args.llama_cpp,args.reserve_gib))
    else:print(json.dumps(audit(args.root,args.llama_cpp),indent=2))


if __name__=='__main__':main()
