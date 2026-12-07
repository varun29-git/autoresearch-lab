import hashlib
import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from spark_cpt.qad_campaign import require_repaired_teacher, settings
from spark_cpt.qad_convert import packed_tokenizer
from spark_cpt.qad_prepare import MODEL_FILES, admission, audit, source_files


def fixture(tmp_path):
    (tmp_path/'source/spark_cpt').mkdir(parents=True)
    (tmp_path/'source/spark_cpt/qad_train.py').write_text('pass\n')
    model=tmp_path/'model';model.mkdir()
    save_file({'model.embedding.weight':torch.zeros(4,2),'lm_head.weight':torch.ones(4,2)},str(model/'model.safetensors'))
    packed={'model':{'type':'BPE'},'pre_tokenizer':{},'added_tokens':[dict(id=5,content='<unk>',special=False)]}
    repaired=dict(packed,added_tokens=[dict(id=5,content='<unk>',special=True)])
    from spark_cpt.qad_convert import TOKENIZER_SHA256
    assert hashlib.sha256(json.dumps(packed).encode()).hexdigest()!=TOKENIZER_SHA256
    for name in MODEL_FILES:
        if name=='model.safetensors':continue
        (model/name).write_text('{}')
    (model/'config.json').write_text('{"tie_word_embeddings": false}')
    # Use tiny valid tokenizers for the compatibility check; their hashes are
    # admitted by monkeypatch in the focused unit test, never by production code.
    from tokenizers import Tokenizer
    from tokenizers.models import BPE
    from tokenizers.pre_tokenizers import Whitespace
    for name,unknown_special in [('tokenizer.packed.json',False),('tokenizer.json',True)]:
        tokenizer=Tokenizer(BPE(vocab={'<unk>':0,'hello':1,'world':2},merges=[],unk_token='<unk>'))
        tokenizer.pre_tokenizer=Whitespace()
        tokenizer.add_tokens(['<unk>'])
        tokenizer.save(str(model/name))
        document=json.loads((model/name).read_text())
        for token in document['added_tokens']:
            if token['content']=='<unk>':token.update(id=5,special=unknown_special)
        (model/name).write_text(json.dumps(document))
    sha=lambda name:hashlib.sha256((model/name).read_bytes()).hexdigest()
    identity=dict(passed=True,bytes_equal=False,packed_tokenizer_sha256=sha('tokenizer.packed.json'),
        repaired_export_tokenizer_sha256=sha('tokenizer.json'),full_vocab_mapping_equal=True)
    (model/'tokenizer-identity-check.json').write_text(json.dumps(identity))
    teacher=dict(files={name:dict(sha256=sha(name),bytes=(model/name).stat().st_size) for name in MODEL_FILES})
    (model/'tokenizer-identity-check.json').write_text(json.dumps(identity))
    (model/'tokenizer.json').write_text((model/'tokenizer.json').read_text().replace('<unk>','<unk>'))
    return dict(schema='spark_qad_prepared_campaign_v1',teacher=teacher,
        source_sha256=source_files(tmp_path/'source'),packed_tokenizer_sha256=sha('tokenizer.packed.json'))


def evidence(tmp_path,sha):
    candidate=dict(model_sha256=sha,no_forced_closure=True,errors=0,complete=True)
    report=dict(passed=True,selected='format',model_sha256=sha,frozen_body_bit_identical=True,
        selection=dict(passed=True,candidate=candidate),confirmation=dict(passed=True,candidate=candidate))
    path=tmp_path/'evidence.json';path.write_text(json.dumps(report));return path


def test_preparer_binds_real_evidence_and_packed_tokenizer(tmp_path,monkeypatch):
    config=fixture(tmp_path);root=tmp_path/'campaign';root.mkdir()
    (root/'source').symlink_to(tmp_path/'source',target_is_directory=True)
    import shutil
    shutil.copytree(tmp_path/'model',root/'teacher')
    config['teacher']['directory']='teacher'
    proof=admission(root,evidence(tmp_path,config['teacher']['files']['model.safetensors']['sha256']),config)
    (root/'campaign.json').write_text(json.dumps(config))
    (root/'PREPARATION_STATUS.json').write_text('{"remaining": ["native"]}')
    monkeypatch.setattr('spark_cpt.qad_convert.TOKENIZER_SHA256',config['packed_tokenizer_sha256'])
    monkeypatch.setattr('spark_cpt.qad_convert.REPAIRED_TOKENIZER_SHA256',config['teacher']['files']['tokenizer.json']['sha256'])
    assert packed_tokenizer(root/'teacher').name=='tokenizer.packed.json'
    assert require_repaired_teacher(root,config)['output_head']=='untied'
    assert audit(root)['template_verified'] is False
    assert proof['forced_close_used'] is False


def test_admission_rejects_forced_or_incomplete_evidence(tmp_path):
    config=fixture(tmp_path);root=tmp_path/'campaign';root.mkdir()
    path=evidence(tmp_path,config['teacher']['files']['model.safetensors']['sha256'])
    report=json.loads(path.read_text());report['confirmation']['candidate']['no_forced_closure']=False
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError,match='natural-termination'):admission(root,path,config)


def test_settings_rejects_changed_source(tmp_path):
    source=tmp_path/'source';source.mkdir();(source/'x.py').write_text('x')
    config={'schema':'spark_qad_prepared_campaign_v1','source_sha256':source_files(source)}
    (tmp_path/'campaign.json').write_text(json.dumps(config));settings(tmp_path)
    (source/'x.py').write_text('changed')
    with pytest.raises(ValueError,match='source changed'):settings(tmp_path)
