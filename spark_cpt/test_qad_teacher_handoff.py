import hashlib
import json

import pytest

from spark_cpt.qad_campaign import require_repaired_teacher


def test_teacher_handoff_rejects_missing_forced_or_different_checkpoint(tmp_path):
    config=dict(teacher=dict(files={'model.safetensors':dict(sha256='model'),'tokenizer.json':dict(sha256='tokenizer')}))
    with pytest.raises(ValueError,match='teacher-first'):require_repaired_teacher(tmp_path,config)
    proof=dict(schema='spark_teacher_repair_admission_v1',passed=True,ordinary_decoding=True,
        forced_close_used=False,teacher_model_sha256='model',tokenizer_sha256='tokenizer',
        heldout_regression_checks_passed=True)
    def publish():
        path=tmp_path/'teacher.json';data=json.dumps(proof).encode();path.write_bytes(data)
        config['teacher_repair_admission']=dict(path=path.name,sha256=hashlib.sha256(data).hexdigest())
    publish();assert require_repaired_teacher(tmp_path,config)==proof
    proof['forced_close_used']=True;publish()
    with pytest.raises(ValueError,match='natural-termination'):require_repaired_teacher(tmp_path,config)
    proof['forced_close_used']=False;proof['teacher_model_sha256']='other';publish()
    with pytest.raises(ValueError,match='natural-termination'):require_repaired_teacher(tmp_path,config)
