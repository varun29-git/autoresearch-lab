import json

import numpy as np
import pytest

from spark_cpt.data import decode
from spark_cpt.qad_alignment import repack
from spark_cpt.qad_release import validate
from spark_cpt.qad_release_audit import descriptors,full_readback
from spark_cpt.qad_shard import pack_batch
from spark_cpt.test_qad_shard import row


def fixture(tmp_path):
    root=tmp_path/'original'
    receipt=pack_batch([row(str(i),7) for i in range(13)],root,number=1,length=64,
        tokenizer_sha256='t',exclusions_sha256='e',plan_sha256='p',uri='file://'+str(root),seed='test')
    return root,receipt


def documents(root,receipt):
    payload=np.fromfile(root/receipt['payload']['uri'].rsplit('/',1)[-1],dtype='<u2').reshape(-1,64)
    result={}
    for ids,line in zip(payload,(root/receipt['index']['uri'].rsplit('/',1)[-1]).read_text().splitlines()):
        descriptor=json.loads(line); labels,positions,_=decode(ids,descriptor)
        for segment in descriptor['segments']:
            lo,hi=segment['start'],segment['end']
            result[segment['document']['id']]=(ids[lo:hi].tolist(),labels[lo:hi].tolist(),positions[lo:hi].tolist())
    return result


def test_two_rank_alignment_preserves_every_input_label_and_position(tmp_path):
    root,original=fixture(tmp_path)
    assert original['sequences']%2==1
    out=tmp_path/'aligned'
    changed=repack(original,root/'part-000001.uint16',root/'part-000001.segments.jsonl',out,'file://'+str(out))
    assert changed['sequences']==original['sequences']+1
    assert changed['valid_targets']==original['valid_targets']
    assert documents(root,original)==documents(out,changed)
    assert changed['qad_counts']==original['qad_counts']


def test_release_refuses_incorrect_budget_or_tokenizer(tmp_path):
    _,receipt=fixture(tmp_path)
    n=receipt['valid_targets']
    assert validate([receipt],{'indic_retention':n},'t','e')['scored_targets']==n
    with pytest.raises(ValueError,match='budgets differ'):
        validate([receipt],{'indic_retention':n-1},'t','e')
    with pytest.raises(ValueError,match='tokenizer or exclusion mismatch'):
        validate([receipt],{'indic_retention':n},'other','e')
    with pytest.raises(ValueError,match='duplicate released payload'):
        validate([receipt,receipt],{'indic_retention':2*n},'t','e')


def test_independent_descriptor_audit_catches_counts_duplicates_and_split(tmp_path):
    import copy
    import hashlib
    root,receipt=fixture(tmp_path)
    path=root/'part-000001.segments.jsonl'
    rows=[json.loads(line) for line in path.read_text().splitlines()]
    for item in rows:
        for segment in item['segments']:
            doc=segment['document']
            while int.from_bytes(hashlib.sha256(doc['family'].encode()).digest()[:8],'little')%1000==0:
                doc['family']+='x'
    body=('\n'.join(json.dumps(r) for r in rows)+'\n').encode()
    seen=set()
    assert descriptors(receipt,body,'train',seen)==receipt['qad_views']
    with pytest.raises(ValueError,match='duplicate release view'):
        descriptors(receipt,body,'train',seen)
    with pytest.raises(ValueError,match='family split differs'):
        descriptors(receipt,body,'validation',set())
    wrong=copy.deepcopy(receipt); wrong['qad_counts']['mode/off']=wrong['qad_counts'].get('mode/off',0)+1
    with pytest.raises(ValueError,match='descriptor count differs'):
        descriptors(wrong,body,'train',set())


def test_full_readback_uses_the_actual_training_reader(tmp_path,monkeypatch):
    selected={}; bodies={}
    for split in ('train','validation'):
        folder=tmp_path/'source'/split
        receipt=pack_batch([row(split,7)],folder,number=1,length=64,tokenizer_sha256='t',
            exclusions_sha256='e',plan_sha256='p',uri=f's3://owned/dataset/{split}/hi_indic/shards',seed='test')
        selected[split]=[receipt]
        for field in ('payload','index','index_offsets'):
            spec=receipt[field];bodies[spec['uri']]=(folder/spec['uri'].rsplit('/',1)[-1]).read_bytes()
    monkeypatch.setattr('spark_cpt.qad_release_audit.fetch',lambda maps,spec:bodies[spec['uri']])
    config=dict(bucket='owned',output_prefix='dataset',tokenizer_sha256='t',
        source_to_bucket={'native':'indic_retention'},budgets={'indic_retention':8},full_reader_reserve_gib=0)
    result=full_readback(config,selected,{},tmp_path)
    assert result['train']['scored_targets']==result['validation']['scored_targets']==8
    assert result['train']['unique_views']==result['validation']['unique_views']==1
