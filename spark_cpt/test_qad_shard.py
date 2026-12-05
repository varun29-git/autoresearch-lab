import json

import numpy as np
import pytest

from spark_cpt.data import SparkPackedData
from spark_cpt.qad_data import requested_shares
from spark_cpt.qad_shard import ExactBudget, native_spans, original_family, pack_batch, target_count,view_digest


def row(name, n, *, language='hi'):
    return dict(id=name,original_id=name,family='family/'+name,lang=language,
                source='native',mode='high',ids=[0,7,8]+[11]*n+[1],loss_spans=[[3,n+4]],
                bucket='indic_retention',replay=True,exposure=1,loss_kind='native_visible')


def test_native_mask_excludes_english_thought_in_each_trained_turn():
    ids=[0,8,9,31,4,5,6,8,31,7,1]
    assert native_spans(ids,[[2,7],[8,11]],31)==[[4,7],[9,11]]
    assert native_spans(ids,[[4,7]],31)==[[4,7]]


def test_exact_budget_uses_whole_rows_and_refuses_a_shortfall():
    budget=ExactBudget(25,tail=16); accepted=[]
    for i,n in enumerate([6,7,8,4]):
        accepted.extend(budget.offer(row(str(i),n)))
    assert sum(target_count(r) for r in accepted)==7
    with pytest.raises(ValueError,match='short by 18'): budget.finish()
    accepted.extend(budget.offer(row('last',0)))
    budget.finish()
    assert sum(target_count(r) for r in accepted)==25
    assert budget.offer(row('unused',10))==[]


def test_tail_subset_can_skip_an_unsuitable_full_answer():
    budget=ExactBudget(10,tail=16)
    assert budget.offer(row('seven',6))==[]
    assert budget.offer(row('eight',7))==[]
    selected=budget.offer(row('three',2))
    assert [r['id'] for r in selected]==['seven','three']
    budget.finish()


def test_family_unifies_source_files_and_alternative_traces():
    assert original_family('en_math2low-abcdef0123456789-7-12')==original_family('en_math2high-abcdef0123456789-2-18')
    assert original_family('native-123')!='english-user-turns/123'


def test_response_identity_ignores_source_but_preserves_problem_and_solution():
    assert view_digest('same-question',[0,10,20,1],[[2,4]])==view_digest('same-question',np.array([0,99,20,1],dtype='<u2'),[[2,4]])
    assert view_digest('same-question',[0,10,20,1],[[2,4]])!=view_digest('same-question',[0,10,21,1],[[2,4]])
    assert view_digest('other-question',[0,10,20,1],[[2,4]])!=view_digest('same-question',[0,10,20,1],[[2,4]])


def test_actual_reader_preserves_masks_provenance_and_counts(tmp_path):
    rows=[row('a',8),row('b',14)]
    receipt=pack_batch(rows,tmp_path,number=1,length=64,tokenizer_sha256='tokenizer',
                       exclusions_sha256='excluded',plan_sha256='plan',uri='file://'+str(tmp_path),seed='test')
    receipts=tmp_path/'receipts'; receipts.mkdir()
    (receipts/'1.json').write_text(json.dumps(receipt))
    data=SparkPackedData(receipts,tmp_path,seed='test',block_sequences=8,microbatch=1,
                         tokenizer_sha256='tokenizer')
    data.verify_files()
    count=sum(int(np.count_nonzero(data.row(i)['targets'] != -100)) for i in range(data.total_sequences))
    assert count==receipt['valid_targets']==24
    assert receipt['qad_counts']['bucket/indic_retention']==24
    descriptors=[json.loads(x) for x in (tmp_path/'part-000001.segments.jsonl').read_text().splitlines()]
    docs=[s['document'] for d in descriptors for s in d['segments']]
    assert {d['family'] for d in docs}=={'family/a','family/b'}
    assert all(d['replay'] and d['loss_kind']=='native_visible' for d in docs)
    assert not list(tmp_path.glob('input-*'))


def test_native_batch_does_not_mix_languages_or_accept_truncation(tmp_path):
    options=dict(number=1,length=32,tokenizer_sha256='t',exclusions_sha256='e',plan_sha256='p',uri='x',seed='s')
    with pytest.raises(ValueError,match='one language'):
        pack_batch([row('a',3),row('b',3,language='en')],tmp_path,**options)
    with pytest.raises(ValueError,match='complete BOS-to-EOD'):
        pack_batch([row('long',40)],tmp_path,**options)


def test_first5b_share_override_preserves_the_default():
    assert requested_shares({})['indic_retention']==.2
    shares=dict(math=.125,code=.125,science=.125,agents_and_instructions=.125,indic_retention=.5)
    assert requested_shares({'bucket_shares':shares})==shares
    with pytest.raises(ValueError,match='positive shares'):
        requested_shares({'bucket_shares':dict(shares,indic_retention=.2)})
