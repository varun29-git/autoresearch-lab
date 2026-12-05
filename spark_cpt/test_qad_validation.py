import json

import numpy as np
import pytest

from spark_cpt.data import SparkPackedData
from spark_cpt.qad_shard import pack_batch
from spark_cpt.qad_validation import CELLS,LANGS,MODES,load_row,make_plan,summarize
from spark_cpt.test_qad_shard import row


def test_selected_rows_cover_every_domain_language_and_mode_with_real_masks(tmp_path):
    receipts=tmp_path/'receipts';receipts.mkdir();mapping={}
    for number,language in enumerate(('en',*LANGS),1):
        rows=[]
        for bucket in (('math','code','science','agents_and_instructions') if language=='en' else ('indic_retention',)):
            for mode in MODES:
                key='/'.join((bucket,language,mode));item=row(key,3,language=language)
                item.update(source=bucket,mode=mode,bucket=bucket,replay=language!='en')
                rows.append(item);mapping[bucket]=bucket
        receipt=pack_batch(rows,tmp_path,number=number,length=128,tokenizer_sha256='t',exclusions_sha256='e',
            plan_sha256='p',uri='s3://owned/dataset/shards',seed='test')
        (receipts/f'{number:06}.json').write_text(json.dumps(receipt))
    data=SparkPackedData(receipts,tmp_path,seed='test',block_sequences=8,microbatch=1,tokenizer_sha256='t')
    plan=make_plan(data,mapping)
    assert set(plan['targets'])==set(CELLS)
    assert set(plan['targets'].values())=={4}
    counts=np.zeros(len(CELLS),dtype=np.int64)
    for entry in plan['rows']:
        batch=load_row(data,entry,mapping)
        assert np.array_equal(batch['groups']!=-1,batch['targets']!=-100)
        for group in batch['groups'][batch['groups']!=-1]:counts[group]+=1
    assert counts.tolist()==[4]*len(CELLS)


def test_a_worse_native_group_cannot_hide_behind_a_better_average():
    counts=[100]*len(CELLS);initial=[100.]*len(CELLS)
    baseline=summarize(initial,counts)
    changed=[10.]*len(CELLS)
    for i,key in enumerate(CELLS):
        if '/gu/' in key:changed[i]=200.
    result=summarize(changed,counts,baseline['baseline'])
    assert result['teacher_kl']<baseline['teacher_kl']
    assert result['worst_relative_kl']==2.
    assert result['groups']['domain/indic_retention/gu']['relative_to_initial']==2.
    with pytest.raises(ValueError,match='invalid held-out'):summarize(changed,[0]*len(CELLS))
