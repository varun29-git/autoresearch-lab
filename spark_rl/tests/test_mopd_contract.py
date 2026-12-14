"""MOPD token-budget and immutable-teacher regressions."""
import copy
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import pytest
import torch
from spark_cpt.rl_train import Dist
from spark_rl.mopd import MopdConsolidator, pack_distill_sequences, response_budget


def test_response_budget_does_not_truncate_prompt_or_invent_response_capacity():
    prompt=[0,7,8,9]
    assert response_budget(prompt,100,8)==5
    assert prompt==[0,7,8,9]
    assert response_budget(prompt,2,8)==2
    for p,c in [([],3),([0]*9,3),([0],0),([0],True)]:
        with pytest.raises(ValueError):response_budget(p,c,8)


def test_pack_refuses_teacher_crossing_and_empty_response_masks():
    good=dict(ids=[0,3,4,1],start=2,domain='code')
    for rows in [[good,dict(good,domain='math')],[dict(good,start=0)],[dict(good,start=4)]]:
        with pytest.raises(ValueError):pack_distill_sequences(rows,8)
    row=pack_distill_sequences([good],8)[0]
    assert row['inputs'][:3].tolist()==[0,3,4]
    assert row['targets'][:3].tolist()==[3,4,1]
    assert row['mask'].tolist()==[False,True,True,False,False,False,False,False]


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__();self.tok_embeddings=torch.nn.Embedding(16,4);self.lm_head=torch.nn.Linear(4,16,bias=False)


class Sampler:
    def __init__(self,extra=0):self.extra=extra;self.requests=[]
    def load_from(self,model):pass
    def generate(self,prompts,caps,**kwargs):
        self.requests.append((copy.deepcopy(prompts),list(caps)))
        return [dict(ids=[3]*(cap+self.extra),finished=False) for cap in caps]


def consolidator(teacher=None,sampler=None):
    student=Model();teacher=teacher or copy.deepcopy(student).requires_grad_(False)
    optimizer=torch.optim.AdamW(student.parameters(),lr=1e-4)
    for g in optimizer.param_groups:g['base_lr']=1e-4
    return MopdConsolidator(student=student,teacher_models={'code':teacher},sampler=sampler or Sampler(),
        tokenizer=SimpleNamespace(decode=lambda ids,**kwargs:'x'),optimizer=optimizer,dist=Dist(),device=torch.device('cpu'),
        pack_length=8,microbatch=1,forward_hidden_fn=lambda batch,model:model.tok_embeddings(torch.tensor(np.stack([r['inputs'] for r in batch]))),
        render_prompt_fn=lambda *args,**kwargs:[0,4,5,6])


def test_mopd_preserves_sampled_tokens_and_frozen_teacher():
    c=consolidator();before={k:v.clone() for k,v in c.teacher_models['code'].state_dict().items()}
    pools={'code':[dict(id='code1',messages=[dict(role='user',content='x')],cap=100,mode='off')]}
    with patch('spark_rl.mopd.verify_many',return_value=[SimpleNamespace(correct=False)]):
        report=c.step(pools,step=0,prompts_per_rank=1,group=1)
    assert c.sampler.requests[0][1]==[5]
    assert report['tokens']==5
    assert all(torch.equal(before[k],v) for k,v in c.teacher_models['code'].state_dict().items())
    bad=consolidator(sampler=Sampler(extra=1))
    with patch('spark_rl.mopd.verify_many',return_value=[SimpleNamespace(correct=False)]):
        with pytest.raises(RuntimeError,match='exceeded'):bad.step(pools,step=0,prompts_per_rank=1,group=1)


def test_trainable_teacher_is_rejected():
    with pytest.raises(ValueError,match='frozen'):consolidator(teacher=Model())


def test_parent_anchor_is_explicit_and_not_a_specialist_promotion(tmp_path):
    from spark_rl.teacher_admission import certify_parent_anchor,require_teacher_admission
    from spark_rl.mopd import load_teacher_models
    parent=tmp_path/'model.safetensors';parent.write_bytes(b'parent-artifact')
    for domain in ['science','math']:certify_parent_anchor(parent,parent,domain)
    with pytest.raises(ValueError,match='independent teacher'):require_teacher_admission(parent,'science')
    assert require_teacher_admission(parent,'science',allow_parent_anchor=True)['role']=='retention_only'
    calls=[]
    def build(path):calls.append(path);return Model().eval().requires_grad_(False)
    teachers,_,_=load_teacher_models({'science':parent,'math':parent},build_teacher_fn=build,
        device=torch.device('cpu'),parent_anchor_domains=('science','math'))
    assert teachers['science'] is teachers['math']
    assert len(calls)==1
    changed=tmp_path/'other.safetensors';changed.write_bytes(b'changed')
    with pytest.raises(ValueError):certify_parent_anchor(changed,parent,'science')
    parent.write_bytes(b'modified')
    with pytest.raises(ValueError):require_teacher_admission(parent,'science',allow_parent_anchor=True)
