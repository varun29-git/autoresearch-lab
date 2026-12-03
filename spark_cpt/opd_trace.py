"""Bounded traces of real student samples and teacher supervision; no new rollout."""
from __future__ import annotations

import json
from pathlib import Path

import torch


def append_trace(root, rank, record, *, maximum_bytes=16<<20, backups=2):
    root=Path(root);root.mkdir(exist_ok=True,parents=True)
    path=root/f'rank-{rank}.jsonl'
    encoded=json.dumps(record,ensure_ascii=False,allow_nan=False)+'\n'
    if len(encoded.encode())>maximum_bytes:
        raise ValueError('one training trace exceeds its file bound')
    if path.exists() and path.stat().st_size+len(encoded.encode())>maximum_bytes:
        oldest=path.with_suffix(f'.jsonl.{backups}')
        if oldest.exists():oldest.unlink()
        for i in range(backups-1,0,-1):
            old=path.with_suffix(f'.jsonl.{i}')
            if old.exists():old.replace(path.with_suffix(f'.jsonl.{i+1}'))
        path.replace(path.with_suffix('.jsonl.1'))
    with path.open('a') as handle:
        handle.write(encoded)


@torch.no_grad()
def distribution_sample(student_hidden, student_weight, teacher_hidden, teacher_weight,
                        mask, support, *, positions=8, topk=5, eos_id=1):
    """Project a few existing hidden states; leave the differentiable loss alone."""
    where=mask.bool().nonzero()
    if not len(where):return []
    indices=torch.linspace(0,len(where)-1,min(positions,len(where)),device=where.device).long()
    chosen=where[indices]
    ids=torch.tensor(support.generation_ids,device=student_hidden.device)
    student=student_hidden[chosen[:,0],chosen[:,1]]
    teacher=teacher_hidden[chosen[:,0],chosen[:,1]]
    sw=student_weight.index_select(0,ids).to(student.dtype)
    tw=teacher_weight.index_select(0,ids).to(teacher.dtype)
    ps=torch.nn.functional.linear(student,sw).float().softmax(-1)
    pt=torch.nn.functional.linear(teacher,tw).float().softmax(-1)
    eos=list(support.generation_ids).index(eos_id)
    result=[]
    for i,(row,at) in enumerate(chosen.tolist()):
        def top(probability):
            values,columns=probability.topk(min(topk,len(ids)))
            return [dict(id=int(ids[j]),probability=float(v)) for v,j in zip(values,columns)]
        result.append(dict(row=row,position=at,student_top=top(ps[i]),teacher_top=top(pt[i]),
                           student_eos=float(ps[i,eos]),teacher_eos=float(pt[i,eos])))
    return result
