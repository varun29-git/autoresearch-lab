"""Outcome-qualified teacher supervision bound to model and prompt contracts."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
from spark_cpt import rl_rewards as R


def teacher_fingerprint(path):
    root=Path(path)
    paths=[root] if root.is_file() else sorted(root.glob('*.safetensors'))+sorted(root.glob('*.pt'))
    if not paths:raise ValueError('teacher weights are required for qualification')
    if root.is_dir():
        paths += [root/name for name in ('config.json','tokenizer.json','chat_template.jinja') if (root/name).is_file()]
    h=hashlib.sha256()
    for p in paths:
        h.update(p.name.encode())
        with p.open('rb') as stream:
            for block in iter(lambda:stream.read(8<<20),b''):h.update(block)
    return h.hexdigest()


def qualification_key(row,teacher_sha,cap=None):
    contract={k:row.get(k) for k in ('id','family','prompt_ids','ids','start','messages','target','gold','check','mode','lang','tools')}
    contract.update(teacher_sha256=teacher_sha,cap=row.get('cap') if cap is None else cap,
        verifier_sha256=hashlib.sha256(Path(R.__file__).read_bytes()).hexdigest())
    from spark_cpt import opd_validation_scoring
    contract['code_verifier_sha256']=hashlib.sha256(Path(opd_validation_scoring.__file__).read_bytes()).hexdigest()
    return hashlib.sha256(json.dumps(contract,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def verify_teacher(row,text,*,client=None):
    if row.get('gold') is None:return False
    if row.get('mode') in ('low','high') and '</think>' not in text:return False
    check=row.get('check') or {'math':'math','science':'letter','code':'code'}.get(row.get('budget_bucket'))
    if check=='math':return bool(R.math_reward(text,row['gold'])>=1.)
    if check=='letter':return bool(R.mcq_letter_reward(text,row['gold'])>=1.)
    if check=='code':
        if client is None:raise ValueError('teacher code verification requires the approved external sandbox')
        from spark_cpt.opd_validation_scoring import grade_code
        return bool(grade_code(row,text,client)['score']>=1.)
    return False


def admitted_teacher_sample(row,verdict,teacher_sha):
    return bool(verdict and verdict.get('finished') and verdict.get('closed') and not verdict.get('looped')
        and verdict.get('verified_correct') is True
        and verdict.get('qualification_key')==qualification_key(row,teacher_sha))
