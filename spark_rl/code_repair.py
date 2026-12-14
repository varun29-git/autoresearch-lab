"""Admit code repairs only after full-suite verification of the reference.

Requests are training-only artifacts. Failed assistant attempts are context,
never supervised targets. This is verified-reference RFT, not logit OPD.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
from spark_rl.remote_verifier import validate_verdict


def verify_request(request, *, allowed_items, client):
    if request.get('schema')!='spark_code_repair_request_v1':raise ValueError('unknown repair request')
    item=request['item'];key=item['id']
    if key not in allowed_items or item!=allowed_items[key]:raise ValueError('repair item is outside the pinned training population')
    reference=item.get('reference')
    if not isinstance(reference,str) or hashlib.sha256(reference.encode()).hexdigest()!=request['reference_sha256']:
        raise ValueError('repair reference changed')
    verdict=client.check_code(reference,item['gold'])
    passed,total,error=validate_verdict(verdict,len(item['gold']['tests']))
    if passed!=total or error:raise ValueError('reference failed its complete eligible test suite')
    proof=dict(schema='spark_code_repair_verification_v1',request_id=request['request_id'],
        reference_sha256=request['reference_sha256'],suite_sha256=hashlib.sha256(
            json.dumps(item['gold'],sort_keys=True).encode()).hexdigest(),passed=passed,total=total)
    return proof


def render_repair(request, proof, renderer):
    if proof.get('request_id')!=request['request_id'] or proof.get('reference_sha256')!=request['reference_sha256']:
        raise ValueError('repair proof does not identify this request')
    if proof.get('passed',0)<1 or proof['passed']!=proof.get('total'):raise ValueError('successful reference verification required')
    from spark_cpt.rl_code import extract_code
    item=request['item'];draft=extract_code(request['failed_response'])
    messages=list(item['messages'])
    if draft:
        messages += [dict(role='assistant',content='```python\n'+draft+'\n```'),
                     dict(role='user',content='The previous attempt did not pass verification.\n'+
                          request['execution_feedback']+'\nReturn a corrected Python program.')]
    messages.append(dict(role='assistant',content='```python\n'+item['reference'].strip()+'\n```'))
    row,reason=renderer.render(messages,'en',fast=True)
    if row is None:return None,reason
    # The failed assistant turn must never become a positive SFT target.
    row['loss_spans']=[row['loss_spans'][-1]]
    row.update(id='repair/'+request['request_id'],family=item.get('family',item['id']),
        source='code_repair',bucket='code_repair',lang='en',loss_kind='code_ce',
        exposure='verified_reference_correction',provenance=proof)
    return row,None


def main():
    import argparse
    from spark_cpt.sft_render import Renderer
    from spark_rl.remote_verifier import install_from_environment
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--requests',nargs='+',required=True);p.add_argument('--train',required=True)
    p.add_argument('--init',required=True);p.add_argument('--output',required=True);p.add_argument('--max-items',type=int,default=512)
    a=p.parse_args();out=Path(a.output);out.mkdir(exist_ok=False,parents=True)
    allowed={r['id']:r for r in (json.loads(l) for l in Path(a.train).read_text().splitlines() if l.strip())}
    renderer=Renderer(Path(a.init)/'chat_template.jinja',Path(a.init)/'tokenizer.json',32768)
    client=install_from_environment();seen=set();counts=dict(admitted=0,rejected=0)
    with (out/'records.jsonl').open('x') as records,(out/'rejections.jsonl').open('x') as failures:
        for path in a.requests:
            for line in Path(path).read_text().splitlines():
                if not line.strip():continue
                request=json.loads(line)
                if request['item']['id'] in seen:continue
                seen.add(request['item']['id'])
                try:
                    proof=verify_request(request,allowed_items=allowed,client=client)
                    row,reason=render_repair(request,proof,renderer)
                    if row is None:raise ValueError('render:'+str(reason))
                except ValueError as exc:
                    failures.write(json.dumps(dict(request_id=request['request_id'],error=str(exc)))+'\n');counts['rejected']+=1;continue
                records.write(json.dumps(row,ensure_ascii=False)+'\n');records.flush();counts['admitted']+=1
                if counts['admitted']>=a.max_items:break
            if counts['admitted']>=a.max_items:break
    (out/'ADMISSION.json').write_text(json.dumps(dict(counts=counts,purpose='verified-reference RFT; not logit OPD'),indent=2))
    print(json.dumps(counts),flush=True)


if __name__=='__main__':main()
