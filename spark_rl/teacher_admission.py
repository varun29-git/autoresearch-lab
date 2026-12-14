"""CPU certification of a teacher against an independent final evaluation."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from spark_rl.data_admission import prompt_fingerprint
from spark_rl.evaluation_evidence import compare_reports
from spark_rl.state_contract import file_sha256


def rows(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def certify(*, checkpoint, baseline_report, candidate_report, final_tasks, train, development, domain):
    final=rows(final_tasks);training=rows(train);dev=rows(development)
    if not final or not training or not dev:raise ValueError('nonempty final/train/development sets required')
    for fingerprint in (prompt_fingerprint,lambda r:str(r.get('family') or r['id'])):
        if {fingerprint(r) for r in final}&{fingerprint(r) for r in training+dev}:
            raise ValueError('final evaluation overlaps training/development')
    def report(path):
        value=json.loads(Path(path).read_text());return value.get('report',value)
    base,cand=report(baseline_report),report(candidate_report)
    sha=file_sha256(checkpoint)
    if not isinstance(cand.get('_checkpoint'),dict) or cand['_checkpoint'].get('sha256')!=sha:
        raise ValueError('candidate evaluation does not identify the supplied checkpoint bytes')
    if not isinstance(base.get('_checkpoint'),dict) or not base['_checkpoint'].get('sha256'):
        raise ValueError('baseline evaluation requires a pinned parent checkpoint hash')
    expected={domain+':'+r['id'] for r in final}
    for r in (base,cand):
        records=[x for p in Path(r.get('_records','')).glob('rank-*.jsonl') for x in rows(p)]
        observed={x['id'] for x in records}
        if observed!=expected:raise ValueError('final task population does not match evaluation records')
        fingerprints={domain+':'+x['id']:prompt_fingerprint(x) for x in final}
        if any(x.get('prompt_sha256')!=fingerprints[x['id']] for x in records):
            raise ValueError('final task prompts do not match evaluation records')
        contracts={domain+':'+x['id']:(x.get('mode','low'),x.get('target') or x.get('lang','en'),x.get('cap')) for x in final}
        if any((x['mode'],x['lang'],x['cap'])!=contracts[x['id']] for x in records):
            raise ValueError('final task mode/language/budget does not match evaluation records')
    gate=compare_reports(base,cand)
    if not gate['passed']:raise ValueError('teacher promotion failed: '+','.join(gate['failures']))
    result={'schema':'spark_teacher_admission_v2','domain':domain,'passed':True,
        'checkpoint_sha256':sha,'parent_model_sha256':base['_checkpoint']['sha256'],
        'baseline_report_sha256':file_sha256(baseline_report),
        'candidate_report_sha256':file_sha256(candidate_report),'final_tasks_sha256':file_sha256(final_tasks),
        'train_sha256':file_sha256(train),'development_sha256':file_sha256(development),'gate':gate}
    target=Path(str(checkpoint)+'.admission.json')
    with target.open('x') as stream:json.dump(result,stream,indent=2)
    return result


def certify_parent_anchor(checkpoint, parent_model, domain):
    """Explicit retention role; this receipt makes no superiority claim."""
    sha=file_sha256(checkpoint)
    if sha!=file_sha256(parent_model):raise ValueError('retention anchor must be the selected parent bytes')
    result=dict(schema='spark_parent_retention_anchor_v1',passed=True,domain=domain,
        role='retention_only',checkpoint_sha256=sha,parent_model_sha256=sha)
    target=Path(str(checkpoint)+f'.{domain}.anchor.json')
    with target.open('x') as stream:json.dump(result,stream,indent=2)
    return result


def require_teacher_admission(checkpoint,domain,*,allow_parent_anchor=False):
    path=Path(str(checkpoint)+'.admission.json')
    if not path.is_file() and allow_parent_anchor:
        anchor=Path(str(checkpoint)+f'.{domain}.anchor.json')
        if anchor.is_file():
            r=json.loads(anchor.read_text());sha=file_sha256(checkpoint)
            if (r.get('schema')!='spark_parent_retention_anchor_v1' or r.get('passed') is not True
                or r.get('role')!='retention_only' or r.get('domain')!=domain
                or r.get('checkpoint_sha256')!=sha or r.get('parent_model_sha256')!=sha):
                raise ValueError('parent retention anchor identity mismatch')
            return r
    if not path.is_file():raise ValueError(f'independent teacher qualification missing for {domain}')
    r=json.loads(path.read_text())
    if r.get('schema')!='spark_teacher_admission_v2' or r.get('passed') is not True or r.get('domain')!=domain:
        raise ValueError('teacher admission identity mismatch')
    if file_sha256(checkpoint)!=r.get('checkpoint_sha256'):raise ValueError('qualified teacher checkpoint changed')
    return r


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','baseline-report','candidate-report','final-tasks','train','development','domain'):
        p.add_argument('--'+name,required=True)
    print(json.dumps(certify(**vars(p.parse_args()))))


if __name__=='__main__':main()
