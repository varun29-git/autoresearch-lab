"""Immutable per-example evidence and separate safety/promotion decisions."""
from __future__ import annotations
from collections import defaultdict
from pathlib import Path
from spark_rl.data_admission import prompt_fingerprint
import json
import math
import uuid


class EvaluationRecorder:
    def __init__(self, path=None, checkpoint=None):
        self.path, self.checkpoint, self.rows = path, checkpoint, []

    def add(self, domain, item, *, accuracy, closed, looped, tokens, cap_hit, response):
        self.rows.append(dict(id=domain+':'+item['id'], domain=domain, family=item.get('family',item['id']),
            mode=item.get('mode','low'), lang=item.get('target') or item.get('lang','en'),
            env_kind=item.get('env_kind'), cap=item.get('cap'), accuracy=float(accuracy),
            closed=bool(closed), looped=bool(looped), tokens=tokens, cap_hit=bool(cap_hit),
            prompt_sha256=prompt_fingerprint(item),response=response, checkpoint=self.checkpoint))

    def finish(self, report, dist):
        report['_checkpoint']=self.checkpoint
        error=None
        if self.path:
            # A replay after a crash must create a new immutable evidence set.
            attempt=dist.gather_objects(uuid.uuid4().hex if dist.rank==0 else None)[0]
            directory=Path(self.path)/attempt
            try:
                directory.mkdir(parents=True,exist_ok=True)
                with (directory/f'rank-{dist.rank}.jsonl').open('x',encoding='utf-8') as out:
                    for row in self.rows:out.write(json.dumps(row,ensure_ascii=False)+'\n')
            except Exception as exc:error=f'{type(exc).__name__}: {exc}'
        errors=dist.gather_objects(error)
        if any(errors):raise RuntimeError('evaluation evidence write failed: '+next(e for e in errors if e))
        compact=[{k:v for k,v in r.items() if k not in ('response','checkpoint')} for r in self.rows]
        rows=[r for shard in dist.gather_objects(compact) for r in shard]
        if len({r['id'] for r in rows})!=len(rows):raise ValueError('duplicate evaluation IDs')
        slices=defaultdict(list)
        for row in rows:
            for key in ('mode','lang','env_kind'):
                if row[key] is not None:slices[f"{row['domain']}/{key}/{row[key]}"].append(row)
        report['_slices']={k:dict(n=len(rs),**{field:round(sum(r[field] for r in rs)/len(rs),4)
            for field in ('accuracy','closed','looped','cap_hit')}) for k,rs in sorted(slices.items())}
        report['_cap_hit']=round(sum(r['cap_hit'] for r in rows)/max(len(rows),1),4)
        if self.path:
            dist.barrier();report['_records']=str(directory.resolve())
        return report


def paired_evidence(base,cand):
    if not base.get('_records') or not cand.get('_records'):return None
    def read(report):
        rows=[json.loads(l) for p in sorted(Path(report['_records']).glob('rank-*.jsonl'))
              for l in p.read_text().splitlines() if l.strip()]
        if len({r['id'] for r in rows})!=len(rows):raise ValueError('duplicate paired IDs')
        return {r['id']:r for r in rows}
    b,c=read(base),read(cand)
    if not b or set(b)!=set(c):raise ValueError('paired evaluation task IDs changed')
    if any((b[k]['mode'],b[k]['lang'],b[k]['cap'],b[k].get('prompt_sha256'))!=
           (c[k]['mode'],c[k]['lang'],c[k]['cap'],c[k].get('prompt_sha256')) for k in b):
        raise ValueError('paired mode/language/cap contract changed')
    deltas=defaultdict(list)
    for k in b:
        family=(b[k]['domain'],b[k]['family'])
        if family!=(c[k]['domain'],c[k]['family']):raise ValueError('paired task family changed')
        deltas[family].append(c[k]['accuracy']-b[k]['accuracy'])
    # Languages/modes of a shared problem are correlated, not independent trials.
    wins=sum(sum(ds)>0 for ds in deltas.values())
    losses=sum(sum(ds)<0 for ds in deltas.values());n=wins+losses
    p=sum(math.exp(math.lgamma(n+1)-math.lgamma(j+1)-math.lgamma(n-j+1)-n*math.log(2))
          for j in range(losses+1)) if n else 1.
    return dict(n=len(b),families=len(deltas),wins=wins,losses=losses,one_sided_p=min(1.,p))


def compare_reports(base,cand,*,max_domain_drop=.03,purpose='promotion',min_examples=100,
                    min_closed=.95,max_looped=.02):
    if purpose not in ('regression','promotion'):raise ValueError('unknown gate purpose')
    failures=[];regressions=[]
    domains={k for k in base if not k.startswith('_')}
    if not domains:failures.append('empty_evaluation')
    for report in (base,cand):
        values=[report.get(k,float('nan')) for k in ('_composite','_closed','_looped')]
        values += [v.get(k,float('nan')) for d,v in report.items() if not d.startswith('_')
                   for k in ('accuracy','closed','looped')]
        if any(not isinstance(v,(int,float)) or not math.isfinite(v) or not 0<=v<=1 for v in values):
            raise ValueError('invalid/nonfinite evaluation metrics')
    if domains!={k for k in cand if not k.startswith('_')}:failures.append('domain_coverage_changed')
    for d in domains:
        if d not in cand:continue
        if cand[d]['accuracy']<base[d]['accuracy']-max_domain_drop:
            regressions.append(dict(domain=d,base=base[d]['accuracy'],cand=cand[d]['accuracy']))
        if cand[d].get('n')!=base[d].get('n'):failures.append('evaluation_population_changed')
    if regressions:failures.append('domain_regression')
    if cand['_closed']<base['_closed']-.02:failures.append('completion_regression')
    if cand['_looped']>base['_looped']+.02:failures.append('loop_regression')
    for key,b in base.get('_slices',{}).items():
        c=cand.get('_slices',{}).get(key)
        if c is None or c['n']!=b['n']:failures.append('slice_coverage_changed:'+key)
        elif b['n']>=20 and (c['accuracy']<b['accuracy']-max_domain_drop or c['closed']<b['closed']-.02):
            failures.append('slice_regression:'+key)
    paired=paired_evidence(base,cand)
    if purpose=='promotion':
        for d in domains:
            if d in cand and (cand[d]['closed']<min_closed or cand[d]['looped']>max_looped):
                failures.append('domain_completion_or_looping_floor:'+d)
        if any(cand.get(d,{}).get('n',0)<min_examples for d in domains):failures.append('insufficient_evaluation_examples')
        if cand['_composite']<=base['_composite']:failures.append('no_accuracy_improvement')
        if cand['_closed']<min_closed:failures.append('completion_below_promotion_floor')
        if cand['_looped']>max_looped:failures.append('looping_above_promotion_ceiling')
        if paired is None or paired['families']<min_examples or paired['one_sided_p']>.05 or paired['wins']<=paired['losses']:
            failures.append('paired_improvement_not_established')
    return dict(passed=not failures,purpose=purpose,failures=sorted(set(failures)),regressions=regressions,
        composite_delta=round(cand['_composite']-base['_composite'],4),
        closed_delta=round(cand['_closed']-base['_closed'],4),looped_delta=round(cand['_looped']-base['_looped'],4),paired=paired)
