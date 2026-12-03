"""CPU-only contracts and selection rules for versioned OPD validation.

Validation artifacts live outside Git. Families, not formatting variants, are
the units of splitting and paired regression evidence.
"""
from __future__ import annotations

from collections import defaultdict, deque
import hashlib
import json
import math
from pathlib import Path
import re


SCHEMA = 'opd_validation_v2'
MODES = ('off', 'low', 'high')
LANGS = ('en', 'hi', 'bn', 'ta', 'te', 'kn', 'mr', 'gu')
IMAGE = re.compile(r'<image>|\[image\]|<img\b|!\[[^\]]*\]\([^)]*\)', re.I)
NONUNIQUE = re.compile(r'(?:print|output)\s+any|any\s+(?:valid|correct|one\s+of)|'
    r'multiple\s+(?:valid\s+)?(?:answers|solutions)|several\s+(?:possible\s+)?(?:answers|solutions)|'
    r'(?:any|arbitrary)\s+order|order\s+(?:does\s+not\s+matter|is\s+not\s+important)|'
    r'any\s+of\s+(?:the\s+)?(?:optimal|possible|valid|correct)\s+(?:solutions|answers)', re.I)
FLOAT_TASK = re.compile(r'absolute\s+(?:or\s+relative\s+)?error|relative\s+error|'
    r'precision\s+of|error\s+(?:does\s+not|should\s+not|not)\s+exceed', re.I)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda: source.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def fingerprint(text):
    return hashlib.sha256(' '.join(re.findall(r'\w+', text.lower())).encode()).hexdigest()


def code_issues(text, gold=None):
    issues = []
    body=re.sub(r'^Solve the following coding problem using the programming language python:\s*','',text.strip(),flags=re.I)
    if re.match(r'^(?:examples?|sample(?:\s+input)?)(?:\s*\n|:)',body,re.I):
        issues.append('example_only_problem')
    if IMAGE.search(text):
        issues.append('missing_image_or_formula')
    if gold is not None:
        if NONUNIQUE.search(text):
            issues.append('semantic_checker_required')
        if FLOAT_TASK.search(text) and gold.get('checker') != 'float_1e-6':
            issues.append('float_checker_required')
        if not gold.get('tests'):
            issues.append('empty_suite')
    return issues


def canonical_choices(choices, gold):
    labels,texts=choices['label'],choices['text']
    if gold not in labels or len(labels)!=len(texts) or not 2<=len(labels)<=10 or len(set(labels))!=len(labels):
        raise ValueError('authoritative science label/choices mismatch')
    mapped=list('ABCDEFGHIJ'[:len(labels)])
    return mapped,texts,mapped[labels.index(gold)]


def balanced(rows, count, strata):
    """Deterministic round-robin coverage; never count variants as new parents."""
    groups = defaultdict(list)
    for row in rows:
        groups[strata(row)].append(row)
    primary = defaultdict(deque)
    for key,group in sorted(groups.items()):
        group.sort(key=lambda r: hashlib.sha256(r['id'].encode()).digest(), reverse=True)
        primary[key[0] if isinstance(key,tuple) else key].append(group)
    selected, seen = [], set()
    while primary and len(selected) < count:
        for key in sorted(list(primary)):
            queues = primary[key]
            for _ in range(len(queues)):
                queue = queues.popleft()
                while queue and queue[-1]['family'] in seen:
                    queue.pop()
                if queue:
                    row=queue.pop();selected.append(row);seen.add(row['family'])
                    if queue:queues.append(queue)
                    break
            if not queues:
                del primary[key]
            if len(selected) == count:
                break
    return selected


def load_manifest(path, *, forbidden_families=()):
    path = Path(path)
    manifest = json.loads(path.read_text())
    if manifest.get('schema') != SCHEMA or not manifest.get('admitted'):
        raise ValueError('validation manifest is not admitted')
    for source, expected in manifest.get('checker_sources', {}).items():
        if digest(source) != expected:
            raise ValueError('pinned checker source changed: '+source)
    pools, identities = {}, set()
    forbidden = set(forbidden_families)
    for pool, spec in manifest['pools'].items():
        source = Path(spec['path'])
        if digest(source) != spec['sha256']:
            raise ValueError('validation content changed: '+pool)
        with source.open() as handle:
            rows = [json.loads(line) for line in handle if line.strip()]
        if len(rows) != spec['rows'] or not rows:
            raise ValueError('validation pool count differs: '+pool)
        for row in rows:
            if row['id'] in identities or row.get('split') != 'monitor' or row['family'] in forbidden:
                raise ValueError('duplicate, non-monitor or training-overlapping validation row')
            identities.add(row['id'])
            if row.get('mode') not in MODES or row.get('lang', 'en') not in LANGS:
                raise ValueError('unsupported validation language/mode')
            if spec.get('selection_eligible') and not row.get('validation_qualified'):
                raise ValueError('unqualified validation label admitted for selection')
        pools[pool] = rows
    return manifest, pools


def wilson(correct, n):
    if not n:
        return [0., 1.]
    z = 1.959963984540054
    p = correct/n
    mid = (p+z*z/(2*n))/(1+z*z/n)
    half = z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return [max(0., mid-half), min(1., mid+half)]


def summarize(rows):
    """Language/mode macro metrics, with English/Indic balanced when both exist."""
    cells = defaultdict(list)
    families = defaultdict(list)
    for row in rows:
        cells[row.get('target', row.get('lang', 'en')), row['mode']].append(row)
        families[row['family']].append(row)
    detail = {}
    per_language = defaultdict(list)
    for (lang, mode), items in sorted(cells.items()):
        score = sum(bool(r['correct']) for r in items)/len(items)
        detail[lang+'/'+mode] = dict(n=len(items), correct=sum(bool(r['correct']) for r in items),
                                    accuracy=score)
        per_language[lang].append(score)
    languages = {lang: sum(v)/len(v) for lang, v in per_language.items()}
    english = languages.get('en')
    indic = [v for k, v in languages.items() if k != 'en']
    score = ((english+sum(indic)/len(indic))/2 if english is not None and indic else
             english if english is not None else sum(indic)/len(indic)) if rows else 0.
    correct = sum(bool(r['correct']) for r in rows)
    family_values = [sum(bool(r['correct']) for r in rs)/len(rs) for rs in families.values()]
    family_mean = sum(family_values)/max(len(family_values),1)
    radius = math.sqrt(math.log(40)/(2*max(len(family_values),1)))
    return dict(n=len(rows), families=len(families), correct=correct,
        accuracy=correct/max(len(rows), 1), macro_accuracy=score,
        accuracy_ci95=wilson(correct,len(rows)) if len(families)==len(rows) else None,
        family_mean=family_mean,
        family_mean_ci95=[max(0.,family_mean-radius),min(1.,family_mean+radius)],
        cells=detail, languages=languages,
        capped=sum(bool(r.get('capped')) for r in rows)/max(len(rows), 1),
        closed=sum(bool(r.get('closed')) for r in rows)/max(len(rows), 1),
        looped=sum(bool(r.get('looped')) for r in rows)/max(len(rows), 1),
        mean_tokens=sum(r.get('tokens', 0) for r in rows)/max(len(rows), 1),
        family_outcomes={f: sum(bool(r['correct']) for r in rs)/len(rs) for f, rs in families.items()})


def compare(current, reference):
    """Domain safeguards for best selection; family-paired evidence for rollback."""
    if current['protocol_sha256'] != reference['protocol_sha256']:
        raise ValueError('cannot compare different validation protocols')
    domains = current['selection_domains']
    if domains != reference['selection_domains'] or not domains:
        raise ValueError('selection domains changed')
    diagnostics, blocked, regressions = {}, [], []
    for domain in domains:
        new, old = current[domain], reference[domain]
        a, b = old['family_outcomes'], new['family_outcomes']
        if a.keys() != b.keys() or not a:
            raise ValueError('paired validation families changed')
        losses = sum(b[k] < a[k] for k in a)
        wins = sum(b[k] > a[k] for k in a)
        n = losses+wins
        p = sum(math.comb(n, i) for i in range(losses, n+1))/2**n if n else 1.
        significant = losses-wins >= 3 and p <= .05/len(domains)
        # A math gain cannot purchase an arbitrarily worse code checkpoint.
        tolerance = max(1/len(a), .02)
        below_floor = new['macro_accuracy'] < old['macro_accuracy']-tolerance-1e-12
        if below_floor:
            blocked.append(domain)
        if significant:
            regressions.append(domain)
        diagnostics[domain] = dict(losses=losses, wins=wins, paired_p=p,
            significant=significant, below_best_floor=below_floor)
    native_bad = current['indic_retention']['ce'] > reference['indic_retention']['ce']*1.10
    for lang, old in reference['indic_retention'].get('languages', {}).items():
        new = current['indic_retention']['languages'][lang]
        if min(old['targets'], new['targets']) >= 256:
            native_bad |= new['ce'] > max(old['ce']*1.20, old['ce']+.10)
    return dict(bad=bool(regressions or native_bad), regressions=regressions,
        native_bad=bool(native_bad), blocked_domains=blocked, domains=diagnostics,
        can_select_best=not blocked and not native_bad and not regressions
            and current['_composite'] > reference['_composite']+1e-12)


def monitor_due(state, *, seconds, targets, minutes=60., minimum_targets=5_000_000):
    if state.get('baseline') is None and 'last_monitor_seconds' not in state:
        return True
    elapsed = seconds-state.get('last_monitor_seconds', seconds)
    progress = targets-state.get('last_monitor_targets', targets)
    if state.get('monitor_invalid_count',0):
        return elapsed>=min(minutes,15.)*60
    return elapsed >= minutes*60 and (progress >= minimum_targets or elapsed >= minutes*120)
