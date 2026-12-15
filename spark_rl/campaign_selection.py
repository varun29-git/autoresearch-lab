"""Provisional campaign selection with separate outcome and diagnostic metrics."""
from spark_rl.evaluation_evidence import compare_reports

def select_campaign_candidate(base, candidate):
    reference = compare_reports(base, candidate, purpose='regression')
    failures = [x for x in reference['failures'] if x in ('domain_coverage_changed', 'evaluation_population_changed') or x.startswith('slice_coverage_changed:')]
    domains = {k for k in base if not k.startswith('_')}
    for domain in domains:
        if domain not in candidate:
            continue
        tolerance = 0.0 if domain == 'code' else 0.03
        if candidate[domain]['accuracy'] < base[domain]['accuracy'] - tolerance - 1e-09:
            failures.append('accuracy_regression:' + domain)
    if candidate['code']['closed'] < base['code']['closed'] - 0.03 - 1e-09:
        failures.append('code_completion_regression')
    if candidate['_closed'] < base['_closed'] - 0.03 - 1e-09:
        failures.append('overall_completion_regression')
    if candidate.get('_cap_hit', 0) > base.get('_cap_hit', 0) + 0.03 + 1e-09:
        failures.append('cap_hit_regression')
    for key, b in base.get('_slices', {}).items():
        c = candidate.get('_slices', {}).get(key)
        protected = '/lang/' in key and (not key.startswith('code/')) or key.startswith('code/mode/')
        minimum = 20 if '/lang/' in key else 50
        if protected and b['n'] >= minimum and c and (c['accuracy'] < b['accuracy'] - 0.05 - 1e-09):
            failures.append('protected_slice_regression:' + key)
    if not candidate.get('_identity', {}).get('passed'):
        failures.append('identity_controls_failed_or_missing')
    return dict(accepted=not failures, failures=sorted(set(failures)), comparison='actual_incumbent', release_admission=False, paired=reference['paired'], broad_loop_flag_delta=reference['looped_delta'], policy='correctness and closure first; broad ngram repetition is diagnostic; preregistered before pilots')
