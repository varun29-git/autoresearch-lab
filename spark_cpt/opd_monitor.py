"""Prepared-OPD monitoring: qualified outcomes, native CE and isolated code.

Synthetic science labels are useful diagnostics, never verified truth for
checkpoint selection. Monitor rows are parent-distinct and mode-stratified.
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path

import torch

from agent_rl.packing import pack
from agent_rl.response_limits import completion_cap
from spark_cpt.opd_runtime import training_batches
from spark_cpt.rl_loss import token_logprobs
from spark_cpt.choice_scoring import choice_answer

# Legacy defaults; the versioned monitor binds its explicit caps in a manifest.
INSTRUCTION_CAPS = {'off': 2048, 'low': 4096, 'high': 8192}
# A degenerate loop repeats at the end. Long reasoning cut by its cap re-uses
# 20-word phrases across a whole trace without being stuck.
LOOP_TAIL_CHARS = 4000


def loop_tail(text):
    return text[-LOOP_TAIL_CHARS:]


def select_rows(path, per_pool):
    pools = defaultdict(lambda: defaultdict(list))
    native = defaultdict(list)
    agents = defaultdict(list)
    for line in Path(path).open():
        row = json.loads(line)
        if row.get('split') != 'monitor':
            raise ValueError('monitor must contain only monitor parents')
        if row['objective'] == 'replay':
            native[row['lang'], row['mode']].append(row)
        elif row['objective'] == 'agent_episode':
            agents[row['mode']].append(row)
        elif row.get('check') and 'gold' in row and row.get('prompt_ids'):
            pools[row['budget_bucket']][row['mode']].append(row)
    def order(rows):
        return sorted(rows, key=lambda r: hashlib.sha256(r['id'].encode()).digest())
    selected = {}
    for pool, modes in pools.items():
        seen, result = set(), []
        # Cycling modes avoids counting three variants of one question as
        # three independent pieces of evidence.
        queues = {m: iter(order([r for r in modes[m] if pool == 'science' or
                    r.get('rlvr_gold_qualified') is True or
                    (pool == 'code' and r.get('reference_passed_all_cases') is True)]))
                  for m in ('off', 'low', 'high')}
        while len(result) < per_pool and queues:
            for mode in list(queues):
                for row in queues[mode]:
                    if row['family'] not in seen:
                        seen.add(row['family']); result.append(row); break
                else:
                    del queues[mode]
                if len(result) >= per_pool:
                    break
        selected[pool] = result
    if set(native) != {(l, m) for l in ('hi','bn','ta','te','kn','mr','gu') for m in ('off','low','high')}:
        raise ValueError('monitor lacks Indic language/mode coverage')
    selected['native_replay'] = [order(native[key])[0] for key in sorted(native)]
    selected['agent_episodes'] = [r for mode in ('off','low','high') for r in order(agents[mode])[:2]]
    return selected


def instruction_rows(paths, template, caps=INSTRUCTION_CAPS):
    """Re-render existing decontaminated IF holdouts with this tokenizer and per-mode caps."""
    groups = defaultdict(list)
    for path in paths:
        for line in Path(path).open():
            row = json.loads(line)
            if row['check'] not in ('ifeval', 'ifeval_g'):
                raise ValueError('unqualified instruction checker')
            row = dict(row, family='if/'+row['id'], rlvr_gold_qualified=True, cap=caps[row['mode']],
                       prompt_ids=template.prompt([dict(role='user', content=row['user'])], [], mode=row['mode']))
            groups[row['lang'], row['mode']].append(row)
    selected, seen = [], set()
    for key in sorted(groups):
        for row in sorted(groups[key], key=lambda r: hashlib.sha256(r['id'].encode()).digest()):
            if row['id'] not in seen:
                selected.append(row); seen.add(row['id']); break
    return selected


@torch.no_grad()
def evaluate(run, selected, *, agent_client=None, heartbeat=lambda row: None, temperature=0.6):
    """Fixed-seed sampled monitor. Compare only identical decoding protocols."""
    from spark_cpt import rl_rewards as rewards
    from spark_cpt.rl_train import correctness_many
    from spark_cpt.rollout import rollout_attention

    run.model.eval()
    run.sampler.load_from(run.model)
    report, outcomes = {}, {}
    try:
        with run.sampler.evaluation_full_vocabulary():
            domains = ['math', 'code', 'science'] + (['instructions'] if selected.get('instructions') else [])
            for pool in domains:
                mine = [r for i, r in enumerate(selected.get(pool, [])) if i % run.dist.world == run.dist.rank]
                local = []
                # Separate modes/caps: a high-effort row cannot keep every
                # short-answer row alive until its own token cap.
                for mode in ('off','low','high'):
                    rows = [r for r in mine if r['mode'] == mode]
                    if not rows:
                        continue
                    prompts = [r['prompt_ids'] for r in rows]
                    caps = [completion_cap(mode,len(p),run.a.pack_length,
                                getattr(run.a,'response_caps',None),r['cap'])
                            for r,p in zip(rows,prompts)]
                    with rollout_attention():
                        generated = run.sampler.generate(prompts, caps,
                            group=1, temperature=temperature, seed=0, prefill_tokens=run.a.prefill_tokens)
                    texts = [run.tok.decode(r['ids'][:-1] if r['finished'] else r['ids'], skip_special_tokens=False) for r in generated]
                    if pool == 'science':
                        scores = [(float(choice_answer(t, r.get('allowed_choices', tuple('ABCDEFGHIJ'))) == r['gold']), 0.)
                                  for r,t in zip(rows,texts)]
                    else:
                        scores = correctness_many(rows, texts)
                    for row, result, text, (score, _), cap in zip(rows, generated, texts, scores,caps):
                        closed_thought = mode == 'off' or '</think>' in text
                        qualified = row.get('rlvr_gold_qualified') is True or (pool == 'code' and row.get('reference_passed_all_cases') is True)
                        ok = bool(score >= .999 and result['finished'] and closed_thought)
                        if pool == 'instructions':
                            ok = ok and bool(rewards.language_gate(text, row.get('target') or row['lang']))
                        local.append(dict(id=row['id'], family=row['family'], mode=mode,
                            correct=ok, qualified=qualified, closed=bool(result['finished'] and closed_thought),
                            looped=bool(rewards.looped(loop_tail(text))), tokens=len(result['ids']),
                            capped=len(result['ids']) >= cap))
                    heartbeat(dict(event='monitor_progress', pool=pool, mode=mode, local_rows=len(rows)))
                merged = [r for rank in run.dist.gather_objects(local) for r in rank]
                n = max(len(merged), 1)
                report[pool] = dict(n=len(merged), accuracy=sum(r['correct'] for r in merged)/n,
                    closed=sum(r['closed'] for r in merged)/n, looped=sum(r['looped'] for r in merged)/n,
                    capped=sum(r['capped'] for r in merged)/n,
                    mean_tokens=sum(r['tokens'] for r in merged)/n,
                    qualified_n=sum(r['qualified'] for r in merged),
                    selection_eligible=pool != 'science')
                outcomes.update({r['id']: r['correct'] for r in merged if r['qualified'] and pool != 'science'})
            # These are exact native visible-answer masks, over all 65K logits.
            native = selected['native_replay']
            local_ce = []
            for i, row in enumerate(native):
                if i % run.dist.world != run.dist.rank:
                    continue
                total, count = 0., 0
                for batch in training_batches(pack([row], run.a.pack_length), 1, 128):
                    hidden = run._forward_hidden(batch)
                    mask = run._tensor(batch, 'mask')
                    values = token_logprobs(hidden, run.model.tok_embeddings.weight,
                        run._tensor(batch, 'targets').clamp_min(0), mask, chunk=512)
                    total -= float(values.sum()); count += int(mask.sum())
                    del hidden, values
                local_ce.append(dict(lang=row['lang'], mode=row['mode'], nll=total, targets=count))
            cells = [r for rank in run.dist.gather_objects(local_ce) for r in rank]
            report['indic_retention'] = dict(n=len(cells), targets=sum(r['targets'] for r in cells),
                ce=sum(r['nll'] for r in cells)/max(sum(r['targets'] for r in cells), 1), cells=cells)
            if agent_client is not None:
                from agent_rl.remote_episodes import episodes
                tasks = [dict(r['episode_task'], mode=r['mode']) for i,r in enumerate(selected['agent_episodes'])
                         if i % run.dist.world == run.dist.rank]
                local = episodes(tasks, run.sampler, run.template, agent_client,
                    policy_version=f'monitor-{run.state["step"]}', temperature=0., context=run.a.pack_length,
                    response_caps=getattr(run.a,'response_caps',None),
                    deadline=getattr(run,'stop_at',None) or getattr(run.a,'deadline',None),
                    heartbeat=lambda turn,tokens:heartbeat(dict(event='monitor_agent_progress',
                        turn=turn,generated_tokens=tokens)))
                results = [r for rank in run.dist.gather_objects(local) for r in rank]
                # The environment owns success. Generated claims never override it.
                report['agentic_customer_service'] = dict(n=len(results),
                    success=sum(bool(r.get('success')) for r in results)/max(len(results),1),
                    results=[{k:v for k,v in r.items() if k != 'decisions'} for r in results])
                outcomes.update({'agent/'+r['id']+'/'+r['mode']: bool(r.get('success')) for r in results})
            else:
                report['agentic_customer_service'] = dict(n=0, status='monitor credential unavailable; no quality claim')
        report['_outcomes'] = outcomes
        report['_composite'] = sum(outcomes.values())/max(len(outcomes), 1)
        report['_closed'] = sum(report[p]['closed']*report[p]['n'] for p in domains)/max(sum(report[p]['n'] for p in domains),1)
        report['_looped'] = sum(report[p]['looped']*report[p]['n'] for p in domains)/max(sum(report[p]['n'] for p in domains),1)
        return report
    finally:
        run.model.train()


def regression(current, reference):
    """One-sided exact paired sign test avoids two-example noisy rollbacks."""
    old, new = reference['_outcomes'], current['_outcomes']
    if set(old) != set(new) or not old:
        raise ValueError('monitor identities changed or no qualified outcomes')
    losses = sum(old[k] and not new[k] for k in old)
    wins = sum(new[k] and not old[k] for k in old)
    n = losses+wins
    p = sum(math.comb(n,i) for i in range(losses, n+1))/2**n if n else 1.
    def language_totals(report):
        values=defaultdict(lambda:[0.,0])
        for row in report['indic_retention'].get('cells',[]):
            values[row['lang']][0]+=row['nll'];values[row['lang']][1]+=row['targets']
        return values
    previous,now=language_totals(reference),language_totals(current)
    native_bad = current['indic_retention']['ce'] > reference['indic_retention']['ce']*1.10
    for lang,(nll,count) in now.items():
        old_nll,old_count=previous[lang]
        if min(count,old_count)>=256:
            before,after=old_nll/old_count,nll/count
            native_bad |= after>max(before*1.20,before+.10)
    return dict(bad=(losses-wins >= max(3, math.ceil(.05*len(old))) and p <= .05)
                    or native_bad or current.get('_looped',0) > reference.get('_looped',0)+.15,
                losses=losses, wins=wins, paired_p=p)
