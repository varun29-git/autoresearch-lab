"""Explicit overnight phase: reachable curriculum, bounded refill and verified replay.

This entry point records a new objective/data contract. It does not bypass the
normal launch artifact verification or silently resume an incompatible phase.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

from specialist_rl.learning_metrics import group_record, summarize_groups
from specialist_rl.overnight_rewards import grounded_score, centered_advantages, arithmetic_contradictions


def allocate(weights, n, rng):
    total = sum(weights.values())
    quotas = {k: v * n / total for k, v in weights.items()}
    counts = {k: int(v) for k, v in quotas.items()}
    order = sorted(quotas, key=lambda k: (quotas[k] - counts[k], rng.random()), reverse=True)
    for key in order[:n - sum(counts.values())]:
        counts[key] += 1
    return counts


def group_quality(rewards, facts):
    outcomes = [f['score'] * f['lang_ok'] if f['finished'] else 0.0 for f in facts]
    if max(outcomes, default=0) > min(outcomes, default=0) + 1e-6:
        return 2
    if any(f['correct'] for f in facts) and max(rewards) > min(rewards):
        return 1
    return .25 if max(rewards, default=0) > min(rewards, default=0) else 0


def install(config, policy_hash):
    import numpy as np
    import torch
    from spark_cpt import rl_train as base
    from spark_cpt.rl_loss import grpo_token_loss, token_logprobs
    from spark_cpt.rl_select import prompt_ids
    from specialist_rl import training
    from specialist_rl.readiness import write_json_atomic

    training.install()
    if config.get('sampler_profile') in ('torch_no_graph', 'torch_graph'):
        original_sampler=base.Sampler
        def reference_sampler(*args, **kwargs):
            kwargs.update(fast=True, graphs=config['sampler_profile']=='torch_graph', kernels=False)
            return original_sampler(*args, **kwargs)
        base.Sampler=reference_sampler
    previous_correctness = base.correctness
    previous_save = base.save

    def correctness(item, text):
        if item.get('source') == 'grounded_if_v1':
            return grounded_score(item, text), 0.0
        return previous_correctness(item, text)

    base.correctness = correctness

    def save(path, payload):
        path = Path(path)
        if path.name == 'model-final.pt' and path.with_name('model-best.pt').exists():
            # Preserve any existing final artifact from the previous phase.
            # Publish this phase through a separate selected-weights alias.
            path=path.with_name('model-overnight-final.pt')
            if path.exists() and not path.is_symlink():
                raise ValueError('refusing to replace a regular overnight final artifact')
            temporary = path.with_name('.model-overnight-final.link')
            temporary.unlink(missing_ok=True)
            temporary.symlink_to('model-best.pt')
            os.replace(temporary, path)
            write_json_atomic(path.with_suffix('.json'), {'selected': 'model-best.pt',
                              'stopping_state': payload.get('state'), 'policy_sha256': policy_hash})
            return
        return previous_save(path, payload)

    base.save = save
    parent = base.Run

    class OvernightRun(parent):
        def _log(self, row):
            row = dict(row, step=self.state['step'])
            if self.dist.rank == 0:
                with (self.out / 'events.jsonl').open('a') as handle:
                    handle.write(json.dumps(row) + '\n')
                print(json.dumps(row), flush=True)

        def prepare_phase(self, source):
            OvernightRun.active = self
            if self.dist.world != 1:
                raise ValueError('overnight specialist policy is qualified for one GPU per teacher')
            if self.state.get('overnight_policy') == policy_hash:
                return
            if not config.get('explicit_phase_fork'):
                raise ValueError('new overnight policy requires explicit_phase_fork')
            prior = dict(self.state)
            selected = self.out / 'model-best.pt' if config['initial_selection'] == 'best' else Path(self.a.weights)
            loaded = torch.load(selected, map_location='cpu', mmap=True, weights_only=False)
            self.model.load_state_dict(loaded['model'], strict=True)
            del loaded
            self.opt.state.clear()
            self.state = {'step': prior['step'], 'retired': [], 'best': None, 'baseline': None,
                          'lr_scale': 1.0, 'strikes': 0, 'restores': 0, 'cursor': {}, 'seconds': 0.0,
                          'overnight_policy': policy_hash, 'phase_start_step': prior['step'],
                          'phase_started_at': time.time(), 'curriculum': {}, 'counts': {}}
            seed_trace = config.get('seed_trace')
            if seed_trace and Path(seed_trace).exists():
                for line in Path(seed_trace).open():
                    row = json.loads(line)
                    if row['id'] not in self.by_id:
                        continue
                    stats = self.state['curriculum'].setdefault(row['id'], {'samples': 0, 'successes': 0, 'draws': 0, 'last': -100})
                    stats['samples'] += row['samples']; stats['successes'] += row['successes']
            self._log({'event': 'phase_fork', 'phase': config['phase_id'], 'policy_sha256': policy_hash,
                       'source_checkpoint': str(source), 'selected_weights': str(selected),
                       'prior_best': prior.get('best'), 'deadline': self.a.deadline})

        def load(self, train_paths, heldout_paths):
            super().load(train_paths, heldout_paths)
            for path in config.get('extra_training_artifacts',[]):
                from specialist_rl.validate import audit_rows
                extra=[json.loads(line) for line in Path(path).open()]
                if not audit_rows(extra)['structural_ready']:
                    raise ValueError('extra curriculum artifact failed structural validation')
                held_ids={json.loads(s)['id'].removesuffix('/off') for s in Path(heldout_paths).open()}
                for row in extra:
                    if row['split']!='train' or row['pool']!='math' or row['id'].removesuffix('/off') in held_ids:
                        raise ValueError('unsafe extra curriculum row')
                    self.pools[f"{row['pool']}/{row['mode']}"].append(row)
            self.by_id = {r['id']: r for rows in self.pools.values() for r in rows}
            self.cells = defaultdict(list)
            for row in self.by_id.values():
                self.cells[row['pool'], row.get('mode', 'off'), row['lang']].append(row)
            # Reserve a disjoint part of heldout for the once-only final evaluation.
            from specialist_rl.training import evaluation_subset, exclusion_ids, row_selected
            excluded=exclusion_ids(self.a.exclude)
            keep_lang=base.language_filter(self.a.langs)
            legacy_families=set()
            def family_of(row):
                return row.get('parent_id') or row['id'].removesuffix('/off').removesuffix('/low').removesuffix('/high')
            if config.get('legacy_monitor_artifact'):
                legacy=defaultdict(list)
                for line in Path(config['legacy_monitor_artifact']).open():
                    row=json.loads(line)
                    if row_selected(row,self.a.mix,keep_lang,excluded):legacy[row['pool']].append(row)
                for rows in legacy.values():
                    rows.sort(key=lambda r:hashlib.sha256(r['id'].encode()).digest())
                    legacy_families.update(family_of(row) for row in evaluation_subset(rows,self.a.modes,48))
            eligible = defaultdict(list)
            for line in Path(heldout_paths).open():
                row = json.loads(line)
                if row_selected(row,self.a.mix,keep_lang,excluded) and row.get('mode', 'off') in self.a.modes:
                    eligible[row['pool']].append(row)
            self.final_heldout = {}
            for pool, rows in eligible.items():
                # Related modes and grounded/QA siblings stay in the same fold.
                def final(row):
                    family=family_of(row)
                    return family not in legacy_families and int(hashlib.sha256(family.encode()).hexdigest()[:8], 16) % 4 == 0
                monitor = sorted((r for r in rows if not final(r)), key=lambda r: hashlib.sha256(r['id'].encode()).digest())
                self.heldout[pool] = evaluation_subset(monitor, self.a.modes, self.a.eval_per_pool)
                self.final_heldout[pool] = [r for r in rows if final(r)]
                if not self.heldout[pool] or not self.final_heldout[pool]:
                    raise ValueError(f'empty monitor/final partition in {pool}')
            self.replay = defaultdict(list)
            for path in config['replay_files']:
                for line in Path(path).open():
                    row = json.loads(line)
                    if row['pool'] in self.a.mix and row['id'] in self.by_id:
                        self.replay[row['pool']].append(row)
            if any(not self.replay[p] for p in config['required_replay_pools']):
                raise ValueError('required verified replay pool is empty')

        def lr(self, step):
            offset = step - self.state.get('phase_start_step', step)
            return min(1.0, (offset + 1) / max(1, self.a.warmup_steps)) * self.state['lr_scale']

        def choose(self, pool, index, excluded):
            hours = (time.time() - self.state['phase_started_at']) / 3600
            modes = self.a.modes
            if config['role'] == 'stem':
                modes = ({'off': .4, 'low': .5, 'high': .1} if hours < 2 else
                         {'off': .3, 'low': .45, 'high': .25} if hours < 6 else self.a.modes)
            rng = random.Random(f'{self.a.seed}/{self.state["step"]}/{index}/{pool}')
            available = {mode: weight for mode, weight in modes.items()
                         if any(p == pool and m == mode for p, m, _ in self.cells)}
            mode = rng.choices(list(available), weights=list(available.values()))[0]
            langs = sorted(lang for p, m, lang in self.cells if p == pool and m == mode)
            lang = langs[(self.state['step'] + index) % len(langs)]
            rows = [r for r in self.cells[pool, mode, lang] if r['id'] not in excluded]
            if not rows:
                rows = self.cells[pool, mode, lang]
            arithmetic=[r for r in rows if r.get('source')=='verified_arithmetic_v1']
            original=[r for r in rows if r.get('source')!='verified_arithmetic_v1']
            if arithmetic and rng.random()<(.4 if hours<2 else .2 if hours<6 else .1):
                return rng.choice(arithmetic)
            rows=original or rows
            stats = self.state['curriculum']
            partial = [r for r in rows if 0 < stats.get(r['id'], {}).get('successes', 0) < stats[r['id']]['samples']
                       and stats[r['id']].get('draws', 0) < 12]
            easy = [r for r in rows if 0 < r.get('teacher_tokens', 0) <= (1400 if hours < 2 else 2200)]
            fresh = [r for r in (easy or rows) if r['id'] not in stats or
                     (stats[r['id']].get('successes', 0) == 0 and self.state['step'] - stats[r['id']].get('last', -100) >= 30)]
            pick = rng.random()
            choices = partial if pick < .35 and partial else fresh if pick < (.85 if hours < 2 else .65) and fresh else rows
            item = rng.choice(choices)
            if hours < 2 and mode == 'high' and item['cap'] > 4096:
                item = dict(item, cap=4096)
            return item

        def _record(self, item, rewards, facts, selected=False):
            record = group_record(item, rewards, facts, self.a.group)
            record['selected'] = selected
            stats = self.state['curriculum'].setdefault(item['id'], {'samples': 0, 'successes': 0, 'draws': 0, 'last': -100})
            stats['samples'] += record['samples']; stats['successes'] += record['successes']
            stats['draws'] += 1; stats['last'] = self.state['step']
            return record

        def step(self):
            step = self.state['step']; begin = time.time()
            rng = random.Random(f'{self.a.seed}/{step}/quotas')
            counts = allocate(self.a.mix, self.a.prompts_per_rank, rng)
            items, used = [], set()
            for pool, count in sorted(counts.items()):
                for _ in range(count):
                    item = self.choose(pool, len(items), used); items.append(item); used.add(item['id'])
            records, groups, generated, sampled, surprisal, logp_n = [], [], 0, 0, 0.0, 0
            timing = defaultdict(float)

            def generate(batch, seed):
                nonlocal generated, sampled, surprisal, logp_n
                t = time.time(); results, texts = self.rollouts(batch, seed)
                timing['rollout'] += time.time() - t
                t = time.time(); variants = self.close_variants(batch, results, seed) if self.a.forced_close else {}
                timing['close'] += time.time() - t
                t = time.time(); output = []; g = self.a.group
                for k, item in enumerate(batch):
                    res = results[k*g:(k+1)*g]; txt = texts[k*g:(k+1)*g]
                    for j in range(k*g, (k+1)*g):
                        if j in variants:
                            res = res + [variants[j][0]]; txt = txt + [variants[j][1]]
                    scores = base.correctness_many([item]*len(txt), txt)
                    rewards, facts = training.score_group(item, txt, res, scores)
                    if item['pool']=='math':
                        for j,text in enumerate(txt):
                            if arithmetic_contradictions(text):
                                rewards[j]-=.2
                    generated += sum(len(r['ids']) for r in results[k*g:(k+1)*g])
                    for r in res[:g]:
                        surprisal -= sum(r['logp']); logp_n += len(r['logp'])
                    sampled += 1
                    records.append(self._record(item, rewards, facts))
                    output.append((item,res,txt,rewards,facts))
                generated += sum(len(v[0]['ids'])-v[0]['forced']-1 for v in variants.values())
                timing['score'] += time.time()-t
                return output

            groups = generate(items, step)
            # At most one replacement per initial prompt, and <= the original
            # aggregate cap budget again. No unbounded success-seeking loop.
            candidates, slots, budget = [], [], sum(r['cap'] for r in items)
            for index, (item, _, _, rewards, facts) in enumerate(groups):
                if group_quality(rewards, facts) >= 1 or all(f['correct'] for f in facts[:self.a.group]):
                    continue
                replacement = self.choose(item['pool'], len(items)+index, used)
                if replacement['cap'] <= budget:
                    budget -= replacement['cap']; candidates.append(replacement); slots.append(index); used.add(replacement['id'])
            for index, candidate in zip(slots, generate(candidates, step+1000000) if candidates else []):
                current = groups[index]
                if group_quality(candidate[3],candidate[4]) > group_quality(current[3],current[4]):
                    groups[index] = candidate
            sequences, metrics = [], defaultdict(lambda: defaultdict(float))
            selected_ids={group[0]['id'] for group in groups}
            for record in records:record['selected']=record['id'] in selected_ids
            for item, results, texts, rewards, facts in groups:
                natural = facts[:self.a.group]; m = metrics[item['pool']]
                m['groups']+=1;m['rollouts']+=len(natural);m['reward']+=sum(rewards[:self.a.group])
                m['correct']+=sum(f['correct'] for f in natural);m['closed']+=sum(f['finished'] for f in natural)
                m['looped']+=sum(f['looped'] for f in natural);m['tokens']+=sum(f['tokens'] for f in natural)
                m['forced']+=len(facts)-len(natural);m['forced_correct']+=sum(f['correct'] for f in facts[self.a.group:])
                varied = max(rewards)>min(rewards);m['flat_groups']+=not varied
                if not varied:
                    continue
                prompt = prompt_ids(item)
                for result, advantage in zip(results, centered_advantages(rewards)):
                    if result['ids']:
                        sequences.append({'ids':prompt+result['ids'],'start':len(prompt),'advantage':advantage,
                                          'sampler_logp':np.asarray(result['logp'],np.float32),'forced':result.get('forced')})
            packed = [base.pack(sequences[i::self.a.minibatches],self.a.pack_length) for i in range(self.a.minibatches)]
            t=time.time()
            for rows in packed:
                if rows:self.old_logprobs(rows)
            updates=[self.update(rows,self.lr(step)) for rows in packed]
            timing['train']=time.time()-t
            self.state['step']+=1
            totals=self.state['counts']
            for key,value in {'sampled_prompts':sampled,'sampled_completions':sampled*self.a.group,
                              'selected_prompts':len(groups),'generated_tokens':generated,
                              'trained_completions':len(sequences),'replay_examples':sum(u.get('replay_examples',0) for u in updates)}.items():
                totals[key]=totals.get(key,0)+value
            totals['unique_prompts']=sum(s.get('draws',0)>0 for s in self.state['curriculum'].values())
            output=self.reduce_metrics(metrics)
            for pool, signal in summarize_groups(records).items():output[pool]['learning_signal']=signal
            with (self.out/'learning-groups.jsonl').open('a') as handle:
                for row in records:handle.write(json.dumps(dict(row,step=self.state['step'],phase=config['phase_id']))+'\n')
            self._log({'event':'overnight_progress','counts':totals,'sampled_prompts':sampled,'refill_prompts':len(candidates),
                       'selected_prompts':len(groups),'sampled_surprisal':surprisal/max(logp_n,1),
                       'step_seconds':time.time()-begin,'remaining_seconds':max(0,self.a.deadline-time.time())})
            return output,updates,dict(timing),generated

        def update(self, rows, lr):
            tokens=sum(float(r['mask'].sum()) for r in rows)
            self.model.zero_grad(set_to_none=False)
            for p in self.trained:
                if p.grad is None:p.grad=torch.zeros_like(p)
            for group in self.opt.param_groups:group['lr']=group['base_lr']*lr
            stats=defaultdict(float)
            for batch in self._chunks(rows):
                mask=self._tensor(batch,'mask')
                if not bool(mask.any()):continue
                hidden=self._forward_hidden(batch);targets=self._tensor(batch,'targets').clamp_min(0)
                old=self._tensor(batch,'old_logp',torch.float32)
                weight=(old-self._tensor(batch,'sampler_logp',torch.float32)).exp().clamp(max=self.a.tis_cap)
                adv=self._tensor(batch,'advantage',torch.float32)*weight
                ref=self._tensor(batch,'ref_logp',torch.float32) if self.kl_reference is not None else None
                loss,s=grpo_token_loss(hidden,self.model.tok_embeddings.weight,targets,mask,old,adv,
                    clip_low=self.a.clip_low,clip_high=self.a.clip_high,normalizer=max(tokens,1),ref_logp=ref,
                    kl_coef=self.a.kl if ref is not None else 0)
                loss.backward();n=float(s['tokens'])
                stats['tokens']+=n;stats['clip']+=float(s['clip_fraction'])*n
                stats['ratio']+=float(s['mean_ratio'])*n;stats['tis']+=float(weight[mask].sum());stats['kl']+=float(s['kl'])*n
                del hidden,loss
            # Two checked examples per minibatch keep learning when RL is flat.
            pools=sorted(self.replay);rng=random.Random(f'{self.a.seed}/{self.state["step"]}/{self.state["counts"].get("replay_examples",0)}/{getattr(self,"_replay_update",0)}')
            self._replay_update=getattr(self,'_replay_update',0)+1
            replay=[]
            for i in range(2):
                other=[p for p in pools if p!='instructions'] or pools
                pool='instructions' if 'instructions' in pools and i==0 else other[(self.state['step']+self._replay_update+i)%len(other)]
                row=rng.choice(self.replay[pool]);prompt=prompt_ids(row);completion=row['completion']
                replay.append({'ids':prompt+completion,'start':len(prompt),'advantage':0,
                               'sampler_logp':np.zeros(len(completion),np.float32)})
            replay_rows=base.pack(replay,self.a.pack_length)
            replay_tokens=sum(float(r['mask'].sum()) for r in replay_rows);ce_total=0.0
            for batch in self._chunks(replay_rows):
                hidden=self._forward_hidden(batch);mask=self._tensor(batch,'mask')
                targets=self._tensor(batch,'targets').clamp_min(0)
                ce=-token_logprobs(hidden,self.model.tok_embeddings.weight,targets,mask).sum()/max(replay_tokens,1)
                (ce*config['replay_weight']).backward();ce_total+=float(ce.detach());del hidden,ce
            norm=torch.nn.utils.clip_grad_norm_(self.trained,self.a.grad_clip or float('inf'),foreach=True)
            if not torch.isfinite(norm):raise RuntimeError('non-finite overnight gradient')
            self.model.clear_fp8_weight_cache();self.opt.step();self.model.clear_fp8_weight_cache()
            n=max(stats['tokens'],1)
            return {'tokens':tokens,'clip_fraction':stats['clip']/n,'mean_ratio':stats['ratio']/n,
                    'tis_weight':stats['tis']/n,'kl':stats['kl']/n,'grad_norm':float(norm),
                    'replay_ce':ce_total,'replay_tokens':replay_tokens,'replay_examples':len(replay)}

        def judge(self, report):
            prior=self.state.get('best_pool_metrics')
            if prior and any(report[p]['accuracy'] < prior[p]['accuracy']-(.03 if p=='translation' else .08) for p in self.a.mix):
                # Use the same consecutive-strike and bounded rollback rules.
                original=report['_composite'];report['_composite']=min(original,self.state['best']['composite']-self.a.drop-.0001)
                verdict=super().judge(report);report['_composite']=original
            else:verdict=super().judge(report)
            if verdict=='best':self.state['best_pool_metrics']={p:report[p] for p in self.a.mix}
            return verdict

    base.Run=OvernightRun
    return OvernightRun


def main(argv=None):
    import argparse
    from spark_cpt import rl_train as base
    from specialist_rl.common import file_hash
    from specialist_rl.training import validate_training_inputs
    from specialist_rl.readiness import write_json_atomic
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);args=p.parse_args(argv)
    config=json.loads(Path(args.config).read_text())
    policy_hash=file_hash(args.config)
    for path,expected in config['artifacts'].items():
        if file_hash(path)!=expected:raise ValueError(f'phase artifact changed: {path}')
    a=base.arguments(config['arguments'])
    if a.deadline is None or not 0 < a.deadline-time.time() <= 12*3600:
        raise ValueError('overnight deadline must be in the next 12 hours')
    if a.hours>12:raise ValueError('overnight phase exceeds 12 hours')
    if not a.resume:raise ValueError('phase must preserve existing checkpoint until next successful save')
    report=validate_training_inputs(a,config['launch_manifest'])
    out=Path(a.output);receipt=out/'overnight-phase.json'
    if receipt.exists() and json.loads(receipt.read_text())['policy_sha256']!=policy_hash:
        raise ValueError('existing overnight phase has a different policy')
    if not receipt.exists():
        previous=json.loads((out/'launch-preflight.json').read_text())
        write_json_atomic(receipt,{'policy_sha256':policy_hash,'config':config,'previous_preflight':previous,
                                  'prepared_at':time.time(),'train_buckets':report['train_buckets'],
                                  'heldout_buckets':report['heldout_buckets']})
    run_class=install(config,policy_hash)
    original_arguments=base.arguments;base.arguments=lambda argv=None:a
    try:
        result=base.main(config['arguments'])
        run=run_class.active
        if (out/'STOP').exists():
            return result
        # This fold never controls in-training selection or the curriculum.
        # Compare selected and SFT under the same sampler and generation caps.
        import torch
        run.heldout=run.final_heldout
        comparisons={}
        for label,path in [('selected',out/'model-best.pt'),('sft',Path(a.weights))]:
            if time.time()>config['hard_deadline']-60:
                comparisons[label]={'unrun':'insufficient time inside the 12-hour budget'}
                continue
            loaded=torch.load(path,map_location='cpu',mmap=True,weights_only=False)
            run.model.load_state_dict(loaded['model'],strict=True);del loaded
            comparisons[label]=run.evaluate()
        write_json_atomic(out/'overnight-final-evaluation.json',{'policy_sha256':policy_hash,
                          'counts':run.state['counts'],'best':run.state['best'],
                          'comparisons':comparisons,'completed_at':time.time()})
        run._log({'event':'overnight_final_evaluation','file':'overnight-final-evaluation.json',
                  'best':run.state['best'],'counts':run.state['counts']})
        return result
    finally:base.arguments=original_arguments


if __name__=='__main__':
    main()
