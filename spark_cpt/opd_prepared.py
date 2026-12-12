"""Opt-in single-teacher OPD update engine for the approved five-way allocation.

This is a training component, not a launch command. A controller must provide
qualified source/model contracts, monitor selection, exact-state checkpoints,
deadline and storage admission before using it on paid GPUs.
"""
from __future__ import annotations

from collections import defaultdict
import copy
import hashlib
import gzip
import json
from pathlib import Path
import time

import numpy as np
import torch

from spark_cpt.model_contract import output_weight_of

from agent_rl.packing import pack
from agent_rl.response_limits import completion_cap
from spark_cpt.opd_budget import BUCKETS, TargetBudget
from spark_cpt.opd_curriculum import initialize_curriculum, bounded_draw_count
from spark_cpt.opd_trace import append_trace, distribution_sample
from spark_cpt.opd_objective import exact_reverse_kl
from spark_cpt.opd_runtime import training_batches
from spark_cpt.rl_loss import token_logprobs
from spark_cpt.rl_select import prompt_ids
from spark_cpt.rl_train import Run
from spark_cpt.rollout import rollout_attention
from spark_cpt.train import final_hidden


def prepared_records(paths):
    for path in paths:
        with (gzip.open(path, 'rt') if str(path).endswith('.gz') else Path(path).open()) as source:
            for line in source:
                if line.strip():
                    yield json.loads(line)


class PreparedOPDRun(Run):
    def __init__(self, *args, teacher, support, sandbox_client=None, template=None,
                 token_shares=None, mode_shares=None, replay_coefficient=.2,
                 update_targets=262144, max_waves=8, **kwargs):
        super().__init__(*args, **kwargs)
        if replay_coefficient <= 0 or not 1 <= max_waves <= 32 or update_targets < 1:
            raise ValueError('invalid update budget or replay coefficient')
        self.teacher = teacher.eval().requires_grad_(False)
        self.teacher_box = final_hidden(teacher)
        self.support = support
        if getattr(self.sampler, 'opd_support_sha256', None) != support.sha256:
            raise ValueError('sampler does not enforce this exact shared support')
        self.sandbox_client, self.template = sandbox_client, template
        self.replay_coefficient = replay_coefficient
        self.update_targets, self.max_waves = update_targets, max_waves
        self.token_shares = token_shares or dict.fromkeys(BUCKETS, .2)
        self.mode_shares = mode_shares or dict(off=.25, low=.25, high=.5)
        if (set(self.mode_shares) != {'off', 'low', 'high'} or any(v <= 0 for v in self.mode_shares.values())
                or abs(sum(self.mode_shares.values()) - 1) > 1e-9):
            raise ValueError('positive off/low/high mode shares must sum to one')
        self.state['target_budget'] = TargetBudget(self.token_shares).state_dict()
        self.state['mode_targets'] = {b: dict.fromkeys(self.mode_shares, 0) for b in BUCKETS}
        self.state['agent_objective_targets'] = {m:{} for m in self.mode_shares}
        self.state['native_language_targets'] = {m:dict.fromkeys(('hi','bn','ta','te','kn','mr','gu'),0) for m in self.mode_shares}
        self.state['source_group_targets'] = {b:{m:{} for m in self.mode_shares} for b in ('math','science','agentic_customer_service')}
        self.state['native_agent_language_targets']={m:dict.fromkeys(('hi','bn','ta','te','kn','mr','gu'),0) for m in self.mode_shares}
        self.stop_requested = False

    def load_prepared(self, paths):
        """Load admitted training records; never renormalize a missing bucket."""
        self.prepared = defaultdict(lambda: defaultdict(list))
        seen = set()
        native_cells = set()
        for row in prepared_records(paths):
            bucket, mode = row['budget_bucket'], row['mode']
            if row['id'] in seen or bucket not in BUCKETS or mode not in self.mode_shares:
                raise ValueError('duplicate record or invalid allocation cell')
            if row.get('split') != 'train' or not row.get('family'):
                raise ValueError('train-only family-bound records required')
            if bucket == 'indic_retention':
                if (row['objective'] != 'replay' or row['lang'] == 'en'
                        or row.get('native_visible_targets') is not True):
                    raise ValueError('Indic retention requires native visible-answer replay masks')
                native_cells.add((row['lang'], mode))
                # Packing verifies nonempty, ordered assistant spans and length.
                pack([row], self.a.pack_length)
            elif row['objective']=='native_agent_replay':
                if (bucket!='agentic_customer_service' or row['lang']=='en' or
                        not row.get('oracle_success') or not row.get('teacher_bypassed')):
                    raise ValueError('native agent actions require an independently verified replay contract')
                pack([row],self.a.pack_length)
            elif row['objective'] == 'agent_episode':
                if bucket != 'agentic_customer_service' or self.sandbox_client is None or self.template is None:
                    raise ValueError('agent episodes require an admitted sandbox and native template')
                if row['lang'] != 'en':
                    raise ValueError('this stock teacher cannot qualify Indic agent OPD; use native replay/RLVR')
            elif row['objective'] == 'opd':
                prefix = self._prompt(row)
                self.support.check_prefix(prefix)
                if not prefix or len(prefix) >= self.a.pack_length:
                    raise ValueError('invalid OPD prefix length')
            else:
                raise ValueError('unqualified objective for allocation bucket')
            seen.add(row['id'])
            self.prepared[bucket][mode].append(row)
        TargetBudget(self.token_shares).next_bucket(self.prepared)
        for bucket in BUCKETS:
            if set(self.prepared[bucket]) != set(self.mode_shares):
                raise ValueError(f'incomplete thinking modes in {bucket}')
            for mode, rows in self.prepared[bucket].items():
                if len(rows) < self.dist.world:
                    raise ValueError(f'insufficient rank-distinct rows in {bucket}/{mode}')
                rows.sort(key=lambda r: hashlib.sha256((self.a.seed+r['id']).encode()).digest())
        if native_cells != {(l, m) for l in ('hi', 'bn', 'ta', 'te', 'kn', 'mr', 'gu') for m in self.mode_shares}:
            raise ValueError('all seven Indic retention languages and all three modes required')

    @staticmethod
    def _prompt(item):
        value = item.get('prompt_ids')
        return value if value is not None else prompt_ids(item)

    @staticmethod
    def _source_group(bucket, row):
        if bucket == 'math':return 'foundation' if row.get('source') == 'openai/gsm8k' else 'advanced'
        if bucket == 'science':return 'grounded' if row.get('evidence_conditioned') else 'closed_book'
        if bucket == 'agentic_customer_service':return 'instructions' if row.get('instruction_prefix') else 'reference_conversation'
        return None

    def _draw_prepared(self, bucket, mode, count, objective=None, lang=None, source_group=None):
        rows = [r for r in self.prepared[bucket][mode] if (objective is None or r['objective']==objective)
                and (lang is None or r['lang']==lang)
                and (source_group is None or self._source_group(bucket,r)==source_group)]
        key = f'{bucket}/{mode}/{objective or "all"}/{lang or "all"}/{source_group or "all"}'
        cursor = self.state['cursor'].get(key, 0)
        multiple=getattr(self.a,'wave_target_multiple',None)
        if multiple is not None:
            def cost(row):
                if row['objective'] in ('replay','native_agent_replay'):
                    return sum(hi-lo for lo,hi in row['loss_spans'])
                if row['objective']=='agent_episode':return (self.a.pack_length+1)*self.a.samples
                return completion_cap(mode,len(self._prompt(row)),self.a.pack_length,
                    getattr(self.a,'response_caps',None),row['cap'])*self.a.samples
            count=bounded_draw_count(rows,cursor=cursor,world=self.dist.world,maximum=count,
                cost=cost,target_limit=int(multiple*self.update_targets))
        chosen = [rows[((cursor+i)*self.dist.world+self.dist.rank) % len(rows)] for i in range(count)]
        self._wave_ids=[r['id'] for r in chosen]
        self._wave_parents=[r['family'] for r in chosen]
        self.state['cursor'][key] = cursor + count
        return chosen

    def _wave(self, bucket, mode, wave):
        count = min(self.a.prompts_per_rank, self.a.rollout_rows // self.a.samples)
        if bucket == 'agentic_customer_service':
            count = min(count, getattr(self.a, 'agent_prompts_per_rank', self.a.prompts_per_rank))
        if count < 1:
            raise ValueError('samples exceed active sequence limit')
        schedule=self.state.get('curriculum',self.state)
        objective=None
        if bucket=='agentic_customer_service':
            choices={r['objective'] for r in self.prepared[bucket][mode]}
            counters=schedule['agent_objective_targets'][mode]
            native_share=getattr(self.a,'agent_native_share',0.)
            shares=dict(agent_episode=.5,opd=.5-native_share,native_agent_replay=native_share)
            choices={o for o in choices if shares.get(o,0)>0}
            if native_share and 'native_agent_replay' not in choices:
                raise ValueError('configured native agent share has no admitted records')
            objective=min(sorted(choices),key=lambda o:counters.get(o,0)/shares[o])
        self._wave_objective=objective
        native_lang = None
        if bucket == 'indic_retention' or objective=='native_agent_replay':
            key='native_language_targets' if bucket=='indic_retention' else 'native_agent_language_targets'
            counters = schedule[key][mode]
            native_lang = min(counters, key=counters.get)
            available = sum(r['lang']==native_lang for r in self.prepared[bucket][mode])
            count = min(count, available//self.dist.world)
            if count < 1:raise ValueError('insufficient rank-distinct native language rows')
        self._native_language = native_lang
        source_group = None
        if bucket in ('math','science'):
            groups = {self._source_group(bucket,r) for r in self.prepared[bucket][mode]}
            if len(groups) > 1:
                consumed = sum(self.state['target_budget']['targets'].values())
                shares = (dict(foundation=.6,advanced=.4) if consumed < 20_000_000
                          else dict(foundation=.3,advanced=.7)) if bucket == 'math' else dict(grounded=.5,closed_book=.5)
                counters = schedule['source_group_targets'][bucket][mode]
                source_group = min((g for g in shares if g in groups),key=lambda g:counters.get(g,0)/shares[g])
        elif bucket == 'agentic_customer_service' and objective == 'opd':
            groups={self._source_group(bucket,r) for r in self.prepared[bucket][mode] if r['objective']=='opd'}
            counters=schedule['source_group_targets'][bucket][mode]
            fraction=getattr(self.a,'instruction_prefix_share',.5)
            shares=dict(instructions=fraction,reference_conversation=1-fraction)
            groups={g for g in groups if shares[g]>0}
            source_group=min(sorted(groups),key=lambda g:counters.get(g,0)/shares[g])
        self._wave_source_group = source_group
        items = self._draw_prepared(bucket, mode, count, objective, native_lang, source_group)
        if bucket == 'indic_retention' or objective=='native_agent_replay':
            if getattr(self.a,'trace_every',0) and self.state['step']%self.a.trace_every==0:
                row=items[0]
                append_trace(self.out/'training-traces',self.dist.rank,dict(event='verified_replay',
                    step=self.state['step'],bucket=bucket,mode=mode,id=row['id'],family=row['family'],
                    ids=row['ids'],loss_spans=row['loss_spans'],teacher_bypassed=True))
            return [dict(ids=r['ids'], loss_spans=r['loss_spans']) for r in items], 0, len(items)
        seed = int(hashlib.sha256(f'{self.a.seed}/{self.state["step"]}/{wave}/{self.dist.rank}'.encode()).hexdigest()[:12], 16)
        if any(r['objective'] == 'agent_episode' for r in items):
            if not all(r['objective'] == 'agent_episode' for r in items):
                raise ValueError('one agent cell cannot mix single-turn and complete-episode representations')
            from agent_rl.remote_episodes import episodes
            tasks = [dict(r['episode_task'], mode=mode) for r in items for _ in range(self.a.samples)]
            result = episodes(tasks, self.sampler, self.template, self.sandbox_client,
                policy_version=f'opd-update-{self.state["step"]}', seed=seed,
                temperature=self.a.temperature, context=self.a.pack_length,
                deadline=min(getattr(self.a,'deadline',None) or float('inf'),
                             getattr(self,'stop_at',float('inf'))),
                response_caps=getattr(self.a,'response_caps',None),
                allow_commentary=getattr(self.a,'allow_tool_commentary',False),
                heartbeat=(lambda turn,tokens:self.event(dict(event='agent_progress',
                    step=self.state['step'],wave=wave,turn=turn,generated_tokens=tokens)))
                    if hasattr(self,'event') else None)
            records = [d for episode in result for d in episode['decisions']]
            if getattr(self.a,'trace_every',0) and self.state['step']%self.a.trace_every==0:
                append_trace(self.out/'training-traces',self.dist.rank,dict(event='agent_rollout',
                    step=self.state['step'],mode=mode,bucket=bucket,episode=result[0]))
            # Every exact decision prefix includes only observations actually
            # seen before that decision. These observations are never targets.
            for record in records:
                self.support.check_prefix(record['ids'])
            return records, sum(r['tokens'] for r in result), len(result)
        prompts = [self._prompt(r) for r in items]
        caps = [completion_cap(mode,len(p),self.a.pack_length,
                    getattr(self.a,'response_caps',None),r['cap']) for r,p in zip(items,prompts)]
        if min(caps) < 1:
            raise ValueError('no generation room')
        with rollout_attention():
            result = self.sampler.generate(prompts, caps, group=self.a.samples,
                temperature=self.a.temperature, seed=seed, prefill_tokens=self.a.prefill_tokens)
        if len(result) != len(items)*self.a.samples:
            raise ValueError('sampler result count changed')
        if getattr(self.a,'trace_every',0) and self.state['step']%self.a.trace_every==0:
            row=items[0];response=result[0]
            append_trace(self.out/'training-traces',self.dist.rank,dict(event='student_rollout',
                step=self.state['step'],id=row['id'],family=row['family'],mode=mode,bucket=bucket,
                prompt_ids=prompts[0],generated_ids=response['ids'],finished=response['finished'],
                text=self.tok.decode(response['ids'],skip_special_tokens=False)))
        records = []
        for i, r in enumerate(result):
            prefix = prompts[i//self.a.samples]
            if r['ids']:
                records.append(dict(ids=prefix+r['ids'], loss_spans=[[len(prefix), len(prefix)+len(r['ids'])]]))
        return records, sum(len(r['ids']) for r in result), len(result)

    def step_prepared(self):
        start = time.monotonic()
        phase_times = dict(rollout=0., packing=0., update=0.)
        budget = TargetBudget(self.token_shares, self.state['target_budget'])
        recent=(initialize_curriculum(self.state,self.mode_shares,self.token_shares)
                if getattr(self.a,'recent_curriculum',False) else None)
        scheduler=TargetBudget(self.token_shares,recent['budget']) if recent else budget
        mode_targets=copy.deepcopy(recent['mode_targets'] if recent else self.state['mode_targets'])
        lifetime_modes=copy.deepcopy(self.state['mode_targets'])
        self._traced_buckets=set()
        work, counted, generated = defaultdict(list), 0, 0
        global_bucket_targets = defaultdict(int)
        global_objective_targets=defaultdict(int)
        global_bucket_opd_targets=defaultdict(int)
        self.sampler.load_from(self.model)
        for wave in range(self.max_waves):
            deadline=getattr(self.a,'deadline',None)
            stop_at = min(deadline or float('inf'), getattr(self, 'stop_at', float('inf')))
            halt=self.stop_requested or (self.out/'STOP').exists() or time.time()>=stop_at-180
            if self.dist.sum([float(halt)],self.device)[0]>0:
                if not work:raise StopIteration('coordinated update-boundary stop')
                break
            bucket = scheduler.next_bucket(self.prepared)
            mode = min(self.mode_shares, key=lambda m: mode_targets[bucket][m]/self.mode_shares[m])
            before = time.monotonic()
            if hasattr(self, 'event'):
                self.event(dict(event='wave_start', step=self.state['step'], wave=wave, bucket=bucket, mode=mode))
            records, local_generated, local_presentations = self._wave(bucket, mode, wave)
            phase_times['rollout'] += time.monotonic()-before
            before = time.monotonic()
            rows = pack(records, self.a.pack_length)
            phase_times['packing'] += time.monotonic()-before
            local_targets = sum(int(r['mask'].sum()) for r in rows)
            targets, produced, presentations = self.dist.sum(
                [local_targets, local_generated, local_presentations], self.device)
            if targets <= 0:
                raise RuntimeError('empty trained target wave; abort instead of spending hours without learning')
            budget.settle(bucket, int(targets), int(presentations))
            if recent:scheduler.settle(bucket,int(targets),int(presentations))
            kind=('retention' if bucket=='indic_retention' else
                  'native_agent' if self._wave_objective=='native_agent_replay' else 'opd')
            global_objective_targets[kind]+=int(targets)
            if kind=='opd':global_bucket_opd_targets[bucket]+=int(targets)
            draws=self.dist.gather_objects(dict(ids=self._wave_ids,parents=self._wave_parents))
            if recent:
                recent['seen_ids'][bucket].update(x for draw in draws for x in draw['ids'])
                recent['seen_parents'][bucket].update(x for draw in draws for x in draw['parents'])
            if hasattr(self,'event'):self.event(dict(event='wave_draw',step=self.state['step'],
                wave=wave,bucket=bucket,mode=mode,objective=self._wave_objective,rank_draws=draws))
            global_bucket_targets[bucket] += int(targets)
            mode_targets[bucket][mode] += int(targets)
            lifetime_modes[bucket][mode]+=int(targets)
            for ledger in ([self.state,recent] if recent else [self.state]):
                if bucket=='indic_retention' or kind=='native_agent':
                    key='native_language_targets' if bucket=='indic_retention' else 'native_agent_language_targets'
                    ledger[key][mode][self._native_language]+=int(targets)
                if bucket in ledger['source_group_targets'] and self._wave_source_group is not None:
                    counters=ledger['source_group_targets'][bucket][mode]
                    counters[self._wave_source_group]=counters.get(self._wave_source_group,0)+int(targets)
                if bucket=='agentic_customer_service':
                    counters=ledger['agent_objective_targets'][mode]
                    counters[self._wave_objective]=counters.get(self._wave_objective,0)+int(targets)
            work[bucket,kind].extend(rows)
            counted += int(targets); generated += int(produced)
            if counted >= self.update_targets:
                break
        # Separately normalized OPD and retention objectives. The .2 replay
        # coefficient is distinct from the 20% native token allocation.
        replay_targets=global_objective_targets['retention']
        native_agent_targets=global_objective_targets['native_agent']
        opd_targets=global_objective_targets['opd']
        update_start = time.monotonic()
        gpu_events = defaultdict(list)
        def timed(name, function):
            if self.device.type != 'cuda':
                return function()
            begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            begin.record()
            result = function()
            end.record()
            gpu_events[name].append((begin, end))
            return result
        if self.device.type=='cuda':
            torch.cuda.reset_peak_memory_stats(self.device)
            update_base_memory=torch.cuda.memory_allocated(self.device)
        else:update_base_memory=0
        self.model.zero_grad(set_to_none=False)
        for p in self.trained:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
        lr = self.lr(self.state['step'])
        for group in self.opt.param_groups:
            group['lr'] = group['base_lr'] * lr
        sums = {key:torch.zeros((),device=self.device) for key in ('replay_ce_sum','native_agent_ce_sum','conditional_reverse_kl_sum')}
        bucket_kl={b:torch.zeros((),device=self.device) for b in BUCKETS}
        for (bucket,kind), rows in work.items():
            for batch in training_batches(rows, self.a.microbatch, 128):
                mask = self._tensor(batch, 'mask')
                if not any(row['mask'].any() for row in batch):
                    continue
                if kind in ('retention','native_agent'):
                    hidden = timed('student_forward',lambda:self._forward_hidden(batch))
                    target = self._tensor(batch, 'targets').clamp_min(0)
                    values = timed('replay_head',lambda:token_logprobs(hidden,
                        output_weight_of(self.model), target, mask, chunk=512))
                    normalizer=replay_targets if kind=='retention' else native_agent_targets
                    coefficient=(self.replay_coefficient if kind=='retention' else
                                 getattr(self.a,'native_agent_coefficient',.2))
                    loss=-values.sum()/max(normalizer,1)
                    key='replay_ce_sum' if kind=='retention' else 'native_agent_ce_sum'
                    sums[key]-=values.detach().sum()
                    timed('backward',lambda:(coefficient*loss).backward())
                else:
                    with torch.no_grad():
                        teacher_hidden = timed('teacher_forward',lambda:self._forward_hidden(batch, self.teacher, self.teacher_box))
                    hidden = timed('student_forward',lambda:self._forward_hidden(batch))
                    loss, values = timed('opd_head',lambda:exact_reverse_kl(hidden, output_weight_of(self.model),
                        teacher_hidden, output_weight_of(self.teacher), mask, self.support,
                        chunk=512, normalizer=max(opd_targets, 1),
                        engine=getattr(self.a, 'opd_head', 'reference')))
                    if (getattr(self.a,'trace_every',0) and self.state['step']%self.a.trace_every==0
                            and bucket not in self._traced_buckets):
                        self._traced_buckets.add(bucket)
                        facts=distribution_sample(hidden,output_weight_of(self.model),
                            teacher_hidden,output_weight_of(self.teacher),mask,self.support)
                        for fact in facts:
                            row,at=fact['row'],fact['position']
                            segment=batch[row]['segments'][at]
                            segment_start=int(np.flatnonzero(batch[row]['segments']==segment)[0])
                            fact['context_tail']=self.tok.decode(batch[row]['inputs'][max(segment_start,at-128):at+1].tolist(),skip_special_tokens=False)
                            fact['sampled_next_id']=int(batch[row]['targets'][at])
                            for key in ('student_top','teacher_top'):
                                for item in fact[key]:item['token']=self.tok.decode([item['id']],skip_special_tokens=False)
                        append_trace(self.out/'training-traces',self.dist.rank,dict(event='teacher_supervision',
                            step=self.state['step'],bucket=bucket,support_sha256=self.support.sha256,
                            probabilities=facts,teacher_completion_generated=False))
                    sums['conditional_reverse_kl_sum'] += values.sum()
                    bucket_kl[bucket] += values.sum()
                    timed('backward',loss.backward)
                    del teacher_hidden
                del hidden, loss, values
        timed('gradient_sync',lambda:self.dist.grads(self.trained))
        norm = torch.nn.utils.clip_grad_norm_(self.trained, self.a.grad_clip, foreach=True)
        if not torch.isfinite(norm):
            raise RuntimeError('nonfinite OPD gradient; optimizer was not stepped')
        self.model.clear_fp8_weight_cache()
        timed('optimizer',self.opt.step)
        self.model.clear_fp8_weight_cache()
        self.state.update(step=self.state['step']+1,target_budget=budget.state_dict(),mode_targets=lifetime_modes)
        if recent:recent.update(budget=scheduler.state_dict(),mode_targets=mode_targets)
        phase_times['update'] = time.monotonic()-update_start
        elapsed = time.monotonic()-start
        if self.dist.on:
            t = torch.tensor(elapsed, device=self.device)
            self.dist.dist.all_reduce(t, op=self.dist.dist.ReduceOp.MAX)
            elapsed = float(t)
        totals = self.dist.sum([sums['conditional_reverse_kl_sum'], sums['replay_ce_sum'],sums['native_agent_ce_sum']], self.device)
        bucket_values=self.dist.sum([bucket_kl[b] for b in BUCKETS],self.device)
        gpu_ms={name:sum(begin.elapsed_time(end) for begin,end in events)
                for name,events in gpu_events.items()}
        return dict(step=self.state['step'], trained_target_tokens=counted, generated_tokens=generated,
                    seconds=elapsed, trained_target_tokens_per_second=counted/max(elapsed, 1e-9),
                    generated_tokens_per_second=generated/max(elapsed, 1e-9), grad_norm=float(norm),
                    conditional_reverse_kl_sum=totals[0], replay_ce_sum=totals[1],
                    opd_targets=opd_targets, replay_targets=replay_targets,native_agent_targets=native_agent_targets,
                    native_agent_ce_sum=totals[2],
                    replay_coefficient=self.replay_coefficient, allocation=budget.report(),
                    bucket_kl_mean={b:(v/global_bucket_opd_targets[b] if global_bucket_opd_targets[b] else None)
                        for b,v in zip(BUCKETS,bucket_values) if b!='indic_retention'},
                    update_base_memory_bytes=update_base_memory,
                    update_peak_memory_bytes=torch.cuda.max_memory_allocated(self.device) if self.device.type=='cuda' else 0,
                    phase_seconds=phase_times,
                    gpu_phase_ms=gpu_ms,
                    native_language_targets=copy.deepcopy(self.state['native_language_targets']),
                    source_group_targets=copy.deepcopy(self.state['source_group_targets']),
                    mode_targets=copy.deepcopy(lifetime_modes),
                    recent_allocation=scheduler.report() if recent else None,
                    unique_training_rows={b:len(v) for b,v in recent['seen_ids'].items()} if recent else None,
                    unique_training_parents={b:len(v) for b,v in recent['seen_parents'].items()} if recent else None)
