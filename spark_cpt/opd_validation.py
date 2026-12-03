"""Versioned, trace-preserving validation of the deployed student policy."""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import Future, ThreadPoolExecutor
import gzip
import json
from pathlib import Path
import time

import torch

from agent_rl.packing import pack
from agent_rl.response_limits import completion_cap
from spark_cpt.opd_runtime import training_batches
from spark_cpt.opd_validation_contract import summarize
from spark_cpt.opd_validation_scoring import grade_code, instruction_flags, semantic_instruction
from spark_cpt.rl_loss import token_logprobs


def score_response(row, text, result, cap, code_client):
    from spark_cpt import rl_rewards
    from spark_cpt.rl_train import correctness
    from spark_cpt.choice_scoring import choice_answer
    closed = bool(result['finished'] and (row['mode'] == 'off' or '</think>' in text))
    flags = None
    semantic=False if row.get('semantic_gold') is not None and not closed else None
    if not closed:
        detail=dict(score=0.,category='capped' if len(result['ids'])>=cap else 'unclosed_response')
    elif row['check'] in ('ifeval_g', 'ifeval', 'indicifeval'):
        flags = instruction_flags(row, text)
        semantic=semantic_instruction(row,text)
        success=all(flags) and semantic is not False
        detail = dict(score=float(success), category=('passed' if success else
                      'constraint_failure' if not all(flags) else 'semantic_failure'))
    elif row['check'] == 'code':
        # Truncation is already an end-to-end failure. Do not spend CPU sandbox
        # work executing code that can never count as a finished response.
        detail = (grade_code(row, text, code_client) if closed else
                  dict(score=0., category='capped' if len(result['ids']) >= cap else 'unclosed_response'))
    elif row['check'] == 'letter':
        allowed = row.get('allowed_choices', tuple('ABCDEFGHIJ'))
        detail = dict(score=float(choice_answer(text, allowed) == row['gold']), category='answer_check')
    else:
        value, _ = correctness(row, text)
        detail = dict(score=float(value), category='answer_check')
    correct = bool(closed and detail['score'] >= .999)
    if not closed:
        detail['category'] = 'capped' if len(result['ids']) >= cap else 'unclosed_response'
    return dict(id=row['id'], family=row['family'], lang=row.get('lang', 'en'),
        target=row.get('target', row.get('lang', 'en')), mode=row['mode'],
        correct=correct, closed=closed, capped=bool(not result['finished'] and len(result['ids']) >= cap),
        looped=bool(rl_rewards.looped(text[-4000:])), tokens=len(result['ids']),
        grading=detail, constraint_flags=flags, semantic_correct=semantic,
        constraint_correct=(bool(closed and flags is not None and all(flags))
                            if row['check'] in ('ifeval_g','ifeval','indicifeval') else None))


@torch.no_grad()
def evaluate(run, selected, *, manifest, protocol_sha256, code_client, agent_client,
             heartbeat=lambda row: None, temperature=.6, score_fn=None):
    from agent_rl.remote_episodes import episodes
    from spark_cpt.rollout import rollout_attention
    score_fn=score_fn or score_response
    trace_dir = Path(run.out)/'validation'/f'step-{run.state["step"]:08d}'
    trace_dir.mkdir(parents=True, exist_ok=True)
    # A restarted, unsaved validation attempt gets its own file, never overwrites
    # the output that explains a previous checkpoint decision.
    trace_path = trace_dir/f'rank-{run.dist.rank}-{time.time_ns()}.jsonl.gz'
    report = dict(schema='opd_validation_report_v2', protocol_sha256=protocol_sha256)
    report['selection_domains'] = sorted(p for p,s in manifest['pools'].items()
                                          if s.get('selection_eligible'))
    run.model.eval()
    run.sampler.load_from(run.model)
    from spark_cpt.opd_validation_scoring import checker_registry
    import langdetect
    langdetect.DetectorFactory.seed=0
    langdetect.detect('This is an English validation initialization sentence.')
    for row in selected.get('instructions',[]):
        checker_registry(row)
    grading=ThreadPoolExecutor(max_workers=16)
    pending,invalid = {},[]
    try:
        with gzip.open(trace_path, 'wt') as trace, run.sampler.evaluation_full_vocabulary():
            # One cap-sorted queue per rank: each generate call waits for its
            # slowest row, so per-pool/per-mode calls serialize many long tails.
            work = []
            for pool, rows in selected.items():
                if pool in ('native_replay', 'agent_episodes'):
                    continue
                pending[pool] = []
                for i,row in enumerate(rows):
                    if i % run.dist.world != run.dist.rank:
                        continue
                    cap = completion_cap(row['mode'],len(row['prompt_ids']),run.a.pack_length,
                                         run.a.response_caps,row['cap'])
                    work.append((cap,len(row['prompt_ids']),pool,row))
            work.sort(key=lambda w:(w[0],w[1],w[3]['id']))
            def grade(args):
                row,text,result,cap = args
                return score_fn(row,text,result,cap,code_client)
            chunk_rows = max(1,int(getattr(run.a,'rollout_rows',128)))
            for lo in range(0,len(work),chunk_rows):
                chunk = work[lo:lo+chunk_rows]
                with rollout_attention():
                    generated = run.sampler.generate([w[3]['prompt_ids'] for w in chunk],[w[0] for w in chunk],
                        group=1,temperature=temperature,seed=0,prefill_tokens=run.a.prefill_tokens)
                if len(generated) != len(chunk):
                    raise ValueError('validation sampler result count changed')
                for (cap,_,pool,row),result in zip(chunk,generated):
                    text = run.tok.decode(result['ids'][:-1] if result['finished'] else result['ids'],
                                          skip_special_tokens=False)
                    trace.write(json.dumps(dict(event='generation',pool=pool,id=row['id'],
                        family=row['family'],mode=row['mode'],protocol_sha256=protocol_sha256,
                        step=run.state['step'],cap=cap,temperature=temperature,seed=0,
                        generated_ids=result['ids'],text=text,finished=result['finished']),
                        ensure_ascii=False)+'\n')
                    args = (row,text,result,cap)
                    if row['check'] in ('math','letter') or row.get('semantic_gold',{}).get('check')=='math':
                        # Symbolic math verifiers can use main-thread signal
                        # timeouts. Never move them into a worker thread.
                        future=Future()
                        try:future.set_result(grade(args))
                        except Exception as error:future.set_exception(error)
                    else:future=grading.submit(grade,args)
                    pending[pool].append((row['id'],future))
                trace.flush()
                heartbeat(dict(event='monitor_progress',rows_done=lo+len(chunk),local_rows=len(work)))
            local_ce = []
            for i,row in enumerate(selected['native_replay']):
                if i % run.dist.world != run.dist.rank:
                    continue
                total,count = 0.,0
                for batch in training_batches(pack([row],run.a.pack_length),1,128):
                    hidden = run._forward_hidden(batch)
                    mask = run._tensor(batch,'mask')
                    values = token_logprobs(hidden,run.model.tok_embeddings.weight,
                        run._tensor(batch,'targets').clamp_min(0),mask,chunk=512)
                    total -= float(values.sum());count += int(mask.sum())
                    del hidden,values
                local_ce.append(dict(lang=row['lang'],mode=row['mode'],nll=total,targets=count))
            cells = [r for rank in run.dist.gather_objects(local_ce) for r in rank]
            languages = {}
            for lang in sorted({r['lang'] for r in cells}):
                items = [r for r in cells if r['lang'] == lang]
                count = sum(r['targets'] for r in items)
                languages[lang] = dict(targets=count,ce=sum(r['nll'] for r in items)/max(count,1))
            count = sum(r['targets'] for r in cells)
            report['indic_retention'] = dict(n=len(cells),targets=count,
                ce=sum(r['nll'] for r in cells)/max(count,1),cells=cells,languages=languages)
            rows = selected['agent_episodes']
            mine = [r for i,r in enumerate(rows) if i % run.dist.world == run.dist.rank]
            tasks = [dict(r['episode_task'],mode=r['mode']) for r in mine]
            agent_error=None
            from agent_rl.sandbox_client import SandboxUnavailable
            try:
                results = episodes(tasks,run.sampler,run.template,agent_client,
                    policy_version=f'monitor-v2-{run.state["step"]}',temperature=temperature,
                    context=run.a.pack_length,response_caps=run.a.response_caps,deadline=run.stop_at,
                    allow_commentary=manifest.get('agent_protocol',{}).get('allow_commentary',False),
                    heartbeat=lambda turn,tokens:heartbeat(dict(event='monitor_agent_progress',
                        turn=turn,generated_tokens=tokens)))
                if any(result.get('stop_reason')=='deadline' for result in results):
                    agent_error='validation deadline elapsed; incomplete episodes are not model failures'
                    results=[]
            except SandboxUnavailable as error:
                # All ranks rendezvous before marking this monitor invalid.
                # An unavailable environment is never a negative model label.
                results=[];agent_error=type(error).__name__+': '+str(error)
            local = []
            for row,result in zip(mine,results):
                fact = dict(id=row['id'],family=row['family'],lang=row['lang'],target=row['lang'],
                    mode=row['mode'],correct=bool(result['success']),closed=not result['truncated'],
                    capped=result.get('stop_reason')=='token_limit',tokens=result['tokens'],looped=False,
                    stop_reason=result.get('stop_reason','legacy_unspecified'))
                trace.write(json.dumps(dict(pool='agent_episodes',step=run.state['step'],
                    protocol_sha256=protocol_sha256,episode=result,**fact),ensure_ascii=False)+'\n')
                local.append(fact)
            ranks=run.dist.gather_objects(dict(facts=local,error=agent_error))
            invalid.extend({'pool':'agent_episodes','error':rank['error']} for rank in ranks if rank['error'])
            merged=[r for rank in ranks for r in rank['facts']]
            report['agent_episodes'] = summarize(merged)
            reasons=defaultdict(int)
            for fact in merged:reasons[fact['stop_reason']]+=1
            report['agent_episodes']['stop_reasons']=dict(reasons)
            # CPU program execution overlaps the remaining GPU generation.
            # Synchronize grade availability explicitly on both ranks.
            for pool,work in pending.items():
                local,errors=[],[]
                for identity,future in work:
                    try:fact=future.result()
                    except Exception as error:
                        errors.append(dict(id=identity,error=type(error).__name__+': '+str(error)))
                        continue
                    trace.write(json.dumps(dict(event='grade',pool=pool,protocol_sha256=protocol_sha256,
                        step=run.state['step'],**fact),ensure_ascii=False)+'\n')
                    local.append(fact)
                trace.flush()
                ranks=run.dist.gather_objects(dict(facts=local,errors=errors))
                invalid.extend(dict(pool=pool,**error) for rank in ranks for error in rank['errors'])
                merged=[r for rank in ranks for r in rank['facts']]
                report[pool]=summarize(merged)
                failures=defaultdict(int)
                for fact in merged:failures[fact['grading']['category']]+=1
                report[pool]['failure_categories']=dict(failures)
                if pool=='instructions':
                    semantic=[fact for fact in merged if fact.get('semantic_correct') is not None]
                    constraints=[fact for fact in merged if fact.get('constraint_correct') is not None]
                    report[pool]['constraint_strict_accuracy']=sum(f['constraint_correct'] for f in constraints)/max(1,len(constraints))
                    report[pool]['semantic_n']=len(semantic)
                    report[pool]['semantic_accuracy']=(sum(f['semantic_correct'] for f in semantic)/len(semantic) if semantic else None)
                heartbeat(dict(event='monitor_grading_complete',pool=pool,invalid=sum(len(r['errors']) for r in ranks)))
        report['valid']=not invalid
        report['unavailable']=invalid
        report['_composite'] = (sum(report[p]['macro_accuracy'] for p in report['selection_domains'])/len(report['selection_domains'])
                                if not invalid else None)
        report['traces'] = run.dist.gather_objects(dict(rank=run.dist.rank,path=str(trace_path)))
        return report
    finally:
        grading.shutdown(wait=True,cancel_futures=True)
        run.model.train()
