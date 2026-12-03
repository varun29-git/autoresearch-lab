"""Native-token episode sampling against the external CPU environment gateway.

Only sampled assistant decisions become training targets. Server observations
and deterministic customer messages are excluded. Infrastructure errors abort
the batch instead of becoming negative examples for the learner.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import time

from agent_rl.protocol import CALL, assistant_call, action_calls, action_messages
from agent_rl.response_limits import completion_cap


def episodes(tasks, sampler, template, client, *, policy_version, seed=0,
             temperature=.8, context=8192, action_cap=256, horizon=12,
             deadline=None, heartbeat=None, response_caps=None, allow_commentary=False):
    from spark_cpt.rollout import rollout_attention

    capabilities = client.capabilities()
    states = []
    try:
        def reset_task(task):
            mode = task.get('mode', 'off')
            reset = client.reset(task['id'], capabilities['task_registry_digest'],
                                 lang=task['lang'], mode=mode, policy_version=policy_version,
                                 seed=task.get('seed', 0))
            return dict(task=task, reset=reset, messages=action_messages(reset['messages'],allow_commentary),
                               tools=reset['tools'], version=0, decisions=[], tokens=0,
                               done=False, truncated=False, stop_reason=None, think_tokens=0, mode=mode)

        # Collect successful resets even if another reset fails, so finally can
        # close them. Never make one network round trip per sequential episode.
        with ThreadPoolExecutor(max_workers=32) as pool:
            futures = [pool.submit(reset_task, task) for task in tasks]
            failure = None
            for future in futures:
                try:
                    states.append(future.result())
                except Exception as error:
                    failure = failure or error
            if failure is not None:
                raise failure

        def advance(item):
            state, calls, thought, commentary = item
            message = {'role': 'assistant', 'content': commentary, 'tool_calls': []}
            if thought:
                message['reasoning_content'] = thought
            for call in calls:
                message['tool_calls'] += assistant_call(call['name'], call['arguments'])['tool_calls']
            state['messages'].append(message)
            for call in calls:
                response = client.step(state['reset']['episode_id'], state['version'], call)
                state['version'] = response['observable_state_version']
                state['done'] = response['done']
                state['messages'].append({'role': 'tool', 'content': json.dumps(
                    response['observation'], ensure_ascii=False, separators=(',', ':'))})
                if response.get('customer_reply') is not None:
                    state['messages'].append({'role': 'user', 'content': response['customer_reply']})
                if state['done']:
                    state['stop_reason']='completed'
                    break

        for turn in range(horizon):
            if deadline is not None and time.time() >= deadline:
                for state in states:
                    if not state['done'] and not state['truncated']:state['stop_reason']='deadline'
                break
            active, prompts, caps = [], [], []
            for state in states:
                if state['done'] or state['truncated']:
                    continue
                prompt = template.prompt(state['messages'], state['tools'], mode=state['mode'])
                fallback = action_cap if state['mode'] == 'off' else {'low':512,'high':1024}[state['mode']]
                cap = completion_cap(state['mode'],len(prompt),context,response_caps,fallback)
                if cap < 8:
                    state['truncated'] = True
                    state['stop_reason']='context_limit'
                    continue
                active.append(state); prompts.append(prompt); caps.append(cap)
            if not active:
                break
            with rollout_attention():
                generated = sampler.generate(prompts, caps, group=1, temperature=temperature,
                    seed=int(hashlib.sha256(f'{seed}/{turn}'.encode()).hexdigest()[:12], 16))
            if len(generated) != len(active):
                raise ValueError('sampler result count changed')
            pending = []
            for state, prompt, result, cap in zip(active, prompts, generated, caps):
                ids, logp = result['ids'], result['logp']
                if len(ids) != len(logp):
                    raise ValueError('sampler alignment changed')
                if ids:
                    state['decisions'].append(dict(ids=prompt + ids,
                        loss_spans=[[len(prompt), len(prompt) + len(ids)]], logp=list(logp)))
                state['tokens'] += len(ids)
                if not result['finished']:
                    state['truncated'] = True
                    state['stop_reason']='token_limit' if len(ids)>=cap else 'unfinished_generation'
                    continue
                text = template.tok.decode(ids[:-1], skip_special_tokens=False)
                thought = ''
                try:
                    if state['mode'] != 'off':
                        thought, boundary, text = text.partition('</think>')
                        if not boundary:
                            raise ValueError('unclosed_thinking')
                        state['think_tokens'] += len(template.tok.encode(thought, add_special_tokens=False).ids)
                    schemas = {t['function']['name']: t['function']['parameters'] for t in state['tools']}
                    calls = action_calls(text, schemas,allow_commentary=allow_commentary)
                    asks_customer = any(c['name'] == 'request_customer_input' or
                                        c['name'].endswith('_ask_customer') for c in calls)
                    if len(calls) > 3 or len(calls) > 1 and asks_customer:
                        raise ValueError('invalid_turn_grouping')
                except ValueError as error:
                    state['truncated'] = True
                    state['stop_reason']='invalid_action'
                    state['action_error']=str(error)
                    continue
                pending.append((state, calls, thought, CALL.sub('',text).strip() if allow_commentary else ''))
            # Independent environments proceed concurrently while each
            # environment preserves tool-call order and its version contract.
            with ThreadPoolExecutor(max_workers=32) as pool:
                list(pool.map(advance, pending))
            if heartbeat:
                heartbeat(turn + 1, sum(s['tokens'] for s in states))
        def finalize(state):
            result = client.finalize(state['reset']['episode_id'], state['version'],
                generated_tokens=state['tokens'], truncated=state['truncated'] or not state['done'])
            return dict(result, decisions=state['decisions'], tokens=state['tokens'],
                            id=state['task']['id'], kind=state['task']['kind'],
                            mode=state['mode'], think_tokens=state['think_tokens'],
                            stop_reason=state['stop_reason'] or ('completed' if state['done'] else 'horizon'),
                            action_error=state.get('action_error'))
        with ThreadPoolExecutor(max_workers=32) as pool:
            return list(pool.map(finalize, states))
    finally:
        def close(state):
            try:
                client.close(state['reset']['episode_id'])
            except Exception:
                # TTL also reclaims orphan sessions; never hide the original
                # rollout/environment failure with a cleanup failure.
                pass
        with ThreadPoolExecutor(max_workers=32) as pool:
            list(pool.map(close, states))
