"""Authenticated CPU environment gateway. No GPU or training launch code.

Registry JSONL and credentials are external artifacts. Run one ASGI worker:
episode state is deliberately process-local and invalid after a service restart.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import hmac
import json
import os
from pathlib import Path
import secrets
import threading
import time

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


@dataclass
class Episode:
    world: object
    role: str
    mode: str
    policy_version: str
    touched: float = field(default_factory=time.monotonic)
    version: int = 0
    receipts: dict = field(default_factory=dict)
    finalized: dict | None = None
    lock: object = field(default_factory=threading.RLock)


def create_app(registry, tokens, *, code_runner=None, max_sessions=128, ttl=1800):
    from agent_rl.environment import World

    registry = Path(registry)
    registry_digest = hashlib.sha256(registry.read_bytes()).hexdigest()
    tasks = {}
    for line in registry.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row['id'] in tasks or row['split'] not in ('train', 'monitor', 'final'):
            raise ValueError('duplicate task or invalid split')
        tasks[row['id']] = row
    if not tasks or not tokens.get('train') or len(set(tokens.values())) != len(tokens):
        raise ValueError('nonempty registry and distinct role credentials required')
    if any(len(token) < 32 for token in tokens.values()):
        raise ValueError('short credential')
    sessions, reset_receipts, catalog_lock = {}, {}, threading.RLock()
    boot = secrets.token_hex(16)
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @app.middleware('http')
    async def protect(request: Request, call_next):
        header = request.headers.get('authorization', '')
        role = next((r for r, t in tokens.items()
                     if hmac.compare_digest(header, 'Bearer ' + t)), None)
        if role is None:
            return JSONResponse({'detail': 'unauthorized'}, status_code=401)
        body = bytearray()
        async for chunk in request.stream():
            body.extend(chunk)
            if len(body) > 8 << 20:
                return JSONResponse({'detail': 'request_too_large'}, status_code=413)
        request._body = bytes(body)
        request.state.role = role
        return await call_next(request)

    def fields(value, required, optional=()):
        if (not isinstance(value, dict) or set(value) - set(required) - set(optional)
                or set(required) - set(value)):
            raise HTTPException(422, 'invalid_fields')

    def episode(episode_id, role):
        with catalog_lock:
            item = sessions.get(episode_id)
            if item is None or item.role != role or time.monotonic() - item.touched > ttl:
                raise HTTPException(404, 'episode_expired_or_unknown')
            item.touched = time.monotonic()
            return item

    @app.get('/v1/capabilities')
    def capabilities():
        return dict(schema='agent_environment_handoff_v1', boot_id=boot,
                    task_registry_digest=registry_digest, tracks=['customer_service'],
                    thinking_modes=['off', 'low', 'high'], code_check=code_runner is not None,
                    idempotent_reset=True,
                    code_verifier_sha256=hashlib.sha256(Path(__file__).with_name('sandbox_code.py').read_bytes()).hexdigest() if code_runner else None,
                    freeform_customer_language_qualified=False,
                    execution_profile='networkless_gvisor' if code_runner else None)

    @app.post('/v1/episodes/reset')
    async def reset(request: Request):
        body = await request.json()
        fields(body, ['task_id', 'task_registry_digest', 'seed', 'lang', 'mode', 'policy_version'],
               ['request_id'])
        request_id = body.get('request_id')
        if request_id is not None and (not isinstance(request_id,str) or not 1 <= len(request_id) <= 128):
            raise HTTPException(422, 'invalid_reset_request_id')
        if body['task_registry_digest'] != registry_digest:
            raise HTTPException(409, 'task_registry_changed')
        task = tasks.get(body['task_id'])
        if task is None or task['split'] != request.state.role:
            raise HTTPException(404, 'task_not_admitted_for_role')
        if (body['lang'] != task['lang'] or body['mode'] not in ('off', 'low', 'high')
                or body['seed'] != task.get('seed', 0)
                or not isinstance(body['policy_version'], str) or not body['policy_version']):
            raise HTTPException(422, 'task_contract_mismatch')
        with catalog_lock:
            now = time.monotonic()
            for key in list(sessions):
                if now - sessions[key].touched > ttl:
                    del sessions[key]
            for key in list(reset_receipts):
                if now - reset_receipts[key][2] > ttl:
                    del reset_receipts[key]
            reset_key = (request.state.role,request_id)
            serialized = canonical(body)
            if request_id is not None and reset_key in reset_receipts:
                previous, receipt, _ = reset_receipts[reset_key]
                if serialized != previous:
                    raise HTTPException(409, 'reset_request_id_conflict')
                if receipt['episode_id'] not in sessions:
                    raise HTTPException(409, 'reset_episode_closed')
                sessions[receipt['episode_id']].touched = now
                return receipt
            if len(sessions) >= max_sessions:
                raise HTTPException(429, 'session_capacity')
            world = World(task)
            key = secrets.token_hex(24)
            sessions[key] = Episode(world, request.state.role, body['mode'], body['policy_version'])
            receipt = dict(episode_id=key, messages=world.messages(), tools=world.tools,
                           environment_digest=registry_digest, observable_state_version=0, boot_id=boot)
            if request_id is not None:
                reset_receipts[reset_key] = (serialized,receipt,now)
            return receipt

    @app.post('/v1/episodes/{episode_id}/step')
    async def step(episode_id: str, request: Request):
        body = await request.json()
        fields(body, ['action_id', 'expected_observable_state_version', 'tool_call'])
        item = episode(episode_id, request.state.role)
        action_id = body['action_id']
        if not isinstance(action_id, str) or not 1 <= len(action_id) <= 128:
            raise HTTPException(422, 'invalid_action_id')
        serialized = canonical(body)
        with item.lock:
            if action_id in item.receipts:
                previous, receipt = item.receipts[action_id]
                if previous != serialized:
                    raise HTTPException(409, 'action_id_conflict')
                return receipt
            if item.finalized is not None or item.world.done:
                raise HTTPException(409, 'episode_closed')
            if type(body['expected_observable_state_version']) is not int or body['expected_observable_state_version'] != item.version:
                raise HTTPException(409, 'state_version_conflict')
            if len(item.receipts) >= 64:
                raise HTTPException(409, 'action_horizon')
            call = body['tool_call']
            fields(call, ['name', 'arguments'])
            if not isinstance(call['name'], str) or not isinstance(call['arguments'], dict):
                raise HTTPException(422, 'invalid_tool_call')
            # Schema failures are learner-visible failed actions. The World
            # retains its authoritative attempted-violation rules.
            response = item.world.execute(call['name'], call['arguments'])
            item.version += 1
            receipt = dict(observation=response, customer_reply=response.get('user_reply'),
                           observable_state_version=item.version, done=item.world.done,
                           error_class=response.get('error'),
                           trace_receipt=hashlib.sha256(canonical(item.world.trace[-1:]).encode()).hexdigest())
            item.receipts[action_id] = serialized, receipt
            return receipt

    @app.post('/v1/episodes/{episode_id}/finalize')
    async def finalize(episode_id: str, request: Request):
        body = await request.json()
        fields(body, ['expected_observable_state_version', 'generated_tokens', 'truncated'])
        if (type(body['generated_tokens']) is not int or not 0 <= body['generated_tokens'] <= 1000000
                or type(body['truncated']) is not bool):
            raise HTTPException(422, 'invalid_finalization')
        item = episode(episode_id, request.state.role)
        with item.lock:
            if body['expected_observable_state_version'] != item.version:
                raise HTTPException(409, 'state_version_conflict')
            payload = canonical(body)
            if item.finalized is not None:
                if item.finalized['request'] != payload:
                    raise HTTPException(409, 'finalization_conflict')
                return item.finalized['result']
            result = item.world.result(body['generated_tokens'], body['truncated'] or not item.world.done)
            item.finalized = dict(request=payload, result=result)
            return result

    @app.delete('/v1/episodes/{episode_id}')
    def delete(episode_id: str, request: Request):
        episode(episode_id, request.state.role)
        with catalog_lock:
            sessions.pop(episode_id, None)
        return {'deleted': True}

    @app.post('/v1/code/check')
    def code_check(body: dict):
        fields(body, ['source', 'gold'])
        if code_runner is None:
            raise HTTPException(503, 'code_runtime_not_admitted')
        try:
            return code_runner.check(body['source'], body['gold'])
        except (ValueError, KeyError, TypeError) as error:
            raise HTTPException(422, 'invalid_code_task') from error

    return app


def from_environment():
    tokens = json.loads(Path(os.environ['CI1_SANDBOX_TOKEN_FILE']).read_text())
    image = os.environ.get('CI1_CODE_IMAGE')
    runner = None
    if image:
        from agent_rl.sandbox_code import CodeRunner
        runner = CodeRunner(image, workers=int(os.environ.get('CI1_CODE_WORKERS', '16')))
    return create_app(os.environ['CI1_TASK_REGISTRY'], tokens, code_runner=runner)
