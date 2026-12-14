"""Trainer-side synchronous client; transport failures never become model rewards."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import ssl
import time
import uuid


class SandboxUnavailable(RuntimeError):
    pass


class SandboxClient:
    def __init__(self, endpoint, token, *, cafile=None, timeout=30, transport=None):
        import httpx
        if not endpoint.startswith('https://'):
            raise ValueError('authenticated TLS endpoint required')
        self.endpoint, self.token, self.timeout = endpoint.rstrip('/'), token, timeout
        self.context = ssl.create_default_context(cafile=cafile)
        limits=httpx.Limits(max_connections=32,max_keepalive_connections=32,keepalive_expiry=5.)
        # HTTPX retries connection establishment before any request body can
        # commit. Reuse TLS connections across the parallel episode workers.
        transport=transport or httpx.HTTPTransport(verify=self.context,limits=limits,retries=3,trust_env=False)
        self.http=httpx.Client(transport=transport,trust_env=False,follow_redirects=False,
            timeout=httpx.Timeout(timeout,connect=min(10.,timeout)),
            headers={'Authorization':'Bearer '+token,'Content-Type':'application/json'})
        self.transport_profile=dict(library='httpx',version=httpx.__version__,pooled_connections=32,
                                    connection_retries=3,idempotent_request_attempts=3,
                                    idempotent_resets=True)

    def request(self, method, path, body=None, *, retry_safe=False):
        import httpx
        data = None if body is None else json.dumps(body, allow_nan=False).encode()
        attempts=3 if retry_safe or method=='GET' else 1
        for attempt in range(attempts):
            try:
                response=self.http.request(method,self.endpoint+path,content=data)
                if response.status_code in (429,502,503,504) and attempt+1<attempts:
                    time.sleep(.25*2**attempt);continue
                response.raise_for_status()
                return response.json()
            except httpx.HTTPStatusError as error:
                raise SandboxUnavailable(f'environment HTTP {error.response.status_code}: {method} {path}') from None
            except (httpx.RequestError,ValueError) as error:
                if attempt+1<attempts:
                    time.sleep(.25*2**attempt);continue
                raise SandboxUnavailable(f'environment request failed: {method} {path}') from error

    def capabilities(self):
        return self.request('GET', '/v1/capabilities')

    def reset(self, task_id, registry_digest, *, lang, mode, policy_version, seed=0):
        body = dict(task_id=task_id, task_registry_digest=registry_digest, seed=seed,
                    lang=lang, mode=mode, policy_version=policy_version,
                    request_id=uuid.uuid4().hex)
        return self.request('POST', '/v1/episodes/reset', body,retry_safe=True)

    def step(self, episode_id, version, tool_call, *, action_id=None):
        # Retry the identical request after a lost response. The server checks
        # action ID before version, preventing a second backend mutation.
        body = dict(action_id=action_id or uuid.uuid4().hex,
                    expected_observable_state_version=version, tool_call=tool_call)
        return self.request('POST', f'/v1/episodes/{episode_id}/step', body,retry_safe=True)

    def finalize(self, episode_id, version, *, generated_tokens, truncated):
        return self.request('POST', f'/v1/episodes/{episode_id}/finalize',
                            dict(expected_observable_state_version=version,
                                 generated_tokens=generated_tokens, truncated=truncated),retry_safe=True)

    def close(self, episode_id):
        return self.request('DELETE', f'/v1/episodes/{episode_id}',retry_safe=True)

    def check_code(self, source, gold):
        # Code checks have no persistent environment mutation. Retry the same
        # program/tests on transient runtime failures, never alter its reward.
        for attempt in range(3):
            try:
                result = self.request('POST', '/v1/code/check', dict(source=source, gold=gold),retry_safe=True)
                if not result.get('score_valid'):
                    raise SandboxUnavailable('code outcome unavailable: ' + str(result.get('error')))
                return result
            except SandboxUnavailable:
                if attempt==2:raise
                time.sleep(2**attempt)

    def steps(self, actions, workers=32):
        """Run independent episode actions concurrently, preserving input order."""
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(lambda a: self.step(**a), actions))
