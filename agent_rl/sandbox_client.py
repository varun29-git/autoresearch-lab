"""Trainer-side synchronous client; transport failures never become model rewards."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import ssl
import urllib.error
import urllib.request
import uuid


class SandboxUnavailable(RuntimeError):
    pass


class SandboxClient:
    def __init__(self, endpoint, token, *, cafile=None, timeout=30):
        if not endpoint.startswith('https://'):
            raise ValueError('authenticated TLS endpoint required')
        self.endpoint, self.token, self.timeout = endpoint.rstrip('/'), token, timeout
        self.context = ssl.create_default_context(cafile=cafile)

    def request(self, method, path, body=None):
        data = None if body is None else json.dumps(body, allow_nan=False).encode()
        request = urllib.request.Request(self.endpoint + path, data=data, method=method,
                                        headers={'Authorization': 'Bearer ' + self.token,
                                                 'Content-Type': 'application/json'})
        try:
            with urllib.request.urlopen(request, context=self.context, timeout=self.timeout) as response:
                return json.load(response)
        except (urllib.error.URLError, TimeoutError, ValueError) as error:
            raise SandboxUnavailable(f'environment request failed: {method} {path}') from error

    def capabilities(self):
        return self.request('GET', '/v1/capabilities')

    def reset(self, task_id, registry_digest, *, lang, mode, policy_version, seed=0):
        body = dict(task_id=task_id, task_registry_digest=registry_digest, seed=seed,
                    lang=lang, mode=mode, policy_version=policy_version)
        return self.request('POST', '/v1/episodes/reset', body)

    def step(self, episode_id, version, tool_call, *, action_id=None):
        # Retry the identical request after a lost response. The server checks
        # action ID before version, preventing a second backend mutation.
        body = dict(action_id=action_id or uuid.uuid4().hex,
                    expected_observable_state_version=version, tool_call=tool_call)
        for attempt in range(2):
            try:
                return self.request('POST', f'/v1/episodes/{episode_id}/step', body)
            except SandboxUnavailable:
                if attempt:
                    raise

    def finalize(self, episode_id, version, *, generated_tokens, truncated):
        return self.request('POST', f'/v1/episodes/{episode_id}/finalize',
                            dict(expected_observable_state_version=version,
                                 generated_tokens=generated_tokens, truncated=truncated))

    def close(self, episode_id):
        return self.request('DELETE', f'/v1/episodes/{episode_id}')

    def check_code(self, source, gold):
        result = self.request('POST', '/v1/code/check', dict(source=source, gold=gold))
        if not result.get('score_valid'):
            raise SandboxUnavailable('code outcome unavailable: ' + str(result.get('error')))
        return result

    def steps(self, actions, workers=32):
        """Run independent episode actions concurrently, preserving input order."""
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(lambda a: self.step(**a), actions))
