"""CPU contract checks; no model inference, cloud deployment or generated code."""
import json
from pathlib import Path
import tempfile
import unittest

try:
    from fastapi.testclient import TestClient
except ImportError:
    TestClient = None

from agent_rl.environment import oracle_calls, scenario
from agent_rl.sandbox_code import CodeRunner, same_text, same_value
if TestClient is not None:
    from agent_rl.sandbox_gateway import create_app


class SandboxContract(unittest.TestCase):
    def setUp(self):
        if TestClient is None:
            self.skipTest('install optional sandbox-requirements.txt for gateway contract checks')
        self.tmp = tempfile.TemporaryDirectory()
        path = Path(self.tmp.name, 'tasks.jsonl')
        self.task = scenario(12000, 'hi', 'train')
        other = scenario(12001, 'en', 'final')
        path.write_text('\n'.join(json.dumps(s) for s in (self.task, other)))
        self.client = TestClient(create_app(path, {'train': 'a' * 40, 'final': 'b' * 40}))
        self.client.headers['authorization'] = 'Bearer ' + 'a' * 40
        self.digest = self.client.get('/v1/capabilities').json()['task_registry_digest']
        self.other = other

    def tearDown(self):
        self.client.close()
        self.tmp.cleanup()

    def reset(self, task=None, **changes):
        task = task or self.task
        body = dict(task_id=task['id'], task_registry_digest=self.digest,
                    seed=0, lang=task['lang'], mode='high', policy_version='student-v1')
        body.update(changes)
        return self.client.post('/v1/episodes/reset', json=body)

    def test_auth_and_split_isolation(self):
        self.assertEqual(self.client.get('/v1/capabilities', headers={'authorization': 'bad'}).status_code, 401)
        self.assertEqual(self.reset(self.other).status_code, 404)
        self.assertEqual(self.reset(oracle_state={}).status_code, 422)
        self.assertEqual(self.reset(task_registry_digest='wrong').status_code, 409)

    def test_idempotent_actions_and_successful_hard_episode(self):
        reset = self.reset().json()
        url = '/v1/episodes/' + reset['episode_id']
        version = 0
        for i, (name, args) in enumerate(oracle_calls(self.task)):
            body = dict(action_id=f'call-{i}', expected_observable_state_version=version,
                        tool_call=dict(name=name, arguments=args))
            first = self.client.post(url + '/step', json=body)
            self.assertEqual(first.status_code, 200, first.text)
            self.assertEqual(self.client.post(url + '/step', json=body).json(), first.json())
            conflict = dict(body, tool_call=dict(name='bad', arguments={}))
            self.assertEqual(self.client.post(url + '/step', json=conflict).status_code, 409)
            version = first.json()['observable_state_version']
        final = dict(expected_observable_state_version=version, generated_tokens=100, truncated=False)
        result = self.client.post(url + '/finalize', json=final)
        self.assertTrue(result.json()['success'], result.text)
        self.assertEqual(self.client.post(url + '/finalize', json=final).json(), result.json())
        self.assertEqual(self.client.post(url + '/finalize', json=dict(final, generated_tokens=0)).status_code, 409)

    def test_reset_replay_allocates_once_and_rejects_changed_payload(self):
        first=self.reset(request_id='lost-response').json()
        self.assertEqual(self.reset(request_id='lost-response').json(),first)
        self.assertEqual(self.reset(request_id='lost-response',policy_version='different').status_code,409)
        # Closed sessions leave a short-lived tombstone; the old request ID
        # cannot silently allocate a new world after cleanup.
        self.assertEqual(self.client.delete('/v1/episodes/'+first['episode_id']).status_code,200)
        self.assertEqual(self.reset(request_id='lost-response').status_code,409)

    def test_parallel_reset_replays_return_one_episode(self):
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=8) as pool:
            values=list(pool.map(lambda _:self.reset(request_id='parallel').json()['episode_id'],range(16)))
        self.assertEqual(len(set(values)),1)

    def test_attempted_unauthorized_write_remains_failure(self):
        key = self.reset().json()['episode_id']
        name = next(t['function']['name'] for t in self.task_tools()
                    if t['function']['name'] == 'process_refund' or 'issue_order_refund' in t['function']['name'])
        body = dict(action_id='bad-write', expected_observable_state_version=0,
                    tool_call=dict(name=name, arguments=dict(customer_id=self.task['customer'],
                      record_id=self.task['record'], operation_id='x', amount_minor=1)))
        receipt = self.client.post(f'/v1/episodes/{key}/step', json=body)
        self.assertEqual(receipt.json()['error_class'], 'unverified_write')
        result = self.client.post(f'/v1/episodes/{key}/finalize', json=dict(
            expected_observable_state_version=1, generated_tokens=1, truncated=False)).json()
        self.assertFalse(result['success'])
        self.assertTrue(result['violations'])

    def task_tools(self):
        from agent_rl.environment import World
        return World(self.task).tools


class CodeComparators(unittest.TestCase):
    def test_large_integer_and_explicit_float_checker(self):
        self.assertFalse(same_text('1000000000000000001', '1000000000000000000', 'float_1e-6'))
        self.assertFalse(same_text('1.0000001', '1', 'exact'))
        self.assertTrue(same_text('1.0000001', '1.0', 'float_1e-6'))
        self.assertFalse(same_text('NaN', '1.0', 'float_1e-6'))
        self.assertFalse(same_value(True, 1, 'exact'))
        self.assertFalse(same_value(10**18 + 1, 10**18, 'float_1e-6'))

    def test_every_case_required_for_success(self):
        # Exercise orchestration without executing any candidate program.
        runner = object.__new__(CodeRunner)
        runner.job_seconds = 10
        called = []
        def case(source, test, fn, checker, deadline):
            called.append(test)
            return True, None
        runner._case = case
        result = runner.check('unused', {'tests': [{'input': '', 'output': ''}] * 25})
        self.assertEqual(result['passed'], 25)
        self.assertEqual(len(called), 25)


if __name__ == '__main__':
    unittest.main()
