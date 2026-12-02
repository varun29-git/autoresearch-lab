"""Transport failures must not replay resets or turn into model rewards."""
import json
import unittest
from unittest.mock import patch

import httpx
from agent_rl.sandbox_client import SandboxClient, SandboxUnavailable


class ClientRecovery(unittest.TestCase):
    def client(self, handler):
        client=SandboxClient('https://sandbox.invalid','a'*40,transport=httpx.MockTransport(handler))
        self.addCleanup(client.http.close)
        return client

    @patch('agent_rl.sandbox_client.time.sleep')
    def test_connection_failure_recovers_for_capabilities(self,_):
        calls=[]
        def handler(request):
            calls.append(request)
            if len(calls)==1:raise httpx.ConnectTimeout('temporary',request=request)
            return httpx.Response(200,json={'task_registry_digest':'abc'})
        self.assertEqual(self.client(handler).capabilities()['task_registry_digest'],'abc')
        self.assertEqual(len(calls),2)

    @patch('agent_rl.sandbox_client.time.sleep')
    def test_lost_finalization_response_replays_identical_body(self,_):
        bodies=[]
        def handler(request):
            bodies.append(request.content)
            if len(bodies)==1:raise httpx.ReadTimeout('lost response',request=request)
            return httpx.Response(200,json={'success':True})
        result=self.client(handler).finalize('episode',3,generated_tokens=12,truncated=False)
        self.assertTrue(result['success']);self.assertEqual(bodies[0],bodies[1])

    def test_uncertain_reset_is_not_replayed(self):
        calls=[]
        def handler(request):
            calls.append(request)
            raise httpx.ReadTimeout('uncertain allocation',request=request)
        with self.assertRaises(SandboxUnavailable):
            self.client(handler).reset('task','digest',lang='en',mode='off',policy_version='v')
        self.assertEqual(len(calls),1)

    @patch('agent_rl.sandbox_client.time.sleep')
    def test_busy_step_keeps_action_id_and_version(self,_):
        bodies=[]
        def handler(request):
            bodies.append(json.loads(request.content))
            return httpx.Response(503 if len(bodies)==1 else 200,json={'observable_state_version':3})
        self.client(handler).step('episode',2,{'name':'read','arguments':{}})
        self.assertEqual(bodies[0],bodies[1]);self.assertTrue(bodies[0]['action_id'])

    def test_authorization_failure_is_not_retried(self):
        calls=[]
        def handler(request):
            calls.append(request);return httpx.Response(401,json={'detail':'unauthorized'})
        with self.assertRaisesRegex(SandboxUnavailable,'HTTP 401'):
            self.client(handler).capabilities()
        self.assertEqual(len(calls),1)


if __name__=='__main__':unittest.main()
