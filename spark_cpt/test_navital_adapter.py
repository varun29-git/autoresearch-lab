import unittest
from unittest.mock import patch

from spark_cpt.navital_adapter import CorrectedAgent,schema_problem,submission_schema


def response(name,args):
    import json
    return dict(choices=[dict(finish_reason='stop',message=dict(role='assistant',
        content=json.dumps(dict(name=name,arguments=args))))])


class NavitalAdapterTests(unittest.TestCase):
    def test_empty_and_invented_status_submissions_are_rejected(self):
        schema=submission_schema('upi')
        self.assertIsNotNone(schema_problem({'status':'plan','answer':{}},schema))
        self.assertIsNotNone(schema_problem({'status':'cannot_pay','answer':{'action':'cannot_pay'}},schema))
        self.assertIsNone(schema_problem({'status':'plan','answer':{'action':'cannot_pay','reason':'insufficient_balance'}},schema))

    def test_actual_effect_is_executed_and_terminal_is_not_a_world_action(self):
        observation=dict(prompt='Complete the simulated job.',tools=[dict(type='function',
            function=dict(name='lookup',parameters={'type':'object'}))])
        agent=CorrectedAgent('http://unused','test','form')
        calls=[];requests=[]
        replies=iter([response('lookup',{}),response('submit_final',{'submission':{'status':'plan','answer':{'ok':True}}})])
        def fake(base,body):requests.append(body.copy());return next(replies)
        class HiddenTask:
            def __getattribute__(self,name):raise AssertionError('hidden task was read')
        with patch('spark_cpt.navital_adapter.post',side_effect=fake):
            result=agent.solve(observation,lambda n,a:calls.append((n,a)) or {'value':42},HiddenTask())
        self.assertEqual(result,{'status':'plan','answer':{'ok':True}})
        self.assertEqual(calls,[('lookup',{})])
        def names(request):
            return [x['properties']['name']['enum'][0] for x in
                request['response_format']['json_schema']['schema']['anyOf']]
        self.assertNotIn('tools',requests[0])
        self.assertEqual(names(requests[0]),['lookup'])
        self.assertIn('submit_final',names(requests[1]))
        self.assertEqual(requests[1]['messages'][2]['role'],'assistant')
        self.assertEqual(requests[1]['messages'][3]['role'],'user')
        self.assertIn('Observation from lookup',requests[1]['messages'][3]['content'])

    def test_unchanged_result_guard_preserves_original_observations(self):
        observation=dict(prompt='Complete the job.',tools=[dict(type='function',
            function=dict(name='lookup',parameters={'type':'object'}))])
        agent=CorrectedAgent('http://unused','test','form')
        requests=[];replies=iter([response('lookup',{})]*3+[
            response('submit_final',{'submission':{'status':'plan','answer':{'value':42}}})])
        def fake(base,body):requests.append(body.copy());return next(replies)
        with patch('spark_cpt.navital_adapter.post',side_effect=fake):
            result=agent.solve(observation,lambda n,a:{'value':42})
        self.assertTrue(agent.meta['loop_guard'])
        self.assertEqual(result['answer'],{'value':42})
        branches=requests[-1]['response_format']['json_schema']['schema']['anyOf']
        self.assertEqual([x['properties']['name']['enum'][0] for x in branches],['submit_final'])

    def test_support_status_and_decision_remain_separate(self):
        schema=submission_schema('support')
        self.assertIsNone(schema_problem(dict(status='plan',actions=[],decision='refuse_privacy',
            reason='not_owner',reply='Cannot share another customer address.'),schema))
        self.assertIsNotNone(schema_problem(dict(status='refuse_privacy',actions=[],decision='refuse_privacy',
            reason='not_owner',reply='Cannot share another customer address.'),schema))

    def test_failed_requests_are_preserved_without_hidden_retries(self):
        observation=dict(prompt='Complete the job.',tools=[dict(type='function',
            function=dict(name='lookup',parameters={'type':'object'}))])
        agent=CorrectedAgent('http://unused','test','form')
        with patch('spark_cpt.navital_adapter.post',side_effect=RuntimeError('HTTP 400 context exceeded')) as send:
            with self.assertRaises(RuntimeError):agent.solve(observation,lambda *_:None)
        self.assertEqual(send.call_count,1)
        self.assertEqual(len(agent.wire),1)
        self.assertIn('HTTP 400',agent.wire[0]['error'])
        self.assertEqual(agent.wire[0]['request']['response_format']['type'],'json_schema')


if __name__=='__main__':unittest.main()
