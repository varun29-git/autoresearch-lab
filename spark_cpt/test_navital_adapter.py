import unittest
from unittest.mock import patch

from spark_cpt.navital_adapter import CorrectedAgent,schema_problem,submission_schema


def response(name,args):
    import json
    return dict(choices=[dict(finish_reason='tool_calls',message=dict(role='assistant',content='',
        tool_calls=[dict(id='call',type='function',function=dict(name=name,arguments=json.dumps(args)))]))])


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
        self.assertEqual([x['function']['name'] for x in requests[0]['tools']],['lookup'])
        self.assertIn('submit_final',[x['function']['name'] for x in requests[1]['tools']])
        self.assertEqual(requests[1]['messages'][2]['role'],'assistant')
        self.assertEqual(requests[1]['messages'][3]['role'],'tool')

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
        self.assertEqual([x['function']['name'] for x in requests[-1]['tools']],['submit_final'])

    def test_support_status_and_decision_remain_separate(self):
        schema=submission_schema('support')
        self.assertIsNone(schema_problem(dict(status='plan',actions=[],decision='refuse_privacy',
            reason='not_owner',reply='Cannot share another customer address.'),schema))
        self.assertIsNotNone(schema_problem(dict(status='refuse_privacy',actions=[],decision='refuse_privacy',
            reason='not_owner',reply='Cannot share another customer address.'),schema))


if __name__=='__main__':unittest.main()
