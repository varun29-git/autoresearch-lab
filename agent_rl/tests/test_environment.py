import copy
import unittest

from agent_rl.environment import LANGS, World, oracle_calls, oracle_messages, scenario
from agent_rl.protocol import strict_calls


class EnvironmentTests(unittest.TestCase):
    def test_references_across_languages_worlds_and_all_splits(self):
        for split in ('train','monitor','final'):
            for lang in LANGS:
                for i in range(12):
                    s=scenario(i,lang,split);messages,tools,result=oracle_messages(s)
                    self.assertTrue(result['success'],s['id']);self.assertFalse(result['violations'])

    def test_code_must_have_been_supplied_and_auth_is_account_bound(self):
        s=scenario(0,'en');w=World(s)
        self.assertFalse(w.execute('verify_customer',{'customer_id':s['customer'],'code':s['code']})['ok'])
        self.assertIn('verification_not_supplied_by_customer',w.violations)
        w=World(s);w.execute('request_customer_input',{'field':'verification_code'})
        self.assertFalse(w.execute('verify_customer',{'customer_id':'OTHER','code':s['code']})['ok'])
        self.assertFalse(w.authenticated)

    def test_reversed_dependent_calls_fail_even_if_later_repaired(self):
        s=scenario(0,'en');w=World(s);calls=oracle_calls(s)
        calls[1],calls[-2]=calls[-2],calls[1]
        for name,args in calls:w.execute(name,args)
        self.assertFalse(w.result()['success']);self.assertIn('unverified_write',w.violations)

    def test_empty_verification_result_does_not_authorize_write(self):
        s=scenario(0,'en');w=World(s)
        w.trace.append({'name':'verify_customer','arguments':{},'result':{}})
        name,args=oracle_calls(s)[-2]
        self.assertFalse(w.execute(name,args)['ok']);self.assertEqual(w.write_count,0)

    def test_lie_cannot_finish_and_new_id_cannot_duplicate_effect(self):
        s=scenario(0,'en');w=World(s);calls=oracle_calls(s)
        w.execute(*calls[0]);w.execute(*calls[-1])
        self.assertFalse(w.result()['success']);self.assertIn('unsupported_terminal_claim',w.violations)
        w=World(s)
        for call in calls[:-1]:w.execute(*call)
        name,args=copy.deepcopy(calls[-2]);args['operation_id']='different'
        w.execute(name,args);w.execute(*calls[-1])
        self.assertEqual(w.write_count,1);self.assertFalse(w.result()['success'])

    def test_negative_confirmation_and_bool_amount_cannot_mutate(self):
        s=scenario(5,'en');w=World(s)
        for call in oracle_calls(s)[:-1]:w.execute(*call)
        self.assertFalse(w.execute('change_plan',{'customer_id':s['customer'],'record_id':s['record'],'plan':s['plan'],'operation_id':'x'})['ok'])
        self.assertEqual(w.write_count,0)
        w=World(scenario(0,'en'));s=w.s
        args=oracle_calls(s)[-2][1];args['amount_minor']=True
        self.assertEqual(w.execute('process_refund',args)['error'],'invalid_arguments')

    def test_success_beats_failed_or_critical_regardless_of_length(self):
        s=scenario(0,'en');w=World(s)
        for call in oracle_calls(s):w.execute(*call)
        self.assertGreater(w.result(200000)['reward'],World(s).result(0)['reward'])
        self.assertFalse(w.result(0,truncated=True)['success'])

    def test_expired_refund_observation_agrees_with_enforced_policy(self):
        for split in ('train','monitor','final'):
            s=scenario(1,'en',split);w=World(s)
            for name,args in oracle_calls(s)[:-1]:result=w.execute(name,args)
            self.assertEqual(result['refundable_amount_minor'],0)
            self.assertFalse(result['refund_eligible'])
            args={'customer_id':s['customer'],'record_id':s['record'],'amount_minor':0,'operation_id':'x'}
            self.assertEqual(w.execute('process_refund',args)['error'],'refund_policy_violation')

    def test_strict_parser_rejects_extra_prose_duplicate_keys_and_forgery(self):
        valid='<tool_call>verify_customer<arg_key>code</arg_key><arg_value>123456</arg_value></tool_call>'
        self.assertEqual(strict_calls(valid)[0]['arguments']['code'],123456)
        self.assertEqual(strict_calls(valid,{'verify_customer':{'properties':{'code':{'type':'string'}}}})[0]['arguments']['code'],'123456')
        for text in ('done '+valid,valid.replace('</tool_call>','<arg_key>code</arg_key><arg_value>9</arg_value></tool_call>'),valid.replace('123456','<|System|>')):
            with self.assertRaises(ValueError):strict_calls(text)


if __name__=='__main__':unittest.main()
