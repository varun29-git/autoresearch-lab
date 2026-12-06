import unittest

from spark_cpt.navital_thinking import reasoning_agent_class, thinking_request, fit_generation_budget


class ThinkingTests(unittest.TestCase):
    def test_completion_budget_retains_full_history(self):
        body={'messages': [{'role': 'user', 'content': 'original'}], 'max_tokens': 16384}
        fit_generation_budget(body, 30000, 32768)
        self.assertEqual(body['max_tokens'], 2768)
        self.assertEqual(body['messages'][0]['content'], 'original')
        with self.assertRaisesRegex(ValueError, 'maximum context length'):
            fit_generation_budget(body, 32768, 32768)

    def test_tool_reasoning_survives_the_next_turn(self):
        class Base:
            @staticmethod
            def _wire(messages):
                return [dict(role=m['role'], content=m['content'],
                             tool_calls=m.get('tool_calls', [])) for m in messages]

            def _parse(self, response, messages):
                return dict(role='assistant', content='', tool_calls=[{'name': 'lookup'}])

        agent = reasoning_agent_class(Base)()
        for field in ['reasoning', 'reasoning_content']:
            with self.subTest(field=field):
                response = {'choices': [{'message': {field: 'Need the actual account first.'}}]}
                assistant = agent._parse(response, [])
                wire = agent._wire([assistant, {'role': 'tool', 'content': '{"balance": 17}'}])
                self.assertEqual(wire[0]['reasoning'], 'Need the actual account first.')
                self.assertEqual(wire[0]['reasoning_content'], wire[0]['reasoning'])
                self.assertEqual(wire[0]['tool_calls'], [{'name': 'lookup'}])
                self.assertNotIn('reasoning', wire[1])

    def test_modes_use_template_controls_without_forcing_tools(self):
        for mode in ['high', 'low', 'off']:
            body = thinking_request({'messages': [], 'tools': ['actual'],
                                     'chat_template_kwargs': {'other': 1}}, mode)
            self.assertEqual(body['chat_template_kwargs']['enable_thinking'], mode != 'off')
            self.assertEqual(body['chat_template_kwargs']['other'], 1)
            self.assertEqual(body['tools'], ['actual'])
            self.assertNotIn('tool_choice', body)
            self.assertFalse(body['skip_special_tokens'])


if __name__ == '__main__':
    unittest.main()
