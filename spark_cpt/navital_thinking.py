"""Native Navital tool harness with explicit thinking and retained history.

Task selection, tool execution, repair policy and graders stay upstream-owned.
There is no forced tool selection or answer supplied by this adapter.
"""
from __future__ import annotations


def thinking_request(body, mode):
    if mode not in ('high', 'low', 'off'):
        raise ValueError('thinking must be high, low or off')
    kwargs = dict(body.get('chat_template_kwargs') or {})
    kwargs.update(enable_thinking=mode != 'off')
    if mode != 'off':
        kwargs['reasoning_effort'] = mode
    body['chat_template_kwargs'] = kwargs
    # Spark's tool tags must survive token decoding for the native parser.
    body['skip_special_tokens'] = False
    return body


def fit_generation_budget(body, prompt_tokens, context_length):
    """Fit the requested completion into context without dropping history."""
    remaining = context_length - prompt_tokens
    if remaining < 1:
        raise ValueError('maximum context length exhausted by prompt history')
    body['max_tokens'] = min(body['max_tokens'], remaining)
    return body


def reasoning_agent_class(base):
    """Keep generated reasoning attached to the actual assistant tool turn."""
    class ReasoningAgent(base):
        @staticmethod
        def _wire(messages):
            wire = base._wire(messages)
            for original, target in zip(messages, wire):
                if original['role'] == 'assistant':
                    reasoning = original.get('reasoning_content')
                    if reasoning is not None:
                        target['reasoning_content'] = reasoning
                        # vLLM 0.32 uses `reasoning`; older renderers used
                        # `reasoning_content`. Both carry the same saved text.
                        target['reasoning'] = reasoning
            return wire

        def _parse(self, response, messages):
            result = super()._parse(response, messages)
            original = response['choices'][0]['message']
            reasoning = original.get('reasoning')
            if reasoning is None:
                reasoning = original.get('reasoning_content')
            if reasoning is not None:
                result['reasoning_content'] = reasoning
            return result

    return ReasoningAgent
