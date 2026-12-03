"""Strict native tool grammar and shared template/policy token boundaries."""
from __future__ import annotations

import json
from pathlib import Path
import re

CALL = re.compile(r'<tool_call>(.*?)</tool_call>', re.S)
ARG = re.compile(r'<arg_key>(.*?)</arg_key><arg_value>(.*?)</arg_value>', re.S)
NAME = re.compile(r'[A-Za-z0-9_.:/-]+')
ROLE = re.compile(r'<\|(System|User|Tool|Developer|Bot)\|>')
END = '<｜end▁of▁sentence｜>'
BOS = '<｜start▁of▁sentence｜>'


def strict_calls(text, schemas=None):
    """Whole-output native calls, with no duplicate keys or unparsed prose."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError('empty_action')
    matches = list(CALL.finditer(text))
    if not matches or CALL.sub('',text).strip():
        raise ValueError('unparsed_action_text')
    calls = []
    for match in matches:
        body = match.group(1)
        name = body.partition('<arg_key>')[0].strip()
        if not NAME.fullmatch(name): raise ValueError('invalid_tool_name')
        rest = body[len(body.partition('<arg_key>')[0]):]
        if ARG.sub('',rest).strip(): raise ValueError('malformed_arguments')
        args = {}
        for m in ARG.finditer(rest):
            key, value = m.group(1).strip(), m.group(2).strip()
            if not key or key in args: raise ValueError('duplicate_or_empty_argument')
            if any(t in value for t in ('<arg_', '</arg_', '<tool_call', '</tool_call', '<|', '<｜')):
                raise ValueError('forged_argument_boundary')
            tool_schema=(schemas or {}).get(name,{})
            if not isinstance(tool_schema,dict):raise ValueError('invalid_tool_schema')
            properties=tool_schema.get('properties',{})
            if not isinstance(properties,dict):raise ValueError('invalid_tool_properties')
            schema=properties.get(key,{})
            if not isinstance(schema,dict):raise ValueError('invalid_argument_schema')
            # The native template renders string values without JSON quotes.
            # Preserve code/ID strings even when they contain only digits.
            if schema.get('type')=='string' and not value.startswith('"'):
                args[key]=value
                continue
            try: args[key] = json.loads(value, parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
            except json.JSONDecodeError: args[key] = value
        calls.append({'name':name,'arguments':args})
    return calls


def assistant_call(name, args):
    return {'role':'assistant','content':'','tool_calls':[
        {'type':'function','function':{'name':name,'arguments':args}}]}


ACTION_POLICY = ('Tool calls may be accompanied by brief explanatory prose. '
                 'Prose alone never performs an operation. Never claim that an '
                 'operation succeeded without its authoritative tool result. '
                 'All verification, confirmation, tool-schema and write-safety rules still apply.')


def action_messages(messages, allow_commentary=False):
    import copy
    messages=copy.deepcopy(messages)
    if allow_commentary:
        if not messages or messages[0]['role']!='system':
            raise ValueError('agent action policy requires its system message')
        messages[0]['content']+='\n\n'+ACTION_POLICY
    return messages


def action_calls(text, schemas=None, *, allow_commentary=False):
    """Optional native assistant prose, retaining strict complete tool blocks.

    Unmatched markup is never ignored. The gateway still independently checks
    registered tool names, argument schemas and authorization/state transitions.
    """
    if not allow_commentary:return strict_calls(text,schemas)
    blocks=list(CALL.finditer(text))
    outside=CALL.sub('',text).strip()
    if not blocks or len(outside)>2048 or any(marker in outside for marker in
            ('<tool','</tool','<arg','</arg','<|','<｜','<think>','</think>')):
        raise ValueError('unparsed_action_text')
    return strict_calls(''.join(block.group(0) for block in blocks),schemas)


class Template:
    def __init__(self, template, tokenizer):
        from jinja2.sandbox import ImmutableSandboxedEnvironment
        from tokenizers import Tokenizer
        environment = ImmutableSandboxedEnvironment(trim_blocks=True,lstrip_blocks=True)
        environment.filters['tojson'] = lambda value, **kwargs: json.dumps(value, ensure_ascii=False, **kwargs)
        self.template = environment.from_string(Path(template).read_text())
        self.tok = Tokenizer.from_file(str(tokenizer))
        self.specials={t['content'] for t in json.loads(Path(tokenizer).read_text())['added_tokens']}

    def forged(self,value):
        if isinstance(value,str):return any(t in value for t in self.specials)
        if isinstance(value,dict):return any(self.forged(v) for v in value.values())
        if isinstance(value,list):return any(self.forged(v) for v in value)
        return False

    def text(self, messages, tools, generation=False, mode='off'):
        if mode not in ('off','low','high'):raise ValueError('unknown thinking mode')
        def fail(message): raise ValueError(message)
        return self.template.render(messages=messages, tools=tools or None, enable_thinking=mode!='off',
                                    reasoning_effort=mode if mode!='off' else 'low',
                                    add_generation_prompt=generation, raise_exception=fail)

    def prompt(self, messages, tools, mode='off'):
        text = self.text(messages, tools, True, mode)
        if not text.endswith('</think>' if mode=='off' else '<think>'): raise ValueError('generation_prompt_mismatch')
        return self.tok.encode(text,add_special_tokens=False).ids

    def render(self, messages, tools):
        """All assistant spans, excluding injected user/tool observations."""
        if self.forged(messages) or self.forged(tools):raise ValueError('special_token_in_source_text')
        full = self.text(messages, tools)
        encoding = self.tok.encode(full,add_special_tokens=False)
        starts = {}; ends = {}
        for i,(lo,hi) in enumerate(encoding.offsets):
            starts.setdefault(lo,i); ends[hi]=i+1
        spans = []
        for i,m in enumerate(messages):
            if m['role']!='assistant': continue
            prefix = self.text(messages[:i], tools, True)
            upto = self.text(messages[:i+1], tools)
            if not upto.startswith(prefix) or not full.startswith(upto):
                raise ValueError('assistant_prefix_mismatch')
            if len(prefix) not in starts or len(upto) not in ends:
                raise ValueError('assistant_span_not_on_boundary')
            spans.append([starts[len(prefix)],ends[len(upto)]])
        return dict(ids=encoding.ids,loss_spans=spans,mode='off',
                    think_tokens=0,answer_tokens=sum(hi-lo for lo,hi in spans))


def decode_conversation(row, tok):
    """Read original native off-mode rows without changing their training tokens."""
    if row['mode']!='off': raise ValueError('reasoning_mode_not_selected')
    text = tok.decode(row['ids'],skip_special_tokens=False)
    marks = list(ROLE.finditer(text))
    if not marks: raise ValueError('missing_roles')
    tools = []
    messages = []
    for i,mark in enumerate(marks):
        role = {'bot':'assistant','developer':'system'}.get(mark.group(1).lower(),mark.group(1).lower())
        body = text[mark.end():marks[i+1].start() if i+1<len(marks) else len(text)]
        body = body.replace(BOS,'').replace(END,'').strip()
        if role=='system':
            block = re.search(r'<tools>(.*?)</tools>',body,re.S)
            if block:
                tools.extend({'type':'function','function':json.loads(l)}
                             for l in block.group(1).splitlines() if l.strip())
                body = body[:block.start()] + body[block.end():]
                body = re.sub(r'## Tools\s*You have access to the following functions:\s*','',body)
            messages.append({'role':role,'content':body})
        elif role=='assistant':
            if not body.startswith('</think>'): raise ValueError('off_boundary_mismatch')
            body=body[len('</think>'):]
            blocks=list(CALL.finditer(body))
            m={'role':role,'content':CALL.sub('',body).strip()}
            if blocks:
                calls=strict_calls(''.join(x.group(0) for x in blocks),
                                   {t['function']['name']:t['function'].get('parameters',{}) for t in tools})
                m['tool_calls']=[assistant_call(c['name'],c['arguments'])['tool_calls'][0] for c in calls]
            messages.append(m)
        elif role=='tool':
            blocks=re.findall(r'<tool_response>(.*?)</tool_response>',body,re.S)
            if not blocks: raise ValueError('missing_tool_result_boundary')
            messages.extend({'role':'tool','content':b.strip()} for b in blocks)
        else:
            messages.append({'role':role,'content':body})
    return messages,tools
