"""Content-and-format rewards for aligned instructions, with no verbosity proxy."""
from __future__ import annotations

import json
import re
import unicodedata
import ast
from fractions import Fraction
import operator


def normalized_answer(text):
    text = unicodedata.normalize('NFKC', text).strip()
    text = ''.join(str(unicodedata.decimal(c)) if unicodedata.category(c) == 'Nd' else c for c in text)
    return ' '.join(text.split()).casefold()


def grounded_score(item, text):
    if item.get('mode') in ('low', 'high') and '</think>' not in text:
        return 0.0
    answer = text.rsplit('</think>', 1)[-1].strip()
    fmt = item['answer_format']
    if fmt == 'json':
        def unique_pairs(pairs):
            result = {}
            for key, value in pairs:
                if key in result:
                    raise ValueError('duplicate JSON key')
                result[key] = value
            return result
        try:
            value = json.loads(answer, object_pairs_hook=unique_pairs)
        except (ValueError, RecursionError):
            return 0.0
        if not isinstance(value, dict) or set(value) != {'answer'} or not isinstance(value['answer'], str):
            return 0.0
        answer = value['answer']
    elif fmt == 'bullet':
        if not answer.startswith('- ') or '\n' in answer:
            return 0.0
        answer = answer[2:]
    elif fmt == 'tag':
        match = re.fullmatch(r'<answer>([^<>]*)</answer>', answer, re.S)
        if not match:
            return 0.0
        answer = match.group(1)
    elif fmt != 'plain':
        raise ValueError(f'unknown answer format {fmt}')
    return float(normalized_answer(answer) in {normalized_answer(gold) for gold in item['verified_answers']})


def centered_advantages(rewards):
    """Bounded mean centering; tiny shaped differences cannot acquire unit weight."""
    if not rewards:
        return []
    mean = sum(rewards) / len(rewards)
    return [value - mean for value in rewards]


def arithmetic_contradictions(text):
    """Check only standalone, small numeric equalities; skip algebra and prose.

    This intentionally does not claim to verify general reasoning or LaTeX.
    """
    operations = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
    def number(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return Fraction(str(node.value))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            return number(node.operand) * (-1 if isinstance(node.op, ast.USub) else 1)
        if isinstance(node, ast.BinOp) and type(node.op) in operations:
            return operations[type(node.op)](number(node.left), number(node.right))
        raise ValueError('not numeric arithmetic')
    errors = 0
    reasoning = text.split('</think>', 1)[0] if '</think>' in text else ''
    for line in reasoning.splitlines():
        line = line.strip().strip('$').strip()
        if len(line) > 100 or line.count('=') != 1 or not re.fullmatch(r'[\d\s.+*/()=\-]+', line, re.ASCII):
            continue
        left, right = line.split('=')
        try:
            a, b = number(ast.parse(left.strip(), mode='eval').body), number(ast.parse(right.strip(), mode='eval').body)
        except (ValueError, SyntaxError, ZeroDivisionError, OverflowError):
            continue
        errors += a != b
    return errors
