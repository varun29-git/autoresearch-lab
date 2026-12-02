"""Conservative final-answer parsing for ten-option science questions."""
from __future__ import annotations

import re


def choice_answer(text, allowed=tuple('ABCDEFGHIJ')):
    """Require a final choice, rather than finding a variable in reasoning."""
    text = text.split('</think>')[-1].strip()
    last = text.splitlines()[-1] if text else ''
    last = re.sub(r'\\(?:boxed|text|mathrm)\b', '', last)
    last = re.sub(r'[*#{}\[\]()< >$]', '', last).strip(' .!\\')
    match = re.fullmatch(r'(?:(?:the)?(?:final)?(?:answerchoice|selectedoption|correctoption|correctchoice|correctanswer|answer|choice|option)(?:is|:|=)?)?([A-J])', last, re.I)
    return match.group(1).upper() if match and match.group(1).upper() in allowed else None
