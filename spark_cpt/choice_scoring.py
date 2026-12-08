"""Conservative final-answer parsing for ten-option science questions."""
from __future__ import annotations

import re

# "Answer" / "final answer" in hi, mr, bn, ta, te, kn, gu, written without spaces.
NATIVE_LABEL = ('(?:अंतिम|চূড়ান্ত|இறுதி|తుది|ಅಂತಿಮ|અંતિમ)?'
                '(?:उत्तरः|उत्तर|উত্তর|விடை|பதில்|సమాధానం|జవాబు|ಉತ್ತರ|જવાબ|ઉત્તર)')


def choice_answer(text, allowed=tuple('ABCDEFGHIJ')):
    """Require a final choice, rather than finding a variable in reasoning."""
    text = text.split('</think>')[-1].strip()
    last = text.splitlines()[-1] if text else ''
    # A boxed single letter is an explicit final choice even when the line
    # continues with a native-language sentence after the box.
    boxed = re.search(r'\\boxed\{\s*([A-J])\s*\}', last, re.I)
    if boxed and boxed.group(1).upper() in allowed:
        return boxed.group(1).upper()
    last = re.sub(r'\\(?:boxed|text|mathrm)\b', '', last)
    last = re.sub(r'[*#{}\[\]()< >$]', '', last).strip(' .!\\।॥')
    label = ('(?:(?:the)?(?:final)?(?:answerchoice|selectedoption|correctoption|correctchoice|correctanswer|answer|choice|option)'
             '|' + NATIVE_LABEL + ')')
    match = re.fullmatch(r'(?:.*?' + label + r'(?:is|:|=)?\s*)?([A-J])', last, re.I)
    return match.group(1).upper() if match and match.group(1).upper() in allowed else None
