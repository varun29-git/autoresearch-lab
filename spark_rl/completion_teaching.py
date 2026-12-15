"""Select complete, concise demonstrations without fabricating reasoning."""
from __future__ import annotations

import ast
import hashlib


def completion_profile(row, *, think_close_id, max_length=8192,
                       max_thinking=1536, max_answer=3072):
    ids=row.get('ids') or []
    spans=row.get('loss_spans') or []
    if not ids or len(ids)>max_length or ids[0]!=0 or ids[-1]!=1 or 5 in ids:
        raise ValueError('incomplete or incompatible whole conversation')
    if row.get('mode') not in ('off','low','high') or not spans:
        raise ValueError('missing mode or assistant spans')
    previous=0;targets=0;thinking=0;answers=0
    for lo,hi in spans:
        if not previous<=lo<hi<=len(ids) or lo==0 or ids[hi-1]!=1:
            raise ValueError('assistant span must be ordered, complete, and include EOS')
        response=ids[lo:hi];previous=hi
        if row['mode']=='off':
            if think_close_id in response:
                raise ValueError('thinking delimiter inside off-mode target')
            nt=0;na=len(response)
        else:
            if response.count(think_close_id)!=1:
                raise ValueError('thinking target must close exactly once')
            cut=response.index(think_close_id)+1;nt=cut;na=len(response)-cut
            if nt<8:raise ValueError('empty or fabricated reasoning target')
        if nt>max_thinking or na>max_answer or na<2:
            raise ValueError('target is not a concise complete demonstration')
        targets+=hi-lo;thinking+=nt;answers+=na
    return dict(targets=targets,thinking_targets=thinking,answer_targets=answers,
                assistant_turns=len(spans),all_assistant_eos_scored=True)


def verified_python_reference(item):
    reference=item.get('reference')
    receipt=item.get('reference_verification') or {}
    if item.get('check')!='code' or not isinstance(reference,str):
        raise ValueError('code and a textual reference required')
    if not receipt.get('total') or receipt.get('passed')!=receipt['total']:
        raise ValueError('full reference suite did not pass')
    if hashlib.sha256(reference.encode()).hexdigest()!=receipt.get('reference_sha256'):
        raise ValueError('reference changed after execution')
    if not receipt.get('suite_sha256'):
        raise ValueError('reference lacks suite binding')
    ast.parse(reference)
    return reference


def recover_single_user_turn(row, tokenizer, render_prompt):
    """Recover a code prompt only when it exactly roundtrips its real template.

    This rejects lost system instructions, tool histories, partial packed
    records and ambiguous role boundaries before making an answer-only view.
    """
    ids=row['ids'];spans=row['loss_spans']
    user=tokenizer.token_to_id('<|User|>');bot=tokenizer.token_to_id('<|Bot|>')
    if user is None or bot is None or len(spans)!=1 or ids.count(user)!=1 or ids.count(bot)!=1:
        raise ValueError('one unambiguous user and assistant turn required')
    start=ids.index(user)+1;end=ids.index(1,start)
    messages=[dict(role='user',content=tokenizer.decode(ids[start:end],skip_special_tokens=False))]
    lo,hi=spans[0]
    if render_prompt(messages,mode=row['mode'])!=ids[:lo]:
        raise ValueError('recovered user does not preserve the original generation prompt')
    if hi!=len(ids) or ids[hi-1]!=1:
        raise ValueError('final answer must have its original EOS')
    target=ids[lo:hi-1]
    if row['mode']!='off':
        close=tokenizer.token_to_id('</think>')
        if target.count(close)!=1:raise ValueError('ambiguous thinking boundary')
        target=target[target.index(close)+1:]
    return messages,tokenizer.decode(target,skip_special_tokens=False)
