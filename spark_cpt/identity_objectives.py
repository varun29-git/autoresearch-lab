"""Causal, frozen-reference objectives shared by identity adapters.

PEFT injects adapters into its input model in place. Keeping a Python alias
called ``base`` does not preserve a reference: adapters must be disabled.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def reference_logits(model, **inputs):
    """Score the untouched LoRA base with dropout off; restore policy state."""
    states = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        with torch.no_grad(), model.disable_adapter():
            return model(**inputs).logits.detach()
    finally:
        for module, training in states:
            module.training = training


def causal_targets(logits, labels):
    """Select logits that predict the supervised *next* tokens."""
    targets = labels[..., 1:]
    mask = targets != -100
    return logits[..., :-1, :][mask].float(), targets[mask]


def masked_ce(logits, labels):
    selected, targets = causal_targets(logits, labels)
    if targets.numel() == 0:
        return logits.reshape(-1)[:1].sum() * 0.0
    return F.cross_entropy(selected, targets)


def masked_kl(base_logits, adapted_logits, labels, *, target_masked=False):
    """Forward KL on response predictions, optionally excluding their targets.

    Mask logits before normalizing: subtracting a near-one target probability
    from one loses precision and can make a spurious KL or negative loss.
    """
    adapted, targets = causal_targets(adapted_logits, labels)
    if targets.numel() == 0:
        return adapted_logits.reshape(-1)[:1].sum() * 0.0
    base, _ = causal_targets(base_logits.detach(), labels)
    if target_masked:
        excluded = torch.zeros_like(adapted, dtype=torch.bool)
        excluded.scatter_(1, targets[:, None], True)
        base = base.masked_fill(excluded, -torch.inf)
        adapted = adapted.masked_fill(excluded, -torch.inf)
    b_log = F.log_softmax(base, dim=-1)
    a_log = F.log_softmax(adapted, dim=-1)
    if target_masked:
        # Both distributions have zero target mass. Avoid 0 * (inf - inf).
        b_log = b_log.masked_fill(excluded, 0.0)
        a_log = a_log.masked_fill(excluded, 0.0)
        weights = b_log.exp().masked_fill(excluded, 0.0)
    else:
        weights = b_log.exp()
    return (weights * (b_log - a_log)).sum(-1).mean()


def supervised_row(tokenizer, prompt, answer, max_len, *, thinking=False,
                   raw_response=False, finished=True):
    """Render a complete assistant answer without corrupting role boundaries.

    Identity answers need an explicit transition out of reasoning. Raw replay
    retains its original transition and must declare the same prompt mode.
    Overlong records are rejected, never cut and mislabeled as EOS-complete.
    """
    kwargs = dict(tokenize=False, add_generation_prompt=True,
                  enable_thinking=thinking)
    if thinking:
        kwargs['reasoning_effort'] = 'high'
    rendered = tokenizer.apply_chat_template(
        [{'role': 'user', 'content': prompt}], **kwargs)
    prompt_ids = tokenizer.encode(rendered, add_special_tokens=False)
    if thinking and not raw_response:
        # Spark's generation prefix already opens <think>. An identity lookup
        # needs no fabricated chain of thought; close it and give the answer.
        answer = '</think>\n\n' + answer
    answer_ids = tokenizer.encode(answer, add_special_tokens=False)
    if tokenizer.eos_token_id is None:
        raise ValueError('identity adaptation requires an explicit EOS token')
    if finished and (not answer_ids or answer_ids[-1] != tokenizer.eos_token_id):
        answer_ids.append(tokenizer.eos_token_id)
    ids = prompt_ids + answer_ids
    if not answer_ids or len(ids) > max_len:
        return None
    return dict(ids=ids, loss_spans=[(len(prompt_ids), len(ids))])
