"""Teacher-only stopping objective; no generation or campaign launch.

Adapted from Settle (arXiv:2609.38997), Equation 2: supervise the
existing end-of-thought decision and anchor other predictions to a frozen
reference. Our extension requires independently verified terminal answers and
can supervise verified final-answer/EOS tokens. It is not a reproduction claim.
Caller supplies only selected positions, avoiding a full sequence-vocabulary
logit allocation. Integration and intended-GPU training remain separate.
"""
import torch
import torch.nn.functional as F


def verified_stability(readouts):
    """Offline labels; final readout is a verified reference, never a target.

    `answer_key` must come from the task's equivalence checker, not the first
    number found in the reasoning. Missing or wrong terminal answers cause the
    entire trace to be skipped, rather than training a consistently wrong stop.
    """
    if len(readouts)<2:raise ValueError('need nonterminal and terminal readouts')
    terminal=readouts[-1]
    if terminal.get('verified_correct') is not True or terminal.get('answer_key') is None:return None
    key=terminal['answer_key'];stable=True;labels=[]
    for row in reversed(readouts[:-1]):
        stable=stable and row.get('answer_key')==key and row.get('verified_correct') is True
        labels.append(int(stable))
    labels.reverse()
    if not any(labels):return None
    return labels


def stopping_loss(logits,reference_logits,decisions,*,close_id=4,stop_weight=.1,kl_weight=.2,
                  continuation_targets=None,answer_weight=1.,position_weights=None):
    """Sum per-position stop BCE, nonboundary reference KL and verified answer CE.

    decisions: 1=stop, 0=continue, -1=reference/answer position. Classification
    boundaries are excluded from reference KL, so the anchor cannot cancel the
    repair. The frozen reference never receives gradients. EOS is an ordinary
    verified CE target (selected Spark ID 1); it is distinct from close_id.
    """
    if logits.ndim!=2 or reference_logits.shape!=logits.shape or decisions.shape!=logits.shape[:1]:
        raise ValueError('selected logit/decision shapes differ')
    if not 0<=close_id<logits.shape[-1] or stop_weight<=0 or kl_weight<0 or answer_weight<0:
        raise ValueError('invalid stopping loss settings')
    if not torch.isin(decisions,torch.tensor([-1,0,1],device=decisions.device)).all():
        raise ValueError('decisions must be stop, continue or reference')
    if not torch.isfinite(logits).all() or not torch.isfinite(reference_logits).all():raise ValueError('nonfinite teacher logits')
    weights=torch.ones_like(decisions,dtype=torch.float32) if position_weights is None else position_weights.float()
    if weights.shape!=decisions.shape or not torch.isfinite(weights).all() or (weights<0).any():
        raise ValueError('invalid position weights')
    values=logits.float();boundary=decisions>=0;regular=~boundary
    stop=values.sum()*0.
    if boundary.any():
        chosen=values[boundary]
        # Exact Bernoulli log odds for the native closing token vs all others.
        other=torch.cat((chosen[:,:close_id],chosen[:,close_id+1:]),dim=-1)
        odds=chosen[:,close_id]-torch.logsumexp(other,dim=-1)
        labels=decisions[boundary].float()
        terms=F.binary_cross_entropy_with_logits(odds,labels,reduction='none')
        stop=(terms*torch.where(labels>0,stop_weight,1.)*weights[boundary]).sum()
    anchor=values.sum()*0.
    if regular.any() and kl_weight:
        student=F.log_softmax(values[regular],dim=-1)
        teacher=F.log_softmax(reference_logits.detach()[regular].float(),dim=-1)
        terms=F.kl_div(student,teacher,log_target=True,reduction='none').sum(-1)
        anchor=(terms*weights[regular]).sum()*kl_weight
    answer=values.sum()*0.
    if continuation_targets is not None:
        if continuation_targets.shape!=decisions.shape:raise ValueError('answer labels differ')
        selected=continuation_targets!=-100
        if (selected & boundary).any():raise ValueError('answer and stop supervision overlap')
        if selected.any():
            terms=F.cross_entropy(values[selected],continuation_targets[selected],reduction='none')
            answer=(terms*weights[selected]).sum()*answer_weight
    return dict(loss=stop+anchor+answer,stop_loss=stop,reference_kl=anchor,answer_ce=answer)
