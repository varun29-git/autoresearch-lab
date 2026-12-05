import pytest
import torch

from spark_cpt.teacher_stopping import stopping_loss,verified_stability


def test_future_correctness_not_first_answer_or_wrong_consensus_defines_stopping():
    def row(key,correct=True):return dict(answer_key=key,verified_correct=correct)
    assert verified_stability([row('4'),row('5',False),row('4'),row('4')])==[0,0,1]
    assert verified_stability([row('5',False),row('5',False)]) is None
    assert verified_stability([row(None,False),row('4')]) is None


def test_native_closing_token_learns_both_stop_and_continue_without_reference_gradients():
    logits=torch.zeros(3,9,requires_grad=True);reference=torch.ones(3,9,requires_grad=True)
    loss=stopping_loss(logits,reference,torch.tensor([1,0,-1]))['loss'];loss.backward()
    assert logits.grad[0,4]<0 and logits.grad[1,4]>0
    torch.testing.assert_close(logits.grad[2],torch.zeros(9),atol=1e-7,rtol=0)
    assert reference.grad is None


def test_reference_anchor_excludes_decision_positions_and_eos_is_a_separate_target():
    logits=torch.zeros(2,9,requires_grad=True);reference=torch.zeros(2,9)
    reference[0,4]=-20.;reference[1,3]=2.
    terms=stopping_loss(logits,reference,torch.tensor([1,-1]),continuation_targets=torch.tensor([-100,1]))
    assert terms['reference_kl']>0 and terms['answer_ce']>0
    terms['loss'].backward();assert logits.grad[0,4]<0 and logits.grad[1,1]<0
    with pytest.raises(ValueError,match='overlap'):
        stopping_loss(logits,reference,torch.tensor([1,-1]),continuation_targets=torch.tensor([1,-100]))
