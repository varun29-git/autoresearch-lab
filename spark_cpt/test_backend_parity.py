import pytest
import torch
from spark_cpt.backend_parity import compare_logits


def test_parity_detects_wrong_confident_token_even_under_large_kl_budget():
    a=torch.tensor([[0.,4.,0.]])
    assert compare_logits(a,a,kl_limit=1e-5)['passed']
    b=torch.tensor([[4.,0.,0.]])
    assert not compare_logits(a,b,kl_limit=100.)['passed']


def test_parity_rejects_nonfinite_or_incompatible_logits():
    with pytest.raises(ValueError):compare_logits(torch.zeros(1,3),torch.zeros(1,4),kl_limit=.02)
    with pytest.raises(ValueError):compare_logits(torch.tensor([[float('nan'),0.]]),torch.zeros(1,2),kl_limit=.02)
