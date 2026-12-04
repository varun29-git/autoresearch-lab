"""Generated-token alignment and actual quantized rollout learning checks."""
import copy

import numpy as np
import pytest
import torch

from spark_cpt.qad_int2 import HiddenForward, apply_int2, forward_kl_sum, optimizer, sampler_class
from spark_cpt.qad_onpolicy import generated_batches
from spark_cpt.rollout import Sampler
from spark_cpt.test_qad_int2 import tiny
from terminus.document_attention import DocumentLayout


def corpus(bucket, lang='en'):
    targets = np.array([[-100, -100, 7, 1]])
    counts = {'targets': 2, 'content_tokens': 2, 'bucket/'+bucket: 2,
              'mode/off': 2, 'language/'+lang: 2}
    return dict(inputs=np.array([[0, 3, 7, 1]]), targets=targets,
        positions=np.arange(4)[None, :], segment_ids=np.zeros((1, 4), dtype=np.int64),
        qad_prefixes=[dict(ids=[0, 3], bucket=bucket, language=lang, mode='off', counts=counts)])


def test_on_policy_tokens_train_the_quantized_model_and_preserve_retention():
    torch.manual_seed(42)
    teacher = tiny().eval().requires_grad_(False)
    student = copy.deepcopy(teacher).requires_grad_(True); replica = copy.deepcopy(teacher)
    apply_int2(student); opt = optimizer(student)
    sampler = sampler_class(Sampler)(replica, fast=False, graphs=False, kernels=False)
    sampler.load_from(student)
    original = [corpus('math'), corpus('indic_retention', 'hi')]
    batches, counts, _ = generated_batches(sampler, original, context_length=32,
                                          caps=dict(off=3, low=3, high=3), seed=42)
    first = batches[0]
    assert first['inputs'][0, :2].tolist() == [0, 3]
    assert first['targets'][0, :1].tolist() == [-100]
    assert first['targets'][0, -1] == -100
    assert first['targets'][0, 1:-1].tolist() == first['inputs'][0, 2:].tolist()
    assert counts['targets'] == counts['generated_targets']+2
    assert counts['bucket/indic_retention'] == 2 and batches[1] is original[1]
    hs, ht = HiddenForward(student), HiddenForward(teacher)
    before = student.layers[0].attn.qkv_proj.qad_range.detach().clone()
    for batch in batches:
        x = torch.from_numpy(batch['inputs'])
        layout = DocumentLayout.from_cpu(batch['positions'], batch['segment_ids'])
        with torch.no_grad(): target = ht(x, layout)
        loss = forward_kl_sum(hs(x, layout), target, student.tok_embeddings.weight,
            teacher.tok_embeddings.weight, torch.from_numpy(batch['targets'] != -100), chunk=2)
        (loss/counts['targets']).backward()
    opt.step()
    assert not torch.equal(before, student.layers[0].attn.qkv_proj.qad_range)
    assert all(p.grad is None for p in teacher.parameters())


def test_on_policy_never_silently_truncates_a_prompt():
    with pytest.raises(ValueError, match='complete prompt'):
        generated_batches(None, [corpus('code')], context_length=3,
                          caps=dict(off=3, low=3, high=3), seed=0)
