"""Output-head and model-role invariants shared by Spark post-training paths."""
from __future__ import annotations

import torch


def output_weight_of(model) -> torch.Tensor:
    """Resolve the real projection; never substitute embeddings for an untied head."""
    weight = getattr(model, 'output_weight', None)
    if weight is None:
        head = getattr(model, 'lm_head', None)
        weight = getattr(head, 'weight', None)
    if weight is None:
        if getattr(getattr(model, 'config', None), 'tie_word_embeddings', None) is False:
            raise ValueError('untied model has no output projection')
        weight = model.tok_embeddings.weight
    if not torch.is_tensor(weight) or weight.ndim != 2:
        raise ValueError('output projection must be a two-dimensional tensor')
    return weight


def assert_independent_models(**models) -> None:
    """Frozen references and mutable rollout copies may not alias parameter storage."""
    seen = {}
    for role, model in models.items():
        for name, parameter in model.named_parameters():
            if parameter.numel() == 0:
                continue
            key = (str(parameter.device), parameter.untyped_storage().data_ptr())
            previous = seen.get(key)
            if previous is not None and previous[0] != role:
                raise ValueError(f'model roles share parameter storage: {previous[0]} and {role} ({name})')
            seen[key] = (role, name)
