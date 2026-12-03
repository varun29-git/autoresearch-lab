"""Exact per-state OPD on an explicitly declared, compatible token support.

This is conditional vocabulary KL at student-visited states. It is not a
full-65K teacher objective, nor a gradient through the rollout distribution.
The legacy union-of-top-k objective is unchanged by importing this module.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from contextlib import contextmanager
import hashlib
import json
import math

import torch
from torch.utils.checkpoint import checkpoint
from spark_cpt._vendor.trl_gkd import generalized_jsd_loss
from spark_cpt.opd_rollout_batch import rollout_groups, bounded_prefill_tokens


@dataclass(frozen=True)
class SharedSupport:
    input_ids: tuple[int, ...]
    generation_ids: tuple[int, ...]
    tokenizer_sha256: str
    id_map_sha256: str
    _input_set: frozenset = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        for ids in (self.input_ids, self.generation_ids):
            if not ids or tuple(sorted(set(ids))) != ids or ids[0] < 0:
                raise ValueError('support IDs must be nonempty, unique, increasing and nonnegative')
        if not set(self.generation_ids) <= set(self.input_ids):
            raise ValueError('generated tokens must remain compatible prefix tokens')
        object.__setattr__(self, '_input_set', frozenset(self.input_ids))
        for digest in (self.tokenizer_sha256, self.id_map_sha256):
            if len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
                raise ValueError('pinned tokenizer and ID-map hashes required')

    @property
    def sha256(self):
        return hashlib.sha256(json.dumps(dict(input_ids=self.input_ids,
            generation_ids=self.generation_ids, tokenizer_sha256=self.tokenizer_sha256,
            id_map_sha256=self.id_map_sha256), sort_keys=True).encode()).hexdigest()

    def check_prefix(self, ids):
        if any(type(i) is not int or i not in self._input_set for i in ids):
            raise ValueError('teacher-incompatible prefix; use qualified full-vocabulary replay instead')


def _exact_chunk(student_hidden, student_weight, teacher_hidden, teacher_weight):
    student = torch.nn.functional.linear(student_hidden, student_weight).float()
    with torch.no_grad():
        teacher = torch.nn.functional.linear(teacher_hidden, teacher_weight).float()
    # Upstream GKD beta=1: reverse KL at fixed student-visited states.
    return generalized_jsd_loss(student, teacher, beta=1., temperature=1.,
                                reduction='none').sum(-1)


def exact_reverse_kl(student_hidden, student_weight, teacher_hidden, teacher_weight, mask,
                     support, *, chunk=512, normalizer=None, engine='reference'):
    """Return normalized loss and detached token KL, never all-position logits.

    The caller provides the global target count across accumulated microbatches
    and ranks when using ``normalizer``. Teacher operands receive no gradient.
    """
    if engine not in ('reference', 'fused'):
        raise ValueError('unknown exact KL engine')
    ids = support.generation_ids
    if chunk < 1 or ids[-1] >= min(len(student_weight), len(teacher_weight)):
        raise ValueError('invalid chunk or out-of-vocabulary support')
    if student_hidden.shape[:-1] != mask.shape or teacher_hidden.shape[:-1] != mask.shape:
        raise ValueError('mask/hidden alignment mismatch')
    eligible = mask.bool()
    hs, ht = student_hidden[eligible], teacher_hidden.detach()[eligible]
    count = len(hs)
    denominator = max(count, 1) if normalizer is None else normalizer
    if not math.isfinite(float(denominator)) or denominator <= 0:
        raise ValueError('positive finite normalizer required')
    index = torch.tensor(ids, dtype=torch.long, device=student_weight.device)
    sw = student_weight.index_select(0, index).to(hs.dtype)
    with torch.no_grad():
        tw = teacher_weight.detach().index_select(0, index.to(teacher_weight.device)).to(ht.dtype)
    if engine == 'fused' and count:
        from spark_cpt.opd_fused_head import fused_reverse_kl
        loss, values = fused_reverse_kl(hs, sw, ht, tw, chunk=chunk, denominator=denominator)
    else:
        parts = [checkpoint(_exact_chunk, hs[lo:lo+chunk], sw, ht[lo:lo+chunk], tw,
                            use_reentrant=False) for lo in range(0, count, chunk)]
        values = torch.cat(parts) if parts else hs.sum(-1).float()
        loss = values.sum() / denominator
    per_token = torch.zeros(mask.shape, dtype=torch.float32, device=student_hidden.device)
    per_token[eligible] = values.detach()
    return loss, per_token


def supported_sampler(base_class, support):
    """Restrict both host and in-graph sampling to the declared shared support."""
    class SupportedSampler(base_class):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            vocab = self.model.config.vocab_size
            if support.generation_ids[-1] >= vocab or not set(self.eos.tolist()) <= set(support.generation_ids):
                raise ValueError('generation support must include sampler EOS IDs and fit vocabulary')
            self._support_index = torch.tensor(support.generation_ids,
                device=next(self.model.parameters()).device, dtype=torch.long)
            self.opd_support_sha256 = support.sha256
            self._support_enabled = True
            self.adaptive_poll = True

        def _sample(self, logits, temperature, generator):
            if not self._support_enabled:
                return base_class._sample(logits, temperature, generator)
            restricted = logits.index_select(-1, self._support_index)
            token, logp = base_class._sample(restricted, temperature, generator)
            return self._support_index[token], logp

        def _sample_step(self, rows, temperature):
            from spark_cpt import decode_kernels
            s = self._static
            decode_kernels.sample(s['logits'][:rows], s['tokens'][:rows, 0],
                s['running'], s['live'], s['produced'], s['finished'], s['cap'],
                s['out_tokens'], s['out_logp'], s['step'], s['seed'], s['eos'],
                temperature=temperature, pad=self.pad,
                support=self._support_index if self._support_enabled else None, invalid=s['invalid'])

        def generate(self, prompts, caps, **kwargs):
            if self._support_enabled:
                for prompt in prompts:
                    support.check_prefix(prompt)
            group = kwargs.get('group', 1)
            chunks = rollout_groups(prompts, caps, group=group)
            if len(chunks) <= 1:
                if prompts and 'prefill_tokens' in kwargs:
                    kwargs['prefill_tokens'] = bounded_prefill_tokens(
                        max(map(len,prompts)),kwargs['prefill_tokens'])
                return super().generate(prompts, caps, **kwargs)
            results = [None] * (len(prompts)*group)
            for at, indices in enumerate(chunks):
                options = dict(kwargs)
                if 'prefill_tokens' in options:
                    options['prefill_tokens'] = bounded_prefill_tokens(
                        max(len(prompts[i]) for i in indices),options['prefill_tokens'])
                options['seed'] = (int(options.get('seed', 0)) + at*1000003) % (2**63-1)
                generated = super().generate([prompts[i] for i in indices],
                    [caps[i] for i in indices], **options)
                if len(generated) != len(indices)*group:
                    raise RuntimeError('bounded sampler changed result count')
                for j,i in enumerate(indices):
                    results[i*group:(i+1)*group] = generated[j*group:(j+1)*group]
            return results

        @contextmanager
        def evaluation_full_vocabulary(self):
            if not self._support_enabled:
                raise RuntimeError('nested full-vocabulary sampling context')
            self._support_enabled = False
            previous_loop = self.graph_loop
            previous_prefill = self.flash_prefill
            # Preserve the fixed monitor's host sampler and its seeded draws.
            self.graph_loop = False
            self.flash_prefill = False
            try:
                yield self
            finally:
                self._support_enabled = True
                self.graph_loop = previous_loop
                self.flash_prefill = previous_prefill

    return SupportedSampler
