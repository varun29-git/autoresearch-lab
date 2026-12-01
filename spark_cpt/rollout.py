"""Batched sampling for RL rollouts through Spark's own layers (no vLLM / SGLang on ROCm).

``Sampler(model).generate(prompts, caps, group=G)`` returns G sampled continuations of every
prompt. The model is a bf16 eval copy with the reference (unfused) attention and feed-forward
forwards, the same weights the trainer holds; ``Sampler.load_from(student)`` refreshes them.

Prompts are left padded to one length, so every row decodes at the same index. RoPE depends on
index differences only, so index positions give the same attention as true positions; the padding
keys are masked. Global layers keep every key; local layers keep a ring of the last
``local_attention_window`` keys, which is exactly what their window can see. Each distinct prompt
is prefilled once and its cache is copied to its G rows. Rows stop at an end token or at their own
cap; when fewer than half the rows are still running, the finished ones are dropped from the
cache. Attention is grouped-query SDPA with an explicit mask; query heads ``4g..4g+3`` share key
head ``g``, as in ``enable_gqa``.

Each result holds the sampled token ids (the end token included when one was sampled), their log
probabilities under the temperature-adjusted behaviour policy for truncated importance
sampling), and whether the row ended on an end token.
"""
from __future__ import annotations

import contextlib

import torch
import torch.nn.functional as functional


class _Context:
    """Per-step attention inputs shared by all layers of one forward."""

    def __init__(self):
        self.mask_global = self.mask_local = None
        self.mask = None


_ACTIVE: list[_Context] = []


def _rollout_attention(query, key, value, *, backend=None, local_window=None, query_position_offset=0,
                       attention_mask=None, dropout_p=0.0, document_layout=None):
    del backend, query_position_offset, attention_mask, dropout_p, document_layout
    context = _ACTIVE[-1]
    mask = context.mask_global if local_window is None else context.mask_local
    batch, heads, length, dim = query.shape
    groups = key.shape[1]
    grouped = query.reshape(batch, groups, (heads // groups) * length, dim)
    out = functional.scaled_dot_product_attention(grouped, key, value, attn_mask=mask)
    return out.reshape(batch, heads, length, dim)


class _LayerCache:
    def __init__(self, owner, index, is_global):
        self.owner, self.index, self.is_global = owner, index, is_global

    def attention_inputs(self, key, value):
        return self.owner.layer_inputs(self, key, value)

    def commit(self, key, value):
        del key, value


class Sampler:
    def __init__(self, model, *, eos_ids=(1,), pad_id=2):
        self.model = model.eval()
        config = model.config
        self.window = config.local_attention_window
        self.groups = config.n_heads // config.n_kv_heads
        self.eos = torch.tensor(sorted(set(eos_ids)), dtype=torch.long)
        self.pad = pad_id
        self.layers = [_LayerCache(self, index, (index + 1) % config.global_attention_every == 0)
                       for index in range(config.n_layers)]

    @torch.no_grad()
    def load_from(self, student):
        """Copy ``student``'s weights (any dtype, same parameter names) into the sampler model."""
        source = dict(student.named_parameters())
        for name, parameter in self.model.named_parameters():
            parameter.copy_(source[name])

    # ---- cache -----------------------------------------------------------------------------
    def _reset(self, batch, capacity, device, dtype):
        config = self.model.config
        shape = (batch, config.n_kv_heads, capacity, config.head_dim)
        ring = (batch, config.n_kv_heads, self.window, config.head_dim)
        self.keys = [torch.empty(shape if c.is_global else ring, device=device, dtype=dtype) for c in self.layers]
        self.values = [torch.empty_like(k) for k in self.keys]
        self.slot_index = torch.full((self.window,), -1, dtype=torch.long, device=device)
        self.length = 0
        self.prefill = False

    def layer_inputs(self, cache, key, value):
        i = cache.index
        if self.prefill:
            length = key.shape[2]
            if cache.is_global:
                self.keys[i][:, :, :length] = key
                self.values[i][:, :, :length] = value
            else:
                tail = min(length, self.window)
                slots = torch.arange(length - tail, length, device=key.device) % self.window
                self.keys[i][:, :, slots] = key[:, :, length - tail:]
                self.values[i][:, :, slots] = value[:, :, length - tail:]
            return key, value, 0
        t = self.length
        if cache.is_global:
            self.keys[i][:, :, t] = key[:, :, 0]
            self.values[i][:, :, t] = value[:, :, 0]
            return self.keys[i][:, :, :t + 1], self.values[i][:, :, :t + 1], t
        slot = t % self.window
        self.keys[i][:, :, slot] = key[:, :, 0]
        self.values[i][:, :, slot] = value[:, :, 0]
        return self.keys[i], self.values[i], t

    def _keep(self, rows):
        self.keys = [k.index_select(0, rows) for k in self.keys]
        self.values = [v.index_select(0, rows) for v in self.values]

    # ---- forward ---------------------------------------------------------------------------
    def _forward(self, ids, context):
        model = self.model
        hidden = model.embed_rot_in(model.tok_embeddings(ids))
        hidden = hidden.to(torch.bfloat16 if model.config.residual_dtype == "bf16" else torch.float32)
        cos, sin = model.rotary(ids.shape[1], device=hidden.device, dtype=hidden.dtype,
                                offset=0 if self.prefill else self.length)
        _ACTIVE.append(context)
        try:
            for layer, cache in zip(model.layers, self.layers):
                hidden = layer(hidden, cos, sin, None, cache)
        finally:
            _ACTIVE.pop()
        hidden = model.embed_rot_out(model.norm(hidden[:, -1:]))
        return functional.linear(hidden, model.tok_embeddings.weight)[:, 0].float()

    def _grouped(self, mask):
        """[B, Tq, Tk] -> [B, 1, groups * Tq, Tk] in the grouped-query layout."""
        batch, length, keys = mask.shape
        return mask[:, None, None].expand(batch, 1, self.groups, length, keys).reshape(
            batch, 1, self.groups * length, keys)

    def _prefill(self, ids, pads):
        length = ids.shape[1]
        q = torch.arange(length, device=ids.device)
        valid = (q[None, None, :] >= pads[:, None, None]) & (q[None, None, :] <= q[None, :, None])
        diagonal = torch.eye(length, dtype=torch.bool, device=ids.device)[None]
        local = valid & (q[None, :, None] - q[None, None, :] < self.window)
        context = _Context()
        context.mask_global = self._grouped(valid | diagonal)
        context.mask_local = self._grouped(local | diagonal)
        self.prefill = True
        logits = self._forward(ids, context)
        self.prefill = False
        self.slot_index[:] = -1
        tail = min(length, self.window)
        positions = torch.arange(length - tail, length, device=ids.device)
        self.slot_index[positions % self.window] = positions
        self.length = length
        return logits

    def _decode(self, tokens, pads):
        t = self.length
        keys = torch.arange(t + 1, device=tokens.device)
        context = _Context()
        context.mask_global = (keys[None, :] >= pads[:, None])[:, None, None]
        self.slot_index[t % self.window] = t
        slots = self.slot_index
        context.mask_local = ((slots[None, :] >= pads[:, None]) & (slots[None, :] > t - self.window)
                              & (slots[None, :] >= 0))[:, None, None]
        logits = self._forward(tokens[:, None], context)
        self.length = t + 1
        return logits

    @staticmethod
    def _sample(logits, temperature, generator):
        logp = (logits / temperature if temperature > 0 else logits).log_softmax(-1)
        if temperature <= 0:
            tokens = logits.argmax(-1)
        else:
            probs = (logits / temperature).softmax(-1)
            tokens = torch.multinomial(probs, 1, generator=generator)[:, 0]
        return tokens, logp.gather(1, tokens[:, None])[:, 0]

    @torch.no_grad()
    def generate(self, prompts, caps, *, group=1, temperature=1.0, seed=0, prefill_tokens=32768,
                 compact_below=0.5):
        """``group`` continuations of each prompt (results are prompt-major), each at most its cap."""
        model = self.model
        device = next(model.parameters()).device
        dtype = torch.bfloat16 if device.type == "cuda" else next(model.parameters()).dtype
        prompts = [list(map(int, p)) for p in prompts]
        if not prompts:
            return []
        longest, most = max(map(len, prompts)), max(caps)
        rows = len(prompts) * group
        cap = torch.tensor([c for c in caps for _ in range(group)], device=device)
        pads = torch.tensor([longest - len(p) for p in prompts for _ in range(group)], device=device)
        generator = torch.Generator(device=device)
        generator.manual_seed(int(seed))
        self.eos = self.eos.to(device)

        self._reset(rows, longest + most, device, dtype)
        ids = torch.full((len(prompts), longest), self.pad, dtype=torch.long, device=device)
        for i, p in enumerate(prompts):
            ids[i, longest - len(p):] = torch.tensor(p, device=device)
        per_chunk = max(1, prefill_tokens // max(longest, 1))
        logits = torch.empty((rows, model.config.vocab_size), device=device)
        full_keys, full_values = self.keys, self.values
        for lo in range(0, len(prompts), per_chunk):
            hi = min(len(prompts), lo + per_chunk)
            self.keys = [k[lo * group:lo * group + (hi - lo)] for k in full_keys]
            self.values = [v[lo * group:lo * group + (hi - lo)] for v in full_values]
            chunk_logits = self._prefill(ids[lo:hi], pads[lo * group:hi * group:group])
            for layer in range(len(full_keys)):
                source_k, source_v = self.keys[layer].clone(), self.values[layer].clone()
                for j in range(hi - lo):
                    full_keys[layer][(lo + j) * group:(lo + j + 1) * group] = source_k[j:j + 1]
                    full_values[layer][(lo + j) * group:(lo + j + 1) * group] = source_v[j:j + 1]
            logits[lo * group:hi * group] = chunk_logits.repeat_interleave(group, 0)
        self.keys, self.values = full_keys, full_values

        out_tokens = torch.full((rows, most), self.pad, dtype=torch.long, device=device)
        out_logp = torch.zeros((rows, most), device=device)
        produced = torch.zeros(rows, dtype=torch.long, device=device)
        finished = torch.zeros(rows, dtype=torch.bool, device=device)
        live = torch.arange(rows, device=device)
        running = torch.ones(rows, dtype=torch.bool, device=device)
        for step in range(most):
            tokens, logp = self._sample(logits, temperature, generator)
            tokens = torch.where(running, tokens, torch.full_like(tokens, self.pad))
            out_tokens[live, step] = torch.where(running, tokens, out_tokens[live, step])
            out_logp[live, step] = torch.where(running, logp, out_logp[live, step])
            ended = running & torch.isin(tokens, self.eos)
            finished[live[ended]] = True
            produced[live[running]] += 1
            running = running & ~ended & (produced[live] < cap[live])
            count = int(running.sum())
            if count == 0:
                break
            if count < compact_below * len(live):
                keep = running.nonzero()[:, 0]
                self._keep(keep)
                live, tokens, pads, running = live[keep], tokens[keep], pads[keep], running[keep]
            logits = self._decode(tokens, pads)
        produced, finished = produced.tolist(), finished.tolist()
        out_tokens, out_logp = out_tokens.cpu(), out_logp.cpu()
        self.keys = self.values = None
        return [{"ids": out_tokens[r, :produced[r]].tolist(), "logp": out_logp[r, :produced[r]].tolist(),
                 "finished": finished[r]} for r in range(rows)]


@contextlib.contextmanager
def rollout_attention():
    """Routes Spark attention through the rollout kernel for the duration of a ``generate``."""
    import terminus.spark as spark
    saved = spark.attention
    spark.attention = _rollout_attention
    try:
        yield
    finally:
        spark.attention = saved
