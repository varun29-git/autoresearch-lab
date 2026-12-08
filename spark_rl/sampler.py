"""Untied-head-safe wrapper around ``spark_cpt.rollout.Sampler`` keeping full ROCm kernels."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from spark_cpt.rollout import _ACTIVE, Sampler, rollout_attention
from spark_rl.losses import output_weight_of


class SparkSampler(Sampler):
    """Overrides ``Sampler`` output projections to use ``output_weight_of(model)`` cleanly."""

    def __init__(self, model, **kwargs):
        untied = output_weight_of(model) is not model.tok_embeddings.weight
        if untied:
            kwargs = dict(kwargs)
            # Disable CK flash_prefill only if not natively patched; fast/kernels/graphs stay active.
            kwargs.setdefault("flash_prefill", False)
        super().__init__(model, **kwargs)
        self._untied = untied

    @torch.no_grad()
    def load_from(self, student):
        super().load_from(student)
        if self._untied:
            src = dict(student.named_parameters())
            dst = dict(self.model.named_parameters())
            if "lm_head.weight" in src and "lm_head.weight" in dst:
                dst["lm_head.weight"].copy_(src["lm_head.weight"])

    def _forward(self, ids, context):
        model = self.model
        hidden = model.embed_rot_in(model.tok_embeddings(ids))
        hidden = hidden.to(torch.bfloat16 if model.config.residual_dtype == "bf16" else torch.float32)
        cos, sin = model.rotary(
            ids.shape[1],
            device=hidden.device,
            dtype=hidden.dtype,
            offset=0 if self.prefill else self.length,
        )
        _ACTIVE.append(context)
        try:
            for layer, cache in zip(model.layers, self.layers):
                hidden = layer(hidden, cos, sin, None, cache)
        finally:
            _ACTIVE.pop()
        hidden = model.embed_rot_out(model.norm(hidden[:, -1:]))
        return F.linear(hidden, output_weight_of(model))[:, 0].float()

    def _step(self, rows, length):
        if not self._untied or self.kernels:
            super()._step(rows, length)
            return
        # When fast=True and kernels=False on an untied model, run the fast path then re-project via output_weight.
        s, model = self._static, self.model
        config = model.config
        heads, kv, dim = config.n_heads, config.n_kv_heads, config.head_dim
        tokens, pads, t = s["tokens"][:rows], s["pads"][:rows], s["t"]
        hidden = model.embed_rot_in(model.tok_embeddings(tokens))
        hidden = hidden.to(torch.bfloat16 if config.residual_dtype == "bf16" else torch.float32)
        position = t.to(torch.float32).view(1)
        local_cos, local_sin = torch.outer(position, s["freq_local"])[0].cos(), torch.outer(position, s["freq_local"])[0].sin()
        full_cos, full_sin = torch.outer(position, s["freq_full"])[0].cos(), torch.outer(position, s["freq_full"])[0].sin()
        slot = torch.remainder(t, self.window).view(1)
        s["slot"].scatter_(0, slot, t.view(1))
        keys_at = s["positions"][:length]
        mask_global = ((keys_at[None, :] >= pads[:, None]) & (keys_at[None, :] <= t))[:, None, None]
        slots = s["slot"]
        mask_local = ((slots[None, :] >= pads[:, None]) & (slots[None, :] > t - self.window) & (slots[None, :] >= 0))[:, None, None]
        for index, (layer, cache) in enumerate(zip(model.layers, self.layers)):
            attn = layer.attn
            normed = layer.attn_norm(hidden).to(attn.qkv_proj.weight.dtype)
            qkv = F.linear(normed, attn.qkv_proj.weight)
            query, key, value = qkv.split((heads * dim, kv * dim, kv * dim), dim=-1)
            gate = attn.g_proj(normed).view(rows, heads, 1)
            query, key, value = query.view(rows, heads, dim), key.view(rows, kv, dim), value.view(rows, kv, dim)
            cos, sin = (full_cos, full_sin) if cache.is_global else (local_cos, local_sin)
            query, key = self._rotate(query, cos, sin), self._rotate(key, cos, sin)
            store_k, store_v = s["keys"][index][:rows], s["values"][index][:rows]
            at = t.view(1) if cache.is_global else slot
            store_k.index_copy_(2, at, key[:, :, None])
            store_v.index_copy_(2, at, value[:, :, None])
            keys, values, mask = (store_k[:, :, :length], store_v[:, :, :length], mask_global) if cache.is_global else (store_k, store_v, mask_local)
            out = F.scaled_dot_product_attention(query.view(rows, kv, heads // kv, dim), keys, values, attn_mask=mask).reshape(rows, heads, dim)
            out = out * torch.sigmoid(gate.float()).to(out.dtype)
            out = F.linear(attn.attn_sub_norm(out.reshape(rows, 1, heads * dim)), attn.o_proj.weight)
            hidden = hidden + layer.attn_out_norm(out)
            ffn = layer.ffn
            normed = layer.ffn_norm(hidden).to(ffn.gate_up_proj.weight.dtype)
            first, up = F.linear(normed, ffn.gate_up_proj.weight).chunk(2, dim=-1)
            activations = F.gelu(first) * up
            hidden = hidden + layer.ffn_out_norm(F.linear(ffn.ffn_sub_norm(activations), ffn.down_proj.weight))
        hidden = model.embed_rot_out(model.norm(hidden))
        s["logits"][:rows] = F.linear(hidden, output_weight_of(model))[:, 0].float()

    def _step_kernels(self, rows, length, hidden, local_rotary, full_rotary, slot):
        if not self._untied:
            return super()._step_kernels(rows, length, hidden, local_rotary, full_rotary, slot)
        from spark_cpt import decode_kernels
        from spark_cpt.fast_spark import _gelu_mul_forward

        s, model = self._static, self.model
        config = model.config
        heads, kv, dim = config.n_heads, config.n_kv_heads, config.head_dim
        pads, t = s["pads"][:rows], s["t"]
        query = hidden.new_empty(rows, heads, dim)
        attended = hidden.new_empty(rows, heads * dim)
        normed = torch.empty_like(hidden)
        scratch = decode_kernels.scratch(rows, heads, max(length, self.window), dim, hidden.device)
        layers = model.layers
        decode_kernels.add_rms_norm(hidden, None, layers[0].attn_norm.weight, layers[0].attn_norm.eps, normed)
        for index, (layer, cache) in enumerate(zip(layers, self.layers)):
            attn, ffn = layer.attn, layer.ffn
            qkv = F.linear(normed, self._joined[index])
            gate = qkv[:, heads * dim + 2 * kv * dim:]
            cos, sin = full_rotary if cache.is_global else local_rotary
            store_k, store_v = s["keys"][index][:rows], s["values"][index][:rows]
            decode_kernels.rope_cache(qkv, query, store_k, store_v, cos, sin, t if cache.is_global else slot)
            decode_kernels.decode_attention(
                query, store_k, store_v, s["slot"], pads, t, gate, attended, scratch,
                n_keys=length if cache.is_global else self.window, window=self.window, is_global=cache.is_global,
            )
            decode_kernels.add_rms_norm(
                hidden, F.linear(attended, attn.o_proj.weight), layer.ffn_norm.weight, layer.ffn_norm.eps, normed
            )
            activations = _gelu_mul_forward(F.linear(normed, ffn.gate_up_proj.weight))
            after = layers[index + 1].attn_norm if index + 1 < len(layers) else model.norm
            decode_kernels.add_rms_norm(
                hidden, F.linear(activations, ffn.down_proj.weight), after.weight, after.eps, normed
            )
        s["logits"][:rows] = F.linear(normed, output_weight_of(model)).float()


def build_spark_sampler(model, *, eos_ids=(1,), pad_id=2):
    """Build untied-aware ``SparkSampler`` preserving full ROCm kernels when available."""
    return SparkSampler(model, eos_ids=eos_ids, pad_id=pad_id)
