"""Padding-free CK FlashAttention prefill using the qualified Spark BF16 kernels.

Positions retain the host sampler's left-padding offsets, so the populated KV
cache is immediately usable by the existing global/local-ring decoder.
"""
import torch
import torch.nn.functional as F
from spark_cpt.model_contract import output_weight_of


@torch.no_grad()
def flash_prefill(sampler, ids, pads):
    from aiter.ops.mha import flash_attn_varlen_func
    from spark_cpt.decode_kernels import add_rms_norm
    from spark_cpt.fast_spark import _rope_forward, _gate_forward, _gelu_mul_forward

    model, config = sampler.model, sampler.model.config
    batch, length = ids.shape
    position = torch.arange(length, device=ids.device)
    row, at = (position[None, :] >= pads[:, None]).nonzero(as_tuple=True)
    lengths = length - pads
    bounds = torch.cat((lengths.new_zeros(1), lengths.cumsum(0))).to(torch.int32)
    last = bounds[1:].long() - 1
    cos, sin = model.rotary(length, device=ids.device, dtype=torch.bfloat16)
    def table(tensor):
        return tensor.reshape(-1, tensor.shape[-1]).index_select(0, at).float().contiguous()
    rotary = [(table(cos.local), table(sin.local)), (table(cos.full), table(sin.full))]
    hidden = model.tok_embeddings(ids[row, at]).to(torch.bfloat16)
    normed = torch.empty_like(hidden)
    add_rms_norm(hidden, None, model.layers[0].attn_norm.weight,
                 model.layers[0].attn_norm.eps, normed)
    for i, (layer, cache) in enumerate(zip(model.layers, sampler.layers)):
        attn, ffn = layer.attn, layer.ffn
        # Keep the prefill reference's separate projections/rounding points.
        qkv = F.linear(normed, attn.qkv_proj.weight)
        score = F.linear(normed, attn.g_proj.weight)
        c, s = rotary[int(cache.is_global)]
        q, k, v = _rope_forward(qkv, c, s, config.n_heads, config.n_kv_heads,
                                config.head_dim, c.shape[-1] * 2)
        if cache.is_global:
            sampler.keys[i][row, :, at] = k
            sampler.values[i][row, :, at] = v
        else:
            # Each selected (row,ring-slot) occurs once. Scattering the whole
            # prefix would race on wraparound and corrupt the tail cache.
            tail = at >= length - sampler.window
            slots = at[tail] % sampler.window
            sampler.keys[i][row[tail], :, slots] = k[tail]
            sampler.values[i][row[tail], :, slots] = v[tail]
        output = flash_attn_varlen_func(q, k, v, bounds, bounds, length, length,
            causal=True, window_size=(-1, -1) if cache.is_global else (sampler.window - 1, 0),
            deterministic=True, how_v3_bf16_cvt=0, return_lse=False)
        if isinstance(output, tuple):
            output = output[0]
        gated = _gate_forward(output, score)
        delta = F.linear(gated, attn.o_proj.weight)
        add_rms_norm(hidden, delta, layer.ffn_norm.weight, layer.ffn_norm.eps, normed)
        activation = _gelu_mul_forward(F.linear(normed, ffn.gate_up_proj.weight))
        delta = F.linear(activation, ffn.down_proj.weight)
        after = model.layers[i + 1].attn_norm if i + 1 < len(model.layers) else model.norm
        add_rms_norm(hidden, delta, after.weight, after.eps, normed)
    sampler.slot_index.fill_(-1)
    tail = torch.arange(max(0, length - sampler.window), length, device=ids.device)
    sampler.slot_index[tail % sampler.window] = tail
    sampler.length = length
    return F.linear(normed[last], output_weight_of(model)).float()
