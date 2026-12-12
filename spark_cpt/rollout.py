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
from spark_cpt.model_contract import output_weight_of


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


def fast_supported(model):
    """The fused decode step covers dense, unquantized Spark layers without QK norms or value residuals."""
    from terminus.model import BitLinear

    config = model.config
    linears = [m for m in model.modules() if isinstance(m, BitLinear)]
    return (config.value_residual == "none" and config.qk_norm_mode == "none"
            and all(hasattr(layer.attn, "qkv_proj") and getattr(layer.ffn, "fuse_projections", False)
                    for layer in model.layers)
            and all(m.weight_mode == "dense" and not m.quantize_activations for m in linears))


def kernels_supported(model):
    """The Triton decode step also needs channel-gain RMSNorms, no sub/out norms, and a BF16 residual."""
    from torch import nn

    from terminus.model import RMSNorm

    def plain(*modules):
        return all(isinstance(m, nn.Identity) for m in modules)

    def norm(m):
        return isinstance(m, RMSNorm) and m.weight is not None and m.weight.dim() == 1

    config = model.config
    return (fast_supported(model) and config.residual_dtype == "bf16" and norm(model.norm)
            and plain(model.embed_rot_in, model.embed_rot_out)
            and config.head_dim & (config.head_dim - 1) == 0 and config.n_heads // config.n_kv_heads <= 16
            and all(norm(layer.attn_norm) and norm(layer.ffn_norm)
                    and plain(layer.attn.attn_sub_norm, layer.attn_out_norm, layer.ffn.ffn_sub_norm,
                              layer.ffn_out_norm)
                    and getattr(getattr(layer.attn, "g_proj", None), "bias", 0) is None
                    for layer in model.layers))


# Graph row buckets start at 8: below that the BLAS GEMMs pick slow kernels (rows 1 is slower than rows 8).
_ROW_BUCKETS = (8, 16, 32, 64)
_EOS_SLOTS = 8
_LENGTH_BUCKET = 512


class Sampler:
    def __init__(self, model, *, eos_ids=(1,), pad_id=2, fast=None, graphs=None, kernels=None, graph_loop=False,
                 flash_prefill=False):
        """``fast`` decodes through one fused step on static buffers (default: whenever the model allows);
        ``graphs`` replays that step as a captured device graph per (rows, key length) bucket (default: CUDA);
        ``kernels`` runs that step on the Triton decode kernels (default: CUDA when the model allows);
        ``graph_loop`` also samples inside the graph (off: no measured gain over the host loop on MI300X)."""
        self.model = model.eval()
        config = model.config
        self.window = config.local_attention_window
        self.groups = config.n_heads // config.n_kv_heads
        self.eos = torch.tensor(sorted(set(eos_ids)), dtype=torch.long)
        self.pad = pad_id
        self.layers = [_LayerCache(self, index, (index + 1) % config.global_attention_every == 0)
                       for index in range(config.n_layers)]
        self.fast = fast_supported(model) if fast is None else fast
        cuda = next(model.parameters()).is_cuda
        self.graphs = (cuda if graphs is None else graphs) and self.fast
        self.kernels = (cuda and kernels_supported(model) if kernels is None else kernels) and self.fast
        self._joined = self._join_gate_weights() if self.kernels else None
        self.graph_loop = graph_loop and self.graphs and self.kernels
        if flash_prefill and not (cuda and kernels_supported(model)):
            raise ValueError('flash prefill requires the qualified dense BF16 Spark architecture on GPU')
        self.flash_prefill = flash_prefill
        self.fused_bookkeeping = self.kernels
        self.adaptive_poll = False
        self._static = None
        self._graph_cache = {}
        self._pool = None

    @torch.no_grad()
    def _join_gate_weights(self):
        """Per layer, one [qkv; gate] weight whose row blocks become the two modules' weights, so a single
        GEMM yields both; ``load_from`` copies into those views and keeps the joined weight current."""
        joined = []
        for layer in self.model.layers:
            qkv, gate = layer.attn.qkv_proj, layer.attn.g_proj
            weight = torch.cat((qkv.weight, gate.weight))
            qkv.weight.data, gate.weight.data = weight[:qkv.weight.shape[0]], weight[qkv.weight.shape[0]:]
            joined.append(weight)
        return joined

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
        # Zeroed, not empty: SDPA multiplies masked, never-written ring slots by a zero weight, and reused
        # device memory can hold NaN bit patterns (0 * NaN = NaN poisons every later decode step).
        self.keys = [torch.zeros(shape if c.is_global else ring, device=device, dtype=dtype) for c in self.layers]
        self.values = [torch.zeros_like(k) for k in self.keys]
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
        return functional.linear(hidden, output_weight_of(model))[:, 0].float()

    def _grouped(self, mask):
        """[B, Tq, Tk] -> [B, 1, groups * Tq, Tk] in the grouped-query layout."""
        batch, length, keys = mask.shape
        return mask[:, None, None].expand(batch, 1, self.groups, length, keys).reshape(
            batch, 1, self.groups * length, keys)

    def _prefill(self, ids, pads):
        if self.flash_prefill:
            from spark_cpt.rollout_prefill import flash_prefill
            return flash_prefill(self, ids, pads)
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

    # ---- fast decode --------------------------------------------------------------------------
    # Static buffers live across calls so captured graphs stay valid; ``load_from`` copies weights in
    # place, which the graphs read. Rows stay left padded and share one decode index ``t``.
    def _bind(self, rows, capacity, device, dtype):
        config = self.model.config
        s = self._static
        if self.graphs:
            rows_alloc = max(_ROW_BUCKETS[-1], -(-rows // 64) * 64)
            capacity_alloc = max(16384, -(-capacity // 4096) * 4096)
        else:
            rows_alloc, capacity_alloc = rows, capacity
        if (s is None or s["device"] != device or s["dtype"] != dtype or rows > s["rows"]
                or capacity > s["capacity"] or not self.graphs):
            ring = (rows_alloc, config.n_kv_heads, self.window, config.head_dim)
            full = (rows_alloc, config.n_kv_heads, capacity_alloc, config.head_dim)
            keys = [torch.zeros(full if c.is_global else ring, device=device, dtype=dtype) for c in self.layers]
            half = config.head_dim // 2
            local, glob = self.model.rotary.local, self.model.rotary.full
            s = self._static = {
                "device": device, "dtype": dtype, "rows": rows_alloc, "capacity": capacity_alloc,
                "keys": keys, "values": [torch.zeros_like(k) for k in keys],
                "slot": torch.full((self.window,), -1, dtype=torch.long, device=device),
                "tokens": torch.zeros(rows_alloc, 1, dtype=torch.long, device=device),
                "pads": torch.zeros(rows_alloc, dtype=torch.long, device=device),
                "t": torch.zeros((), dtype=torch.long, device=device),
                "logits": torch.zeros(rows_alloc, config.vocab_size, device=device),
                "positions": torch.arange(capacity_alloc, device=device),
                "freq_local": local.theta ** (-torch.arange(0, local.dim, 2, device=device, dtype=torch.float32) / local.dim),
                "freq_full": glob.theta ** (-torch.arange(0, glob.dim, 2, device=device, dtype=torch.float32) / glob.dim),
                # Decode-loop state for the in-graph sampler (int8 booleans; outputs by original row).
                "running": torch.zeros(rows_alloc, dtype=torch.int8, device=device),
                "live": torch.zeros(rows_alloc, dtype=torch.long, device=device),
                "produced": torch.zeros(rows_alloc, dtype=torch.long, device=device),
                "finished": torch.zeros(rows_alloc, dtype=torch.int8, device=device),
                "invalid": torch.zeros(rows_alloc, dtype=torch.int8, device=device),
                "cap": torch.zeros(rows_alloc, dtype=torch.long, device=device),
                "out_tokens": torch.zeros(rows_alloc, capacity_alloc, dtype=torch.long, device=device),
                "out_logp": torch.zeros(rows_alloc, capacity_alloc, device=device),
                "step": torch.zeros((), dtype=torch.long, device=device),
                "seed": torch.zeros((), dtype=torch.long, device=device),
                "eos": torch.full((_EOS_SLOTS,), -1, dtype=torch.long, device=device),
            }
            assert s["freq_local"].numel() * 2 <= config.head_dim and half > 0
            self._graph_cache = {}
        self.keys = [k[:rows] for k in s["keys"]]
        self.values = [v[:rows] for v in s["values"]]
        self.slot_index = s["slot"]
        self.length = 0
        self.prefill = False

    def _row_bucket(self, n):
        if not self.graphs:
            return n
        for bucket in _ROW_BUCKETS:
            if n <= bucket:
                return bucket
        return min(self._static["rows"], -(-n // 64) * 64)

    def _length_bucket(self, length):
        if not self.graphs:
            return length
        return min(self._static["capacity"], -(-length // _LENGTH_BUCKET) * _LENGTH_BUCKET)

    @staticmethod
    def _rotate(values, cos, sin):
        """Spark rotary on the leading ``2 * len(cos)`` channels, in FP32, as ``_apply_spark_rotary``."""
        width = cos.shape[-1] * 2
        work = values.float()
        first, second = work[..., :width].chunk(2, dim=-1)
        rotated = torch.cat((first * cos - second * sin, second * cos + first * sin), dim=-1)
        return torch.cat((rotated, work[..., width:]), dim=-1).to(values.dtype)

    def _step(self, rows, length):
        """One decode step for the first ``rows`` static rows at index ``t``; keys up to ``length``."""
        s, model = self._static, self.model
        config = model.config
        heads, kv, dim = config.n_heads, config.n_kv_heads, config.head_dim
        tokens, pads, t = s["tokens"][:rows], s["pads"][:rows], s["t"]
        hidden = model.embed_rot_in(model.tok_embeddings(tokens))
        hidden = hidden.to(torch.bfloat16 if config.residual_dtype == "bf16" else torch.float32)
        position = t.to(torch.float32).view(1)
        local_angles = torch.outer(position, s["freq_local"])[0]
        full_angles = torch.outer(position, s["freq_full"])[0]
        local_cos, local_sin = local_angles.cos(), local_angles.sin()
        full_cos, full_sin = full_angles.cos(), full_angles.sin()
        slot = torch.remainder(t, self.window).view(1)
        s["slot"].scatter_(0, slot, t.view(1))
        if self.kernels:
            return self._step_kernels(rows, length, hidden[:, 0], (local_cos, local_sin), (full_cos, full_sin), slot)
        keys_at = s["positions"][:length]
        mask_global = ((keys_at[None, :] >= pads[:, None]) & (keys_at[None, :] <= t))[:, None, None]
        slots = s["slot"]
        mask_local = ((slots[None, :] >= pads[:, None]) & (slots[None, :] > t - self.window)
                      & (slots[None, :] >= 0))[:, None, None]
        for index, (layer, cache) in enumerate(zip(model.layers, self.layers)):
            attn = layer.attn
            normed = layer.attn_norm(hidden)
            normed = normed.to(attn.qkv_proj.weight.dtype)
            qkv = functional.linear(normed, attn.qkv_proj.weight)
            query, key, value = qkv.split((heads * dim, kv * dim, kv * dim), dim=-1)
            gate = attn.g_proj(normed).view(rows, heads, 1)
            query, key, value = query.view(rows, heads, dim), key.view(rows, kv, dim), value.view(rows, kv, dim)
            cos, sin = (full_cos, full_sin) if cache.is_global else (local_cos, local_sin)
            query, key = self._rotate(query, cos, sin), self._rotate(key, cos, sin)
            store_k, store_v = s["keys"][index][:rows], s["values"][index][:rows]
            at = t.view(1) if cache.is_global else slot
            store_k.index_copy_(2, at, key[:, :, None])
            store_v.index_copy_(2, at, value[:, :, None])
            if cache.is_global:
                keys, values, mask = store_k[:, :, :length], store_v[:, :, :length], mask_global
            else:
                keys, values, mask = store_k, store_v, mask_local
            grouped = query.view(rows, kv, heads // kv, dim)
            out = functional.scaled_dot_product_attention(grouped, keys, values, attn_mask=mask)
            out = out.reshape(rows, heads, dim)
            out = out * torch.sigmoid(gate.float()).to(out.dtype)
            out = functional.linear(attn.attn_sub_norm(out.reshape(rows, 1, heads * dim)), attn.o_proj.weight)
            hidden = hidden + layer.attn_out_norm(out)
            ffn = layer.ffn
            normed = layer.ffn_norm(hidden).to(ffn.gate_up_proj.weight.dtype)
            gate_up = functional.linear(normed, ffn.gate_up_proj.weight)
            first, up = gate_up.chunk(2, dim=-1)
            activations = functional.gelu(first) * up
            hidden = hidden + layer.ffn_out_norm(functional.linear(ffn.ffn_sub_norm(activations), ffn.down_proj.weight))
        hidden = model.embed_rot_out(model.norm(hidden))
        s["logits"][:rows] = functional.linear(hidden, output_weight_of(model))[:, 0].float()

    def _step_kernels(self, rows, length, hidden, local_rotary, full_rotary, slot):
        """``_step`` on the Triton decode kernels; ``hidden`` [rows, dim] is updated in place."""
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
            qkv = functional.linear(normed, self._joined[index])
            gate = qkv[:, heads * dim + 2 * kv * dim:]
            cos, sin = full_rotary if cache.is_global else local_rotary
            store_k, store_v = s["keys"][index][:rows], s["values"][index][:rows]
            decode_kernels.rope_cache(qkv, query, store_k, store_v, cos, sin, t if cache.is_global else slot)
            decode_kernels.decode_attention(query, store_k, store_v, s["slot"], pads, t, gate, attended, scratch,
                                            n_keys=length if cache.is_global else self.window, window=self.window,
                                            is_global=cache.is_global)
            decode_kernels.add_rms_norm(hidden, functional.linear(attended, attn.o_proj.weight),
                                        layer.ffn_norm.weight, layer.ffn_norm.eps, normed)
            activations = _gelu_mul_forward(functional.linear(normed, ffn.gate_up_proj.weight))
            after = layers[index + 1].attn_norm if index + 1 < len(layers) else model.norm
            decode_kernels.add_rms_norm(hidden, functional.linear(activations, ffn.down_proj.weight),
                                        after.weight, after.eps, normed)
        s["logits"][:rows] = functional.linear(normed, output_weight_of(model)).float()

    def _capture(self, rows, length):
        if self._pool is None:
            self._pool = torch.cuda.graph_pool_handle()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            self._step(rows, length)  # warm-up; rewrites the same cache entries the replay writes
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self._pool):
            self._step(rows, length)
        return graph

    def _decode_fast(self, tokens, pads, n, rows):
        s = self._static
        s["tokens"][:n, 0] = tokens
        s["pads"][:n] = pads
        s["t"].fill_(self.length)
        length = self._length_bucket(self.length + 1)
        if self.graphs:
            graph = self._graph_cache.get((rows, length))
            if graph is None:
                graph = self._graph_cache[rows, length] = self._capture(rows, length)
            graph.replay()
        else:
            self._step(rows, length)
        self.length += 1
        return s["logits"][:n]

    def _compact(self, keep, n):
        s, count = self._static, len(keep)
        for stores in (s['keys'], s['values']):
            for cache, store in zip(self.layers, stores):
                used = self.length if cache.is_global else self.window
                store[:count, :, :used] = store[:n, :, :used].index_select(0, keep)

    def _decode_loop_fast(self, logits, cap, pads, rows, most, longest, temperature, generator,
                          sync_every=16):
        device = logits.device
        out_tokens = torch.full((rows, most), self.pad, dtype=torch.long, device=device)
        out_logp = torch.zeros((rows, most), device=device)
        produced = torch.zeros(rows, dtype=torch.long, device=device)
        finished = torch.zeros(rows, dtype=torch.bool, device=device)
        live = torch.arange(rows, device=device)
        running = torch.ones(rows, dtype=torch.bool, device=device)
        n, bucket = rows, self._row_bucket(rows)
        if self.kernels:
            self._static['pads'][n:].fill_(self._static['capacity'])
        if not self.graphs:
            sync_every = 1
        for step in range(most):
            tokens, logp = self._sample(logits, temperature, generator)
            if self.fused_bookkeeping:
                from spark_cpt.decode_kernels import bookkeep
                bookkeep(tokens, logp, running, live, produced, finished, cap, out_tokens, out_logp,
                         self.eos, step=step, pad=self.pad)
            else:
                tokens = torch.where(running, tokens, torch.full_like(tokens, self.pad))
                out_tokens[live, step] = torch.where(running, tokens, out_tokens[live, step])
                out_logp[live, step] = torch.where(running, logp, out_logp[live, step])
                ended = running & torch.isin(tokens, self.eos)
                finished[live] = finished[live] | ended
                produced.index_add_(0, live, running.long())
                running = running & ~ended & (produced[live] < cap[live])
            if step == most - 1:
                break
            if (step + 1) % sync_every == 0:
                count = int(running.sum())
                if count == 0:
                    break
                smaller = self._row_bucket(count) < bucket if self.graphs else count < 0.5 * n
                if smaller:
                    keep = running.nonzero()[:, 0]
                    self._compact(keep, n)
                    live, tokens, pads, running = live[keep], tokens[keep], pads[keep], running[keep]
                    n, bucket = count, self._row_bucket(count)
                    if self.kernels:
                        self._static['pads'][n:].fill_(self._static['capacity'])
            logits = self._decode_fast(tokens, pads, n, bucket)
        produced, finished = produced.tolist(), finished.tolist()
        out_tokens, out_logp = out_tokens.cpu(), out_logp.cpu()
        self.keys = self.values = None
        return [{"ids": out_tokens[r, :produced[r]].tolist(), "logp": out_logp[r, :produced[r]].tolist(),
                 "finished": finished[r]} for r in range(rows)]

    def _sample_step(self, rows, temperature):
        from spark_cpt import decode_kernels

        s = self._static
        decode_kernels.sample(s["logits"][:rows], s["tokens"][:rows, 0], s["running"], s["live"], s["produced"],
                              s["finished"], s["cap"], s["out_tokens"], s["out_logp"], s["step"], s["seed"], s["eos"],
                              temperature=temperature, pad=self.pad, invalid=s['invalid'])

    def _capture_loop(self, rows, length, temperature):
        """One decode iteration as a graph: model step at ``t``, sampling into the loop state, ``t += 1``."""
        s = self._static
        if self._pool is None:
            self._pool = torch.cuda.graph_pool_handle()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            self._step(rows, length)  # warm-up; rewrites the same cache entries the replay writes
        torch.cuda.current_stream().wait_stream(side)
        # Capture executes the sample/bookkeeping kernels too. Restore their
        # state before replay, otherwise the first use of every bucket silently
        # counts an extra token and advances both the RNG step and cache index.
        names = ('tokens', 'running', 'produced', 'finished', 'invalid', 'step', 't', 'out_tokens', 'out_logp')
        saved = {name: s[name].clone() for name in names}
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self._pool):
            self._step(rows, length)
            self._sample_step(rows, temperature)
            s["t"].add_(1)
            s["step"].add_(1)
        for name in names:
            s[name].copy_(saved[name])
        return graph

    def _decode_loop_graph(self, logits, cap, pads, rows, most, longest, temperature, seed, sync_every=16):
        """``_decode_loop_fast`` with sampling and bookkeeping inside the captured step: the host only picks
        the (rows, key length) graph, replays it, and every ``sync_every`` steps drops finished rows."""
        s = self._static
        eos = self.eos.tolist()
        assert len(eos) <= _EOS_SLOTS
        s["eos"].fill_(-1)
        s["eos"][:len(eos)] = self.eos
        s["running"].zero_()
        s["running"][:rows] = 1
        s["live"][:rows] = torch.arange(rows, device=logits.device)
        s["produced"].zero_()
        s["finished"].zero_()
        s['invalid'].zero_()
        s["cap"][:rows] = cap
        s["out_tokens"][:rows, :most] = self.pad
        s["out_logp"][:rows, :most] = 0
        s['pads'].fill_(s['capacity'])
        s["pads"][:rows] = pads
        s["seed"].fill_((int(seed) % 2 ** 31) << 32)
        s["step"].zero_()
        s["logits"][:rows] = logits
        self._sample_step(rows, temperature)
        s["step"].add_(1)
        s["t"].fill_(longest)
        self.length = longest
        n, bucket = rows, self._row_bucket(rows)
        for step in range(1, most):
            poll_every = min(sync_every, 4 if n <= 8 else 8 if n <= 16 else 16) if self.adaptive_poll else sync_every
            if step % poll_every == 0:
                running = s["running"][:n]
                count, invalid = torch.stack((running.sum(),s['invalid'][:rows].sum())).tolist()
                count = int(count)
                if invalid:
                    raise FloatingPointError('nonfinite rollout probabilities; no generated batch admitted')
                if count == 0:
                    break
                if self._row_bucket(count) < bucket:
                    keep = running.nonzero()[:, 0]
                    self._compact(keep, n)
                    for name in ("live", "pads", "tokens"):
                        s[name][:count] = s[name][:n].index_select(0, keep)
                    s["running"][:count] = 1
                    s["running"][count:] = 0
                    n, bucket = count, self._row_bucket(count)
                    s['pads'][n:].fill_(s['capacity'])
            length = self._length_bucket(self.length + 1)
            graph = self._graph_cache.get(("loop", bucket, length, temperature))
            if graph is None:
                graph = self._graph_cache["loop", bucket, length, temperature] = self._capture_loop(
                    bucket, length, temperature)
            graph.replay()
            self.length += 1
        if bool(s['invalid'][:rows].any()):
            raise FloatingPointError('nonfinite rollout probabilities; no generated batch admitted')
        produced, finished = s["produced"][:rows].tolist(), s["finished"][:rows].tolist()
        out_tokens, out_logp = s["out_tokens"][:rows, :most].cpu(), s["out_logp"][:rows, :most].cpu()
        self.keys = self.values = None
        return [{"ids": out_tokens[r, :produced[r]].tolist(), "logp": out_logp[r, :produced[r]].tolist(),
                 "finished": bool(finished[r])} for r in range(rows)]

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

        if self.fast:
            self._bind(rows, longest + most, device, dtype)
        else:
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
            # With one continuation the prefill views already ARE the final cache.
            # Cloning and scattering the entire reserved (often 16K+) KV capacity
            # here copied gigabytes per request without changing a single value.
            if group > 1:
                for layer in range(len(full_keys)):
                    used = longest if self.layers[layer].is_global else self.window
                    source_k = self.keys[layer][:, :, :used].clone()
                    source_v = self.values[layer][:, :, :used].clone()
                    for j in range(hi - lo):
                        full_keys[layer][(lo + j) * group:(lo + j + 1) * group, :, :used] = source_k[j:j + 1]
                        full_values[layer][(lo + j) * group:(lo + j + 1) * group, :, :used] = source_v[j:j + 1]
            logits[lo * group:hi * group] = chunk_logits.repeat_interleave(group, 0)
        self.keys, self.values = full_keys, full_values
        if self.graph_loop:
            return self._decode_loop_graph(logits, cap, pads, rows, most, longest, temperature, seed)
        if self.fast:
            return self._decode_loop_fast(logits, cap, pads, rows, most, longest, temperature, generator)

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
