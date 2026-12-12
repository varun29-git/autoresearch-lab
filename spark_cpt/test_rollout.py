"""CPU checks of spark_cpt.rollout against full-sequence recomputation on a tiny Spark model.

    PYTHONPATH=. python3 spark_cpt/test_rollout.py
"""
from __future__ import annotations

import torch

from spark_cpt.rollout import Sampler, rollout_attention
from terminus.spark import SparkBitNetLlama, spark_x26_1_7b_config


def tiny(window=4, seed=0):
    torch.manual_seed(seed)
    config = spark_x26_1_7b_config(
        vocab_size=97, dim=64, n_layers=8, n_heads=4, n_kv_heads=2, ffn_dim=96, max_seq_len=512,
        local_attention_window=window, global_attention_every=4, linear_backend="torch",
        quantize_activations=False, fp8_backward="bf16", fp8_quantizer="torch", fp8_cache_weights=False,
        fused_pointwise=False, fused_qkv=False, loss_backend="checkpoint", attention_backend="sdpa_reference")
    model = SparkBitNetLlama(config).eval()
    with torch.no_grad():
        for p in model.parameters():
            if p.dim() > 1:
                p.normal_(0, 0.3)
    return model


@torch.no_grad()
def greedy_reference(model, prompt, steps, eos):
    ids = list(prompt)
    out, logps = [], []
    for _ in range(steps):
        logits = model(torch.tensor([ids]))["logits"][0, -1].float()
        token = int(logits.argmax())
        out.append(token)
        logps.append(float(logits.log_softmax(-1)[token]))
        if token in eos:
            break
        ids.append(token)
    return out, logps


def check(window, prompts, caps, eos=(1,)):
    model = tiny(window)
    for fast in (False, True):
        sampler = Sampler(model, eos_ids=eos, fast=fast)
        with rollout_attention():
            got = sampler.generate(prompts, caps, group=2, temperature=0.0, prefill_tokens=16)
        for i, (prompt, cap) in enumerate(zip(prompts, caps)):
            want, want_logp = greedy_reference(model, prompt, cap, eos)
            for r in (2 * i, 2 * i + 1):
                assert got[r]["ids"] == want, (fast, window, i, got[r]["ids"], want)
                assert got[r]["finished"] == (bool(want) and want[-1] in eos)
                diff = max(abs(a - b) for a, b in zip(got[r]["logp"], want_logp))
                assert diff < 1e-3, (fast, diff)


def test_fast_step_is_the_default_for_dense_spark():
    assert Sampler(tiny(4)).fast


def test_untied_head_shared_sampler_matches_full_sequence():
    model=tiny(8,seed=91)
    model.lm_head=torch.nn.Linear(model.config.dim,model.config.vocab_size,bias=False)
    prompt=[5,6,7]
    want,want_logp=greedy_reference(model,prompt,6,())
    for fast in (False,True):
        with rollout_attention():
            result=Sampler(model,eos_ids=(),fast=fast,kernels=False).generate([prompt],[6],group=1,temperature=0.)[0]
        assert result['ids']==want
        assert max(abs(a-b) for a,b in zip(result['logp'],want_logp))<1e-3


def test_fast_matches_reference_when_rows_finish_at_different_times():
    model = tiny(8, seed=3)
    prompts, caps = [[5, 6, 7], [9, 10], [11, 12, 13, 14], [20]], [30, 3, 17, 9]
    runs = []
    for fast in (False, True):
        with rollout_attention():
            runs.append(Sampler(model, eos_ids=(1,), fast=fast).generate(prompts, caps, group=3, temperature=1.0,
                                                                         seed=11))
    for a, b in zip(*runs):
        assert a["ids"] == b["ids"] and a["finished"] == b["finished"]
        assert max((abs(x - y) for x, y in zip(a["logp"], b["logp"])), default=0.0) < 1e-4


def test_matches_full_recompute_short_window():
    check(4, [[5, 6, 7], [9, 10, 11, 12, 13, 14, 15, 16, 17], [20]], [12, 7, 15])


def test_matches_full_recompute_wide_window():
    check(64, [[3, 4, 5, 6, 7, 8], [40, 41]], [20, 9])


def test_end_token_stops_row():
    model = tiny(4)
    sampler = Sampler(model, eos_ids=(1,))
    prompt = [5, 6, 7]
    want, _ = greedy_reference(model, prompt, 10, ())
    stop = want[3]
    sampler.eos = torch.tensor([stop])
    with rollout_attention():
        got = sampler.generate([prompt], [10], group=1, temperature=0.0)
    first = want.index(stop)
    assert got[0]["ids"] == want[:first + 1] and got[0]["finished"]


def test_sampling_is_seeded_and_capped():
    model = tiny(4)
    sampler = Sampler(model, eos_ids=(1,))
    with rollout_attention():
        a = sampler.generate([[5, 6], [7, 8, 9]], [6, 3], group=4, temperature=1.0, seed=3)
        b = sampler.generate([[5, 6], [7, 8, 9]], [6, 3], group=4, temperature=1.0, seed=3)
    assert [r["ids"] for r in a] == [r["ids"] for r in b]
    assert all(len(r["ids"]) <= (6 if i < 4 else 3) for i, r in enumerate(a))
    assert len({tuple(r["ids"]) for r in a[:4]}) > 1


def test_sampler_records_the_temperature_adjusted_behavior_probability():
    logits = torch.tensor([[1., 2., 3.]])
    generator = torch.Generator().manual_seed(1)
    tokens, logp = Sampler._sample(logits, .5, generator)
    expected = (logits / .5).log_softmax(-1).gather(1, tokens[:, None])[:, 0]
    torch.testing.assert_close(logp, expected)


def test_unwritten_cache_slots_cannot_poison_decode():
    """Reused device memory can hold NaN bit patterns; masked, never-written ring slots must stay inert."""
    model = tiny(8)
    sampler = Sampler(model, eos_ids=(1,))
    with rollout_attention():
        clean = sampler.generate([[5, 6, 7]], [12], group=2, temperature=0.0)
    empty, empty_like = torch.empty, torch.empty_like

    def nan(tensor):
        return tensor.fill_(float("nan")) if tensor.is_floating_point() else tensor

    torch.empty = lambda *a, **k: nan(empty(*a, **k))
    torch.empty_like = lambda *a, **k: nan(empty_like(*a, **k))
    try:
        with rollout_attention():
            poisoned = sampler.generate([[5, 6, 7]], [12], group=2, temperature=0.0)
    finally:
        torch.empty, torch.empty_like = empty, empty_like
    assert [r["ids"] for r in poisoned] == [r["ids"] for r in clean]


def test_load_from_copies_weights():
    student, copy = tiny(4, seed=1), tiny(4, seed=2)
    Sampler(copy).load_from(student)
    for (name, a), (_, b) in zip(student.named_parameters(), copy.named_parameters()):
        assert torch.equal(a, b), name


def forced_probabilities(sampler, prompts, steps):
    """Next-token distributions at every step while every row is fed the same fixed token sequence."""
    tokens = torch.randint(3, 97, (steps,), generator=torch.Generator().manual_seed(0)).tolist()
    record = []

    def sample(logits, temperature, generator):
        logp = logits.float().log_softmax(-1)
        record.append(logp.exp())
        token = torch.full((logits.shape[0],), tokens[len(record) - 1], device=logits.device)
        return token, logp[:, token[0]]

    sampler._sample = sample
    sampler.graph_loop = False
    sampler.eos = torch.zeros(0, dtype=torch.long)
    with rollout_attention():
        sampler.generate(prompts, [steps] * len(prompts), group=3)
    return torch.stack(record)


def test_triton_decode_is_as_accurate_as_torch_step_on_gpu():
    """GPU only: under teacher forcing, the Triton decode step (graphs, padded row bucket, ring wrap) is no
    further from an FP32 CPU decode than the BF16 PyTorch step is, also after ``load_from`` (which must
    reach the joined QKV+gate weight the kernels read)."""
    if not torch.cuda.is_available():
        return
    prompts = [[5, 6, 7], [9, 10], [11, 12, 13, 14], [20]]
    kernels = Sampler(tiny(8, seed=5).to(device="cuda", dtype=torch.bfloat16))
    assert kernels.kernels
    for seed in (5, 6):
        if seed == 6:
            kernels.load_from(tiny(8, seed=6))
        truth = forced_probabilities(Sampler(tiny(8, seed=seed)), prompts, 40)
        bf16 = tiny(8, seed=seed).to(device="cuda", dtype=torch.bfloat16)
        torch_error = (forced_probabilities(Sampler(bf16, kernels=False), prompts, 40).cpu() - truth).abs()
        kernel_error = (forced_probabilities(kernels, prompts, 40).cpu() - truth).abs()
        assert kernel_error.mean() <= 1.1 * torch_error.mean() + 1e-4, (seed, kernel_error.mean(), torch_error.mean())
        assert kernel_error.max() <= 1.1 * torch_error.max() + 1e-2, (seed, kernel_error.max(), torch_error.max())


def test_in_graph_decode_loop_matches_host_loop_on_gpu():
    """GPU only: sampling and bookkeeping inside the step graph give the host loop's greedy rollouts (end
    tokens, caps, row compaction across buckets), and sampled rollouts are seeded and capped."""
    if not torch.cuda.is_available():
        return
    model = tiny(8, seed=3).to(device="cuda", dtype=torch.bfloat16)
    prompts, caps = [[5, 6, 7], [9, 10], [11, 12, 13, 14], [20]] * 3, [60, 3, 37, 18] * 3
    graph, host = Sampler(model, eos_ids=(1, 3), graph_loop=True), Sampler(model, eos_ids=(1, 3))
    assert graph.graph_loop and not host.graph_loop
    with rollout_attention():
        want = host.generate(prompts, caps, group=2, temperature=0.0)
        got = graph.generate(prompts, caps, group=2, temperature=0.0)
        a = graph.generate(prompts, caps, group=2, temperature=1.0, seed=4)
        b = graph.generate(prompts, caps, group=2, temperature=1.0, seed=4)
        c = graph.generate(prompts, caps, group=2, temperature=1.0, seed=5)
    assert any(r["finished"] for r in want) and not all(r["finished"] for r in want)
    for x, y in zip(got, want):
        assert x["ids"] == y["ids"] and x["finished"] == y["finished"]
        assert max((abs(p - q) for p, q in zip(x["logp"], y["logp"])), default=0.0) < 1e-4
    assert [r["ids"] for r in a] == [r["ids"] for r in b] != [r["ids"] for r in c]
    assert all(len(r["ids"]) <= caps[i // 2] for i, r in enumerate(a))
    assert all(r["finished"] == (r["ids"][-1] in (1, 3)) for r in a if r["ids"])


def test_in_graph_sampler_draws_from_the_temperature_softmax_on_gpu():
    if not torch.cuda.is_available():
        return
    from spark_cpt import decode_kernels

    rows, vocab, temperature = 4096, 97, 0.7
    logits = (torch.randn(1, vocab, device="cuda") * 2).expand(rows, vocab).contiguous()
    long = dict(dtype=torch.long, device="cuda")
    tokens, live, produced, cap = torch.zeros(rows, **long), torch.arange(rows, **long), torch.zeros(rows, **long), \
        torch.full((rows,), 5, **long)
    running, finished = torch.ones(rows, dtype=torch.int8, device="cuda"), torch.zeros(rows, dtype=torch.int8, device="cuda")
    out_tokens, out_logp = torch.zeros(rows, 4, **long), torch.zeros(rows, 4, device="cuda")
    decode_kernels.sample(logits, tokens, running, live, produced, finished, cap, out_tokens, out_logp,
                          torch.zeros((), **long), torch.tensor(7 << 32, **long), torch.tensor([-1], **long),
                          temperature=temperature, pad=2)
    want = (logits[0] / temperature).log_softmax(-1)
    torch.testing.assert_close(out_logp[:, 0], want[out_tokens[:, 0]], atol=1e-5, rtol=0)
    frequency = torch.bincount(out_tokens[:, 0], minlength=vocab).float() / rows
    assert (frequency - want.exp()).abs().max() < 0.03
    assert torch.equal(tokens, out_tokens[:, 0]) and produced.eq(1).all() and running.eq(1).all()


if __name__ == "__main__":
    import sys
    failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            try:
                fn(); print("ok  ", name)
            except Exception as error:
                failed += 1; print("FAIL", name, repr(error)[:300])
    sys.exit(1 if failed else 0)
