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
    sampler = Sampler(model, eos_ids=eos)
    with rollout_attention():
        got = sampler.generate(prompts, caps, group=2, temperature=0.0, prefill_tokens=16)
    for i, (prompt, cap) in enumerate(zip(prompts, caps)):
        want, want_logp = greedy_reference(model, prompt, cap, eos)
        for r in (2 * i, 2 * i + 1):
            assert got[r]["ids"] == want, (window, i, got[r]["ids"], want)
            assert got[r]["finished"] == (bool(want) and want[-1] in eos)
            diff = max(abs(a - b) for a, b in zip(got[r]["logp"], want_logp))
            assert diff < 1e-3, diff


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


def test_load_from_copies_weights():
    student, copy = tiny(4, seed=1), tiny(4, seed=2)
    Sampler(copy).load_from(student)
    for (name, a), (_, b) in zip(student.named_parameters(), copy.named_parameters()):
        assert torch.equal(a, b), name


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
