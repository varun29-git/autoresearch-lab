"""CPU tests for rl_score's pass-rate mode."""
import base64

import numpy as np

from spark_cpt import rl_score


class Tok:
    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(i) for i in ids)


class FakeSampler:
    """Item i's sample j answers 4 when j < i, so the first item never passes and the last always does."""
    calls = []

    def __init__(self, model, eos_ids, pad_id):
        pass

    def generate(self, prompts, caps, *, group=1, temperature=1.0, seed=0):
        FakeSampler.calls.append((len(prompts), group, temperature))
        out = []
        for prompt in prompts:
            right = prompt[0] - ord("0")
            for j in range(group):
                text = "The answer is \\boxed{%d}." % (4 if j < right else 5)
                out.append({"ids": [ord(c) for c in text] + [1], "logp": [], "finished": True})
        return out


def item(i):
    prompt = base64.b64encode(np.asarray([ord(str(i))], dtype="<u2").tobytes()).decode()
    return {"id": f"m{i}", "pool": "math", "lang": "en", "check": "math", "gold": "4", "mode": "off",
            "cap": 64, "prompt": prompt}


def test_pass_rates_count_correct_samples():
    original = rl_score.Sampler
    rl_score.Sampler = FakeSampler
    try:
        records, _ = rl_score.score(None, Tok(), [item(0), item(2), item(4)], batch=8, samples_per_item=4,
                                    temperature=0.8)
    finally:
        rl_score.Sampler = original
    assert [(r["id"], r["passes"], r["samples"]) for r in records] == [("m0", 0, 4), ("m2", 2, 4), ("m4", 4, 4)]
    assert records[1]["ok"] == 0.5
    assert FakeSampler.calls == [(2, 4, 0.8), (1, 4, 0.8)]
    assert rl_score.summarize(records)["math"]["accuracy"] == 0.5


def test_shards_split_and_limit():
    items = list(range(10))
    assert rl_score.shard_of(items, "1/3") == [1, 4, 7]
    assert rl_score.shard_of(items, "0/2", limit=2) == [0, 2]


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok  ", name)
