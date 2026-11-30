import json
import random

import numpy as np
import pytest

from spark_cpt.data import SparkPackedData, file_sha
from spark_cpt.sft_pack import assign_stages, best_fit_decreasing, main, parse_stages

STAGES = "64:0.2,128:0.3,256:0.5"


def rendered_rows(count, seed=0):
    rng = random.Random(seed)
    rows = []
    for i in range(count):
        pick = rng.random()
        n = rng.randint(8, 60) if pick < 0.7 else rng.randint(61, 128) if pick < 0.9 else rng.randint(129, 256)
        ids = [0] + [rng.randint(3, 65535) for _ in range(n - 2)] + [1]
        lo = rng.randint(2, n - 2)
        spans = [[lo, n]] if rng.random() < 0.5 else [[1, lo], [lo + 1, n]] if lo + 1 < n else [[lo, n]]
        rows.append({"id": f"r{i}", "lang": rng.choice(["hi", "ta", "en"]), "source": rng.choice(["cmath", "chat2"]),
                     "mode": rng.choice(["off", "low", "high"]), "ids": ids, "loss_spans": spans})
    return rows


@pytest.fixture()
def packed(tmp_path):
    rows = rendered_rows(600)
    half = len(rows) // 2
    inputs = []
    for k, part in enumerate((rows[:half], rows[half:])):
        path = tmp_path / f"rendered-{k}.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in part) + "\n")
        inputs.append(str(path))
    tokenizer = tmp_path / "tokenizer.json"; tokenizer.write_text("{}")
    out = tmp_path / "packed"
    main(inputs + ["--out", str(out), "--stages", STAGES, "--tokenizer", str(tokenizer),
                   "--shard-slots", "2048", "--global-slots", "1024", "--workers", "1"])
    return rows, out, file_sha(tokenizer)


def read_stage(out, cap, tokenizer_sha):
    data = SparkPackedData(out / f"stage-{cap}" / "receipts", out / f"stage-{cap}" / "shards", seed="t",
                           block_sequences=8, microbatch=1, tokenizer_sha256=tokenizer_sha)
    segments = []
    for index in range(data.total_sequences):
        shard, number = data.mixture.locate(index)
        payload, metadata, offsets = data._load(shard)
        descriptor = json.loads(metadata[int(offsets[number]):int(offsets[number + 1])].tobytes())
        row = data.row(index)
        for segment in descriptor["segments"]:
            start, end = segment["start"], segment["end"]
            segments.append((segment["document"]["id"], shard, row["inputs"][start:end],
                             row["targets"][start:end], row["segment_ids"][start:end]))
    return data, segments


def test_every_row_lands_once_with_exact_loss_tokens(packed):
    rows, out, tokenizer_sha = packed
    by_id = {r["id"]: r for r in rows}
    seen = {}
    for cap in (64, 128, 256):
        data, segments = read_stage(out, cap, tokenizer_sha)
        assert data.length == cap
        for doc_id, shard, inputs, targets, segment_ids in segments:
            row = by_id[doc_id]
            assert doc_id not in seen and len(row["ids"]) <= cap
            seen[doc_id] = cap
            assert inputs.tolist() == row["ids"] and len(set(segment_ids.tolist())) == 1
            expected = np.full(len(row["ids"]), -100); ids = np.array(row["ids"])
            for lo, hi in row["loss_spans"]:
                expected[lo - 1:hi - 1] = ids[lo:hi]
            assert targets.tolist() == expected.tolist()
            assert shard["leaf"] == f"{row['lang']}/sft" and shard["stratum"] == f"{row['lang']}/sft/stage-{cap}"
    assert set(seen) == set(by_id)


def test_plan_accounts_for_every_token_and_spreads_short_rows(packed):
    rows, out, _ = packed
    plan = json.loads((out / "plan.json").read_text())
    assert sum(s["rows"] for s in plan["stages"]) == len(rows)
    assert sum(s["tokens"] for s in plan["stages"]) == sum(len(r["ids"]) for r in rows)
    loss = sum(hi - lo for r in rows for lo, hi in r["loss_spans"])
    assert plan["schedule_total_tokens"] == loss
    total = sum(len(r["ids"]) for r in rows)
    for stage, target in zip(plan["stages"], (0.2, 0.3, 0.5)):
        assert abs(stage["tokens"] / total - target) < 0.05
        assert stage["fill"] > 0.8
        assert stage["microbatch"] == 65536 // stage["cap"]
    assert plan["stages"][0]["longest_row"] <= 64
    for cap in (64, 128, 256):
        assert (out / f"stage-{cap}" / "READY").read_text().strip() == plan["plan_sha256"]


def test_mixed_lengths_are_refused(packed, tmp_path):
    _, out, tokenizer_sha = packed
    mixed = tmp_path / "mixed"; mixed.mkdir()
    for cap in (64, 128):
        receipt = sorted((out / f"stage-{cap}" / "receipts").glob("*.json"))[0]
        (mixed / f"{cap}.json").write_text(receipt.read_text())
    with pytest.raises(ValueError, match="one sequence length"):
        SparkPackedData(mixed, out, seed="t", block_sequences=8, microbatch=1, tokenizer_sha256=tokenizer_sha)


def test_mix_repeats_and_subsamples_sources_and_reports_categories(tmp_path):
    rows = rendered_rows(400, seed=3)
    path = tmp_path / "rendered.jsonl"; path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    tokenizer = tmp_path / "tokenizer.json"; tokenizer.write_text("{}")
    mix = tmp_path / "mix.json"
    mix.write_text(json.dumps({"cmath": {"category": "math", "weight": 2.0},
                               "chat2": {"category": "instruct", "weight": 0.5}}))
    out = tmp_path / "packed"
    main([str(path), "--out", str(out), "--stages", STAGES, "--tokenizer", str(tokenizer), "--mix", str(mix),
          "--shard-slots", "2048", "--global-slots", "1024"])
    counts = {}
    for cap in (64, 128, 256):
        for doc_id, *_ in read_stage(out, cap, file_sha(tokenizer))[1]:
            counts[doc_id] = counts.get(doc_id, 0) + 1
    math_rows = [r["id"] for r in rows if r["source"] == "cmath"]
    chat_rows = [r["id"] for r in rows if r["source"] == "chat2"]
    assert all(counts[i] == 2 for i in math_rows)
    kept = [i for i in chat_rows if i in counts]
    assert all(counts[i] == 1 for i in kept) and 0.35 < len(kept) / len(chat_rows) < 0.65
    plan = json.loads((out / "plan.json").read_text())
    shares = plan["categories"]
    assert abs(shares["math"]["share"] + shares["instruct"]["share"] - 1) < 1e-3
    assert shares["math"]["tokens"] == 2 * sum(len(r["ids"]) for r in rows if r["source"] == "cmath")
    assert {k for k in shares if "/" in k} <= {f"{c}/{m}" for c in ("math", "instruct") for m in ("off", "low", "high")}
    bad = tmp_path / "bad.json"; bad.write_text(json.dumps({"cmath": {"category": "math", "weight": 1.0}}))
    with pytest.raises(ValueError, match="no entry in the mix"):
        main([str(path), "--out", str(tmp_path / "bad"), "--stages", STAGES, "--tokenizer", str(tokenizer),
              "--mix", str(bad)])


def test_mix_weighs_think_direct_and_into_english_rows_apart(tmp_path):
    rows = rendered_rows(600, seed=5)
    paths = []
    for k in range(3):
        path = tmp_path / f"rendered-{k}.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in rows[k::3])); paths.append(str(path))
    tokenizer = tmp_path / "tokenizer.json"; tokenizer.write_text("{}")
    mix = tmp_path / "mix.json"
    mix.write_text(json.dumps({"cmath/think": {"category": "math", "weight": 2.0},
                               "cmath/direct": {"category": "math", "weight": 0.0},
                               "cmath>en/think": {"category": "math", "weight": 0.0},
                               "chat2>en": {"category": "translation", "weight": 1.0},
                               "chat2": {"category": "chat", "weight": 1.0}}))
    out = tmp_path / "packed"
    main(paths + ["--out", str(out), "--stages", STAGES, "--tokenizer", str(tokenizer), "--mix", str(mix),
                  "--shard-slots", "2048", "--global-slots", "1024", "--workers", "2"])
    counts = {}
    for cap in (64, 128, 256):
        for doc_id, *_ in read_stage(out, cap, file_sha(tokenizer))[1]:
            counts[doc_id] = counts.get(doc_id, 0) + 1
    for r in rows:
        if r["source"] == "chat2":
            expected = 1
        elif r["mode"] == "off":
            expected = 0
        else:
            expected = 0 if r["lang"] == "en" else 2
        assert counts.get(r["id"], 0) == expected, r
    shares = json.loads((out / "plan.json").read_text())["categories"]
    assert shares["translation"]["tokens"] == sum(len(r["ids"]) for r in rows
                                                  if r["source"] == "chat2" and r["lang"] == "en")


def test_best_fit_never_overflows_and_packs_tightly():
    rng = np.random.default_rng(0)
    lengths = rng.integers(2, 4097, size=5000)
    bins = best_fit_decreasing(lengths, 4096)
    assert sorted(i for b in bins for i in b) == list(range(len(lengths)))
    assert all(sum(lengths[i] for i in b) <= 4096 for b in bins)
    assert len(bins) <= int(np.ceil(lengths.sum() / 4096) * 1.05) + 1


def test_long_rows_only_go_where_they_fit_and_spread():
    stages = parse_stages("100:0.25,200:0.25,400:0.5")
    lengths = np.array([350] * 10 + [150] * 40 + [50] * 200)
    stage = assign_stages(lengths, np.arange(len(lengths), dtype=np.uint64), stages)
    assert set(stage[lengths == 350]) == {2}
    assert set(stage[lengths == 150]) == {1, 2}
    assert set(stage[lengths == 50]) == {0, 1, 2}
    with pytest.raises(ValueError):
        assign_stages(np.array([500]), np.zeros(1, dtype=np.uint64), stages)


@pytest.mark.parametrize("text", ["100:0.5,50:0.5", "100:0.5,200:0.4", "100:1.0,100:0.0"])
def test_bad_stages_are_refused(text):
    with pytest.raises(ValueError):
        parse_stages(text)
