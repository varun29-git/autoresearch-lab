import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from production.packed_mixture import PackedMixture
from spark_cpt.data import LENGTH, SparkPackedData, file_sha

TOKENIZER = "t" * 64
SEED = "test-seed"


def make_window(tmp, layout, pack="w", nested=False, plan="p" * 64, mark=0):
    receipts, root = tmp / "receipts", tmp / "shards"
    shards = root / pack if nested else root
    receipts.mkdir(exist_ok=True); shards.mkdir(parents=True, exist_ok=True)
    for number, (leaf, stratum, rows) in enumerate(layout):
        payload = np.full((rows, LENGTH), 2, dtype="<u2"); descriptors = []
        for row in range(rows):
            length = 5 + row % 7
            payload[row, 0] = 0; payload[row, 1:length - 1] = 100 + mark + number * 1000 + row
            payload[row, length - 1] = 1
            descriptors.append(json.dumps({"segments": [{"start": 0, "end": length, "content_tokens": length - 2,
                                                         "eod_input": True, "last_label": None, "document_offset": 0}],
                                           "used_slots": length, "content_tokens": length - 2}).encode())
        names = {k: f"s{number}.{k}" for k in ("payload", "index", "index_offsets")}
        payload.tofile(shards / names["payload"])
        (shards / names["index"]).write_bytes(b"".join(descriptors))
        np.cumsum([0] + [len(d) for d in descriptors], dtype="<u8").tofile(shards / names["index_offsets"])
        spec = {k: {"uri": f"s3://bucket/{pack}/parts/{names[k]}", "sha256": file_sha(shards / names[k]),
                    "bytes": (shards / names[k]).stat().st_size} for k in names}
        receipt = spec | {"token_contract": {"eod": 1, "pad": 2, "bos": 0}, "sequence_length": LENGTH,
                          "sequences": rows, "content_tokens": 0, "tokenizer_sha256": TOKENIZER,
                          "index_offsets_bind_to_sha256": spec["index"]["sha256"], "leaf": leaf,
                          "stratum": stratum, "plan_sha256": plan, "exclusions_sha256": "x" * 64}
        (receipts / f"{pack}-r{number}.json").write_text(json.dumps(receipt))
    return receipts, root


def test_remainder_reads_only_unread_rows(tmp_path):
    layout = [("hi/native", "hi/native", 37), ("hi/stem", "hi/stem", 53), ("en/web", "en/web", 41),
              ("en/math", "en/math", 29), ("hi/stem", "hi/stem", 23)]
    receipts, shards = make_window(tmp_path, layout)
    original = SparkPackedData(receipts, shards, seed=SEED, block_sequences=16, microbatch=2,
                               tokenizer_sha256=TOKENIZER)
    old_identity = hashlib.sha256(json.dumps(
        [[s["payload"]["sha256"], s["index"]["sha256"], s["sequences"]] for s in original.shards] +
        [SEED, 16, True], sort_keys=True).encode()).hexdigest()
    assert original.identity == old_identity

    updates, per_update = 7, 8
    trained = {(s["payload"]["uri"], r) for s, r in map(original.mixture.locate, range(updates * per_update))}
    keep = tmp_path / "keep.json"; keep.write_text(json.dumps([["stem", 0.5]]))
    out = tmp_path / "rem"
    subprocess.run([sys.executable, "-m", "spark_cpt.window_remainder", "--receipts", str(receipts),
                    "--data-root", str(shards), "--seed", SEED, "--block-sequences", "16",
                    "--updates", str(updates), "--sequences-per-update", str(per_update),
                    "--keep", str(keep), "--output", str(out)], check=True,
                   cwd=Path(__file__).resolve().parents[1])
    report = json.loads((out / "REMAINDER.json").read_text())
    rest = SparkPackedData(out / "receipts", shards, seed=SEED, block_sequences=16, microbatch=2,
                           tokenizer_sha256=TOKENIZER)
    assert rest.identity != original.identity
    seen = []
    for index in range(rest.total_sequences):
        shard, number = rest.mixture.locate(index)
        uri = shard["payload"]["uri"]; row = int(rest.subsets[uri][number])
        seen.append((uri, row))
        decoded = rest.row(index)
        assert decoded["inputs"][1] == 100 + int(uri.rsplit("/s", 1)[1].split(".")[0]) * 1000 + row
    assert len(set(seen)) == len(seen) and not set(seen) & trained
    for key, source in report["sources"].items():
        unread = source["sequences"] - source["trained"]
        assert source["unread"] == unread
        assert source["kept"] == (unread if "stem" not in key else source["kept"])
    stem = [v for k, v in report["sources"].items() if "stem" in k][0]
    assert abs(stem["kept"] - stem["unread"] / 2) <= 2
    total = sum(v["kept"] for v in report["sources"].values())
    assert total == rest.total_sequences
    assert sum(v["kept_content_tokens"] for v in report["sources"].values()) == sum(
        int(np.count_nonzero(rest.row(i)["targets"] != -100)) - 1 for i in range(rest.total_sequences))


def test_packs_with_colliding_part_names_mix(tmp_path):
    make_window(tmp_path, [("hi/native", "hi/native", 19), ("en/web", "en/web", 23)])
    receipts, root = make_window(tmp_path, [("hi/stem", "hi/stem", 11)], pack="extra", nested=True,
                                 plan="q" * 64, mark=500)
    data = SparkPackedData(receipts, root, seed=SEED, block_sequences=16, microbatch=2, tokenizer_sha256=TOKENIZER)
    data.verify_files()
    assert data.total_sequences == 53
    for index in range(data.total_sequences):
        shard, number = data.mixture.locate(index)
        mark = 500 if "/extra/" in shard["payload"]["uri"] else 0
        part = int(shard["payload"]["uri"].rsplit("/s", 1)[1].split(".")[0])
        assert data.row(index)["inputs"][1] == 100 + mark + part * 1000 + number
