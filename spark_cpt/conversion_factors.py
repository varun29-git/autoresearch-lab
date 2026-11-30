"""Measure how many new-tokenizer tokens one old 65k-tokenizer token becomes, per source.

The CPT shard catalog is counted in old 65k tokens; the curriculum is specified in
new-tokenizer tokens. Run on the decoded stratified sample from ``sample_text.py``.
"""

from __future__ import annotations

import argparse
import json
import os
import unicodedata
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

from tokenizers import Tokenizer

from terminus.tokenizer65k import ATOM_REVISION_SHA256, Frozen65kTokenizer

_OLD = None
_NEW = None


def _init(old_path, new_path):
    global _OLD, _NEW
    _OLD = Frozen65kTokenizer(old_path, expected_sha256=ATOM_REVISION_SHA256)
    _NEW = Tokenizer.from_file(new_path)


def _count(texts):
    old = new = size = failed = 0
    for text in texts:
        try:
            old_ids = _OLD.encode(text)
        except ValueError:
            failed += 1
            continue
        old += len(old_ids)
        new += len(_NEW.encode(text, add_special_tokens=False).ids)
        size += len(text.encode("utf-8"))
    return old, new, size, failed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", required=True)
    parser.add_argument("--old-tokenizer", required=True)
    parser.add_argument("--new-tokenizer", required=True)
    parser.add_argument("--docs-per-source", type=int, default=600)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    groups = defaultdict(list)
    with open(args.sample, encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            groups[row["source"]].append(unicodedata.normalize("NFC", row["text"]))
    jobs = []
    for source, texts in groups.items():
        stride = max(1, len(texts) // args.docs_per_source)
        chosen = texts[::stride][:args.docs_per_source]
        for start in range(0, len(chosen), 50):
            jobs.append((source, chosen[start:start + 50]))

    totals = defaultdict(lambda: [0, 0, 0, 0, 0])
    with ProcessPoolExecutor(args.workers, initializer=_init,
                             initargs=(args.old_tokenizer, args.new_tokenizer)) as pool:
        for (source, texts), (old, new, size, failed) in zip(jobs, pool.map(_count, [t for _, t in jobs])):
            item = totals[source]
            item[0] += len(texts)
            item[1] += old
            item[2] += new
            item[3] += size
            item[4] += failed
    report = {}
    for source in sorted(totals):
        docs, old, new, size, failed = totals[source]
        report[source] = {"docs": docs, "failed": failed, "old_tokens": old, "new_tokens": new,
                          "new_per_old": round(new / max(old, 1), 4),
                          "old_bytes_per_token": round(size / max(old, 1), 3),
                          "new_bytes_per_token": round(size / max(new, 1), 3)}
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=1)
    for source, item in report.items():
        print(f"{source:60s} {item['new_per_old']:.3f}  docs={item['docs']}")


if __name__ == "__main__":
    main()
