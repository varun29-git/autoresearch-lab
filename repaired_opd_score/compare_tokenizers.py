"""Compare the base and release-format tokenizer artifacts of the repaired OPD checkpoint.

Read-only: the artifacts were pulled into ./artifacts by the caller.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent / "artifacts"

SAMPLES = [
    "Hello world",
    "Put the final answer in \\boxed{}.",
    "आप कैसे हैं",
    "def solve(x):\n    return x+1",
    "<｜start▁of▁sentence｜><|User|>hi<｜end▁of▁sentence｜>",
    " reasoning \n\n```python\npass\n```",
    "தமிழ் உணவு",
    "বাংলা ভাষা",
    "1234567890",
    "​zero width",
    "马拉雅拉姆语",
    "مرحبا بالعالم",
]

SPECIALS = [
    "<｜start▁of▁sentence｜>",
    "<｜end▁of▁sentence｜>",
    "<｜▁pad▁｜>",
    "<unk>",
    "<|im_start|>",
    "<think>",
    "",
    "",
    "</think>",
]


def main() -> None:
    base = Tokenizer.from_file(str(HERE / "base-tokenizer.json"))
    release = Tokenizer.from_file(str(HERE / "release-tokenizer.json"))
    report = {
        "base_vocab_size": base.get_vocab_size(),
        "release_vocab_size": release.get_vocab_size(),
        "base_added_tokens": len(getattr(base, "added_tokens_decoder", {})),
        "release_added_tokens": len(getattr(release, "added_tokens_decoder", {})),
        "sample_diffs": [],
        "random_diffs": 0,
        "special_ids": {},
    }

    for sample in SAMPLES:
        left, right = base.encode(sample).ids, release.encode(sample).ids
        if left != right:
            report["sample_diffs"].append(
                {"text": sample[:40], "base": left[:24], "release": right[:24]}
            )

    random.seed(0)
    alphabet = list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 \n.,;:!?()[]{}<>-_/\\\"'`~@#$%^&*+=|")
    for _ in range(300):
        text = "".join(random.choice(alphabet) for _ in range(random.randint(1, 80)))
        if base.encode(text).ids != release.encode(text).ids:
            report["random_diffs"] += 1

    for token in SPECIALS:
        report["special_ids"][token] = {
            "base": base.token_to_id(token),
            "release": release.token_to_id(token),
        }

    report["base_chat_template_sha_matches"] = (
        (HERE / "base-chat_template.jinja").read_bytes()
        == (HERE / "release-chat_template.jinja").read_bytes()
    )
    base_config = json.loads((HERE / "base-config.json").read_text())
    release_config = json.loads((HERE / "release-config.json").read_text())
    report["config_diff"] = {
        key: {"base": base_config.get(key, "<absent>"), "release": release_config.get(key, "<absent>")}
        for key in sorted(set(base_config) | set(release_config))
        if base_config.get(key, "<absent>") != release_config.get(key, "<absent>")
    }

    print(json.dumps(report, ensure_ascii=False, indent=2))
    (Path(__file__).resolve().parent / "tokenizer-comparison.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2)
    )


if __name__ == "__main__":
    main()
